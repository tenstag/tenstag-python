"""Listing models: what each location holds, as entries.

Each model found becomes an `Entry`: an id, the path a reader opens, its format, and the files that make it up.

    Kind.DIRECTORY   any tree, walked to the location's depth:
                       some/dir/model-Q4_K_M.gguf        a GGUF file (a split one by its first part)
                       some/dir/name/{config.json, ...}  a model folder, a diffusers pipeline, an adapter
                       some/dir/x.safetensors, y.ckpt    single files, from min_size up
                       models--org--name/                the Hugging Face cache's layout
                       manifest=owner=repo=tag.json      names for llama.cpp's old flat files
    the other kinds  each store by its own layout (_stores)

The same file reached through two locations is one entry, under its first id. Nothing is opened for writing, and no
model is read: only names, sizes, links and the stores' own bookkeeping.

Spec: tenstag specs/listing.md LST-001 to LST-019 and LST-024 to LST-026. LST-024: a file's name never decides whether
it is listed; a projector is an entry like any GGUF file. LST-025: `Entry.role`, only from a store's own records.
LST-026: `Entry.stored_with`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from ._gguf import GgufName, is_gguf_model
from ._locations import DEFAULT_DEPTH, Kind, Location


class Format(str, Enum):
    """How a model is stored (LST-018): a fact from names and layout, not what the model is for. More formats may be
    added in a minor version."""

    GGUF = "gguf"
    HF_DIRECTORY = "hf-directory"
    SAFETENSORS = "safetensors"
    CHECKPOINT = "checkpoint"
    DIFFUSERS = "diffusers"
    ADAPTER = "adapter"
    OTHER = "other"


@dataclass(frozen=True)
class HubOrigin:
    """Where a model in the Hugging Face cache layout came from (LST-005)."""

    repo: str
    commit: str
    #: The refs pointing at the commit, `main` first, then by name.
    refs: tuple[str, ...]
    #: The file in the repository; empty for the snapshot's folder entry.
    file: str


class Role(str, Enum):
    """What a store's own records say a file is for (LST-025). More may be added in a minor version."""

    #: A model's projector: the vision part a model that takes pictures needs.
    PROJECTOR = "projector"
    #: A draft model, for a model's speculative decoding.
    DRAFT = "draft"


@dataclass
class Entry:
    """A model found in a location (LST-001)."""

    #: Its name in listings, unique among the entries.
    id: str
    #: What a reader opens: a model file (a split set's first part), or a model folder.
    path: Path
    format: Format
    #: The quant tag its name or store gives (`Q4_K_M`), upper case, or empty.
    quant: str = ""
    #: The size of its weights.
    bytes: int = 0
    #: The location it was found in.
    location: Path = Path()
    #: For the Hugging Face cache layout: repository, commit, refs, file.
    hub: HubOrigin | None = None
    #: The parts in order of a split GGUF model whose files carry no part names (stores' blobs); empty otherwise.
    parts: list[Path] = field(default_factory=list)
    #: What an `other` entry is.
    note: str = ""
    #: What the store's own records say the file is for; None when they say nothing, which is most stores. Never worked
    #: out from a file name (LST-025).
    role: Role | None = None
    #: The ids of the other entries its store keeps together with it, in listing order (LST-026): where files are, not
    #: that they fit.
    stored_with: list[str] = field(default_factory=list)
    #: While scanning: the groups of entries kept together it belongs to. Empty afterwards.
    _groups: list[str] = field(default_factory=list, repr=False, compare=False)

    def files(self) -> list[Path]:
        """Every file of the model, from names and listings only (LST-017)."""
        if self.parts:
            return list(self.parts)
        if self.format is Format.GGUF:
            name = GgufName.parse(str(self.path))
            if name is not None and name.count > 1:
                return [Path(name.part(i)) for i in range(1, name.count + 1)]
            return [self.path]
        if self.format in (Format.HF_DIRECTORY, Format.ADAPTER):
            return files_in(self.path)
        if self.format is Format.DIFFUSERS:
            return component_files(self.path)
        if self.format is Format.SAFETENSORS:
            return split_parts(self.path)
        if self.format is Format.CHECKPOINT:
            return [self.path]
        return []


def file_name(path: Path) -> str:
    return path.name


def relative(root: Path, path: Path) -> str:
    """The path of `path` below `root`, parts joined by `/`."""
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = path
    return "/".join(rel.parts)


def strip_gguf(text: str) -> str:
    """`text` without its `.gguf` endings."""
    while text.endswith(".gguf"):
        text = text[: -len(".gguf")]
    return text


def size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def sorted_dir(path: Path) -> list[Path]:
    """The contents of `path`, by name (Python orders strings as UTF-8 orders bytes, LST-001)."""
    try:
        return sorted(path.iterdir(), key=lambda p: p.name)
    except OSError:
        return []


# ------------------------------------------------------------------------------------------------------ single files

def single_format(name: str, any_ending: bool) -> Format | None:
    """LST-004: the format a single file's name says. `.pt`, `.pth`, `.pt2` and `.bin` only for a path given directly
    (LST-016)."""
    lower = name.lower()
    if lower.endswith((".safetensors", ".sft")):
        return Format.SAFETENSORS
    if lower.endswith(".ckpt") or (any_ending and lower.endswith((".pt", ".pth", ".pt2", ".bin"))):
        return Format.CHECKPOINT
    return None


def _split(path: str) -> tuple[str, int, int] | None:
    """LST-004: `<base>-NNNNN-of-MMMMM.safetensors` as (base, N, M)."""
    if not path.endswith(".safetensors"):
        return None
    stem = path[: -len(".safetensors")]
    if "-of-" not in stem:
        return None
    rest, count = stem.rsplit("-of-", 1)
    if "-" not in rest:
        return None
    base, index = rest.rsplit("-", 1)
    five = lambda t: len(t) == 5 and t.isascii() and t.isdigit()  # noqa: E731
    if not five(index) or not five(count):
        return None
    if not 1 <= int(index) <= int(count):
        return None
    return base, int(index), int(count)


def first_part(name: str) -> bool:
    """Whether a file is listed for its set: not split, or a split set's first part."""
    split = _split(name)
    return split is None or split[1] == 1


def split_parts(path: Path) -> list[Path]:
    """Every file of the single-file model at `path`: its split set's parts in order, or itself."""
    split = _split(str(path))
    if split is None:
        return [path]
    base, _, count = split
    return [Path(f"{base}-{i:05d}-of-{count:05d}.safetensors") for i in range(1, count + 1)]


def single_bytes(path: Path) -> int:
    """All its parts' bytes, 0 when one is missing (LST-004)."""
    total = 0
    for part in split_parts(path):
        try:
            total += part.stat().st_size
        except OSError:
            return 0
    return total


# ------------------------------------------------------------------------------------------------------ GGUF files

def gguf_bytes(path: Path) -> int:
    """The bytes of every part of the GGUF model whose first part is `path`, 0 when a part is missing."""
    name = GgufName.parse(str(path))
    if name is None:
        return 0
    total = 0
    for i in range(1, name.count + 1):
        try:
            total += os.stat(name.part(i)).st_size
        except OSError:
            return 0
    return total


def gguf_entry(id: str, path: Path) -> Entry | None:
    """LST-006: the entry of a GGUF file that is its model's first part, with every part present; whatever its name
    says (LST-024)."""
    name = GgufName.parse(path.name)
    if name is None or name.index != 1:
        return None
    entry = Entry(id, path, Format.GGUF, quant=name.tag, bytes=gguf_bytes(path))
    return entry if entry.bytes > 0 else None


def role_entry(model: Entry, role: Role, index: int, path: Path) -> Entry:
    """LST-025: an entry for a file a store's records name for `model` in `role`: id `<model id>/<role>` (`-2`, `-3`
    after it for a second and third), quant from its file name, bytes its size, kept together with the model."""
    parsed = GgufName.parse(path.name)
    suffix = "" if index == 0 else f"-{index + 1}"
    return Entry(f"{model.id}/{role.value}{suffix}", path, Format.GGUF, quant=parsed.tag if parsed else "",
                 bytes=size(path), role=role, _groups=list(model._groups))


# ---------------------------------------------------------------------------------------------------- model folders

def is_weights(name: str) -> bool:
    """HFC-011: a model folder's weights: `*.safetensors`, or `pytorch_model*.bin`."""
    return name.endswith(".safetensors") or (name.startswith("pytorch_model") and name.endswith(".bin"))


def safetensors_bytes(folder: Path) -> int:
    return sum(size(p) for p in sorted_dir(folder) if is_weights(p.name))


def is_model_directory(folder: Path) -> bool:
    """LST-003 step 2: `config.json` with weights, every shard an index names present."""
    if not (folder / "config.json").is_file():
        return False
    for index in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        try:
            text = (folder / index).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        try:
            value = json.loads(text)
        except ValueError:
            return False
        weight_map = value.get("weight_map") if isinstance(value, dict) else None
        if not isinstance(weight_map, dict):
            return False
        shards = [s for s in weight_map.values() if isinstance(s, str)]
        return bool(shards) and all((folder / s).is_file() for s in shards)
    return safetensors_bytes(folder) > 0


def files_in(folder: Path) -> list[Path]:
    """The regular files directly in `folder`, sorted."""
    return [p for p in sorted_dir(folder) if p.is_file()]


def component_files(folder: Path) -> list[Path]:
    """A pipeline's files: those directly in it, then those directly in each sub-folder not starting with `.`."""
    files = files_in(folder)
    for sub in sorted_dir(folder):
        if sub.is_dir() and not sub.name.startswith("."):
            files.extend(files_in(sub))
    return files


def directory_entry(id: str, folder: Path) -> Entry | None:
    """LST-003: the entry of a folder whose layout says what it is, by the first of `model_index.json`, `config.json`
    with weights, `adapter_config.json`; None otherwise."""
    if (folder / "model_index.json").is_file():
        total = sum(size(p) for p in component_files(folder) if p.name.endswith((".safetensors", ".bin")))
        return Entry(id, folder, Format.DIFFUSERS, bytes=total) if total > 0 else None
    if is_model_directory(folder):
        return Entry(id, folder, Format.HF_DIRECTORY, bytes=safetensors_bytes(folder))
    if (folder / "adapter_config.json").is_file() and not (folder / "config.json").is_file():
        total = sum(size(p) for p in files_in(folder) if p.name.startswith("adapter_model"))
        return Entry(id, folder, Format.ADAPTER, bytes=total) if total > 0 else None
    return None


def entry_for_path(path: Path) -> Entry | None:
    """LST-016: a path given directly, whatever its size or location; None when it is not a model."""
    name = str(path)
    if path.is_dir():
        entry = directory_entry(name, path)
        return entry or Entry(name, path, Format.HF_DIRECTORY, bytes=safetensors_bytes(path))
    if not path.is_file():
        return None
    if name.endswith(".gguf"):
        parsed = GgufName.parse(name)
        return Entry(strip_gguf(name), path, Format.GGUF, quant=parsed.tag if parsed else "", bytes=gguf_bytes(path))
    fmt = single_format(path.name, True)
    return Entry(name, path, fmt, bytes=single_bytes(path)) if fmt else None


# ---------------------------------------------------------------------------------------------- the Hugging Face cache

#: HFC-006: files downloads leave beside the real ones.
PARTIAL = (".incomplete", ".downloadInProgress", ".etag", ".lock")


def list_files(root: Path, folder: Path, out: list[str]) -> None:
    """Every file below `folder`, relative to `root`, without partial files."""
    for path in sorted_dir(folder):
        if path.is_dir():
            list_files(root, path, out)
        elif path.is_file() and not str(path).endswith(PARTIAL):
            out.append(relative(root, path))


def _list_refs(folder: Path, prefix: str, out: list[tuple[str, str]]) -> None:
    for path in sorted_dir(folder):
        name = prefix + path.name
        if path.is_dir():
            _list_refs(path, name + "/", out)
        else:
            try:
                out.append((name, path.read_text(encoding="utf-8").strip()))
            except (OSError, UnicodeDecodeError):
                pass


def hf_repository(folder: Path, repo: str, found: list[Entry]) -> None:
    """LST-005: the entries of the repository folder `folder` of `repo`."""
    refs: list[tuple[str, str]] = []
    _list_refs(folder / "refs", "", refs)
    refs.sort(key=lambda r: (r[0] != "main", r[0]))
    commits = [c for _, c in refs] + [p.name for p in sorted_dir(folder / "snapshots")]
    seen: set[str] = set()
    commits = [c for c in commits if not (c in seen or seen.add(c))]
    for commit in commits:
        snapshot = folder / "snapshots" / commit
        if not snapshot.is_dir():
            continue
        names = tuple(n for n, c in refs if c == commit)
        at = "" if names[:1] == ("main",) else f"@{names[0]}" if names else f"@{commit}"

        def origin(file: str) -> HubOrigin:
            return HubOrigin(repo, commit, names, file)

        whole = directory_entry(f"{repo}{at}", snapshot)
        pipeline = (snapshot / "model_index.json").is_file()
        files: list[str] = []
        list_files(snapshot, snapshot, files)
        files.sort()
        for file in files if not pipeline else []:
            name = file.rsplit("/", 1)[-1]
            if whole is None and not file.endswith(".gguf"):
                # HFC-019: a single file fetched alone, listed whatever its size.
                fmt = single_format(name, False)
                if fmt is None or not first_part(name):
                    continue
                path = snapshot / file
                found.append(Entry(f"{repo}/{file}{at}", path, fmt, bytes=single_bytes(path), hub=origin(file)))
                continue
            # LST-005, LST-024: `<repo>:<QUANT>` only for a file llama.cpp would choose by that quant (HFC-010).
            parsed = GgufName.parse(file)
            tag = parsed.tag if parsed and is_gguf_model(file) else ""
            entry = gguf_entry(f"{repo}:{tag}{at}" if tag else f"{repo}/{file}{at}", snapshot / file)
            if entry is None:
                continue
            entry._groups = [f"snapshot:{snapshot}"]
            if any(e.id == entry.id for e in found):
                entry.id = f"{repo}/{file}{at}"
            entry.hub = origin(file)
            found.append(entry)
        if whole is not None:
            whole.hub = origin("")
            found.append(whole)


# ---------------------------------------------------------------------------------------------------- llama.cpp's

def manifest_names(folder: Path) -> tuple[dict[str, tuple[str, str]], dict[str, list[tuple[str, str]]]]:
    """LST-014: for each old flat file of llama.cpp that a manifest names, the id `<owner>/<repo>:<tag>` and the
    manifest's file name; LST-025: for each flat projector (`mmprojFile`), the same for every manifest naming it, by
    manifest file name."""
    names: dict[str, tuple[str, str]] = {}
    projectors: dict[str, list[tuple[str, str]]] = {}
    for path in sorted_dir(folder):
        name = path.name
        if not (name.startswith("manifest=") and name.endswith(".json")):
            continue
        parts = name[len("manifest="): -len(".json")].split("=", 2)
        if len(parts) != 3:
            continue
        owner, repo, tag = parts
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        def flat(key: str) -> str | None:
            named = manifest.get(key) if isinstance(manifest, dict) else None
            rfilename = named.get("rfilename") if isinstance(named, dict) else None
            if not isinstance(rfilename, str):
                return None
            file = f"{owner}_{repo}_{rfilename.replace('/', '_').replace(chr(92), '_')}"
            return file if (folder / file).is_file() else None

        model = flat("ggufFile")
        if model is None:
            continue
        names[model] = (f"{owner}/{repo}:{tag}", name)
        projector = flat("mmprojFile")
        if projector is not None:
            projectors.setdefault(projector, []).append((f"{owner}/{repo}:{tag}", name))
    return names, projectors


# --------------------------------------------------------------------------------------------------------- the walk

def _software(path: Path) -> bool:
    """LST-002: folders that hold software rather than models."""
    return path.name in ("node_modules", "__pycache__", "site-packages") or (path / "pyvenv.cfg").is_file()


def walk(location: Location, found: list[Entry]) -> None:
    """LST-002: a `directory` location, read folder by folder to its depth."""
    root = location.path
    depth = location.depth if location.depth is not None else DEFAULT_DEPTH
    visited: set[str] = set()

    def read(folder: Path, level: int) -> None:
        real = os.path.realpath(folder)
        if real in visited:
            return
        visited.add(real)
        if folder.name.startswith("models--") and (folder / "snapshots").is_dir():
            hf_repository(folder, folder.name[len("models--"):].replace("--", "/"), found)
            return
        if ((folder / "model_index.json").is_file() or (folder / "adapter_config.json").is_file()
                or is_model_directory(folder)):
            entry = directory_entry(relative(root, folder), folder)
            if entry is not None:
                found.append(entry)
            return
        if level >= depth:
            return
        named, projectors = manifest_names(folder)
        # LST-026: a folder's GGUF entries are kept together, and the files a llama.cpp manifest names only with each
        # other.
        folder_group = f"folder:{folder}"
        for path in sorted_dir(folder):
            name = path.name
            if name.startswith("."):
                continue
            if path.is_dir():
                if not _software(path):
                    read(path, level + 1)
            elif name.endswith(".gguf"):
                if name in projectors:
                    # LST-025: the projector a manifest names, named by the first manifest naming it.
                    entry = role_entry(Entry(projectors[name][0][0], path, Format.GGUF), Role.PROJECTOR, 0, path)
                    entry._groups = [f"manifest:{manifest}" for _, manifest in projectors[name]]
                    found.append(entry)
                    continue
                if name in named:
                    id_, group = named[name][0], f"manifest:{named[name][1]}"
                else:
                    id_, group = strip_gguf(relative(root, path)), folder_group
                entry = gguf_entry(id_, path)
                if entry is not None:
                    entry._groups = [group]
                    found.append(entry)
            elif (fmt := single_format(name, False)) is not None:
                if first_part(name) and single_bytes(path) >= location.min_size:
                    found.append(Entry(relative(root, path), path, fmt, bytes=single_bytes(path)))

    read(root, 0)


def scan(locations: list[Location]) -> list[Entry]:
    """Every model in `locations`, in their order (LST-015): a file an earlier location gave is left out (but `other`
    entries are kept), and an id an earlier entry has, ignoring ASCII case, gets the location's path in front."""
    from . import _stores

    entries: list[Entry] = []
    seen: dict[str, int] = {}  # each file kept (links resolved), and the index of its entry
    groups: dict[tuple[int, str], list[int]] = {}  # LST-026: the entries of each group, by location and group
    for number, location in enumerate(locations):
        if not location.path.is_dir():
            continue
        found: list[Entry] = []
        if location.kind is Kind.DIRECTORY:
            walk(location, found)
        else:
            _stores.scan(location, found)
        key = lambda e: os.path.realpath(e.path)  # noqa: E731
        keep = [e.format is Format.OTHER or key(e) not in seen for e in found]
        # LST-026: an entry left out counts as the entry kept for its file.
        index = len(entries)
        for entry, kept in zip(found, keep):
            at = index if kept else seen[key(entry)]
            if kept:
                index += 1
                if entry.format is not Format.OTHER:
                    seen.setdefault(key(entry), at)
            for group in entry._groups:
                groups.setdefault((number, group), []).append(at)
        found = [e for e, kept in zip(found, keep) if kept]
        for entry in found:
            entry.location = location.path
            entry._groups = []
            lower = ascii_lower(entry.id)
            if any(ascii_lower(e.id) == lower for e in entries):
                entry.id = f"{location.path}:{entry.id}"
            entries.append(entry)
    stored: list[set[int]] = [set() for _ in entries]
    for members in groups.values():
        for a in members:
            stored[a].update(b for b in members if b != a)
    for entry, others in zip(entries, stored):
        entry.stored_with = [entries[i].id for i in sorted(others)]
    return entries


def ascii_lower(text: str) -> str:
    """`text` with ASCII letters lower-cased only, as names compare (LST-015, NAM-001)."""
    return text.translate(_ASCII_LOWER)


_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
