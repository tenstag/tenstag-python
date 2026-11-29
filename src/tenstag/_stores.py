"""Other programs' stores: LM Studio, Ollama, GPT4All, ModelScope, Jan, Docker Model Runner, RamaLama.

Each store is read by its own layout, as its store document (tenstag specs/stores/) says, and its models named as
tenstag decides.

Spec: tenstag specs/listing.md LST-007 to LST-013, LST-019 and LST-024 to LST-026, citing tenstag specs/stores/lm-studio.md,
specs/stores/ollama.md, specs/stores/gpt4all.md, specs/stores/modelscope-cache.md, specs/stores/jan.md,
specs/stores/docker-model-runner.md and specs/stores/ramalama.md.

Nothing is written, and no model is read, except the first four bytes of an Ollama blob (LST-008).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ._gguf import GgufName, is_gguf_model
from ._locations import APP_DEPTH, Kind, Location
from ._scan import (Entry, Format, Role, directory_entry, gguf_entry, list_files, relative, role_entry, size,
                    sorted_dir, strip_gguf)


def scan(location: Location, found: list[Entry]) -> None:
    """The models of a store location."""
    root = location.path
    depth = location.depth if location.depth is not None else APP_DEPTH
    {
        Kind.LMSTUDIO: lambda: lm_studio(root, found),
        Kind.OLLAMA: lambda: ollama(root, found),
        Kind.GPT4ALL: lambda: gpt4all(root, depth, found),
        Kind.MODELSCOPE: lambda: modelscope(root, found),
        Kind.JAN: lambda: jan(root, depth, found),
        Kind.DOCKER: lambda: docker(root, found),
        Kind.RAMALAMA: lambda: ramalama(root, found),
    }[location.kind]()


def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _get(value, *keys):
    """`value[k1][k2]...`, or None where a step is not an object."""
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _str(value) -> str | None:
    return value if isinstance(value, str) else None


# --------------------------------------------------------------------------------------------------------- LM Studio

def lm_studio(root: Path, found: list[Entry]) -> None:
    """LST-007: GGUF files three levels down, a projector among them (LST-024); LST-026: a model folder's GGUF entries
    are kept together."""
    for publisher in (p for p in sorted_dir(root) if p.is_dir()):
        for model in (p for p in sorted_dir(publisher) if p.is_dir()):
            for file in sorted_dir(model):
                if file.is_file():
                    entry = gguf_entry(strip_gguf(relative(root, file)), file)
                    if entry is not None:
                        entry._groups = [f"folder:{model}"]
                        found.append(entry)


# ------------------------------------------------------------------------------------------------------------ Ollama

_PUBLIC = "registry.ollama.ai"
_LIST = "application/vnd.ollama.manifest.list.v2+json"
_MODEL = "application/vnd.ollama.image.model"
_TENSOR = "application/vnd.ollama.image.tensor"
_PROJECTOR = "application/vnd.ollama.image.projector"


def _four_deep(folder: Path, prefix: list[str], out: list[tuple[list[str], Path]]) -> None:
    for path in sorted_dir(folder):
        names = prefix + [path.name]
        if len(names) == 4:
            if path.is_file():
                out.append((names, path))
        elif path.is_dir():
            _four_deep(path, names, out)


def _ollama_blob(root: Path, digest) -> Path | None:
    if not isinstance(digest, str) or not digest.startswith("sha256:"):
        return None
    hex_ = digest[len("sha256:"):]
    if len(hex_) != 64 or not all(c in "0123456789abcdef" for c in hex_):
        return None
    path = root / "blobs" / f"sha256-{hex_}"
    return path if path.is_file() else None


def _is_gguf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def ollama(root: Path, found: list[Entry]) -> None:
    """LST-008: Ollama's two trees of names, manifest lists, GGUF and other models."""
    seen: set[str] = set()
    for tree in ("manifests-v2", "manifests"):
        names: list[tuple[list[str], Path]] = []
        _four_deep(root / tree, [], names)
        names.sort(key=lambda n: (n[0], str(n[1])))
        for (host, namespace, model, tag), path in names:
            host = host.replace("%3A", ":")
            host = _PUBLIC if host == "ollama.com" else host
            if (host, namespace) == (_PUBLIC, "library"):
                name = f"ollama:{model}:{tag}"
            elif host == _PUBLIC:
                name = f"ollama:{namespace}/{model}:{tag}"
            else:
                name = f"ollama:{host}/{namespace}/{model}:{tag}"
            if name.lower() in seen:
                continue
            seen.add(name.lower())
            manifest = _json(path)
            manifest = _resolve_list(root, manifest) if manifest is not None else None
            if manifest is not None:
                found.extend(_ollama_entry(root, name, manifest))


def _resolve_list(root: Path, manifest):
    if not isinstance(manifest, dict) or manifest.get("mediaType") != _LIST:
        return manifest
    entries = manifest.get("manifests")
    if not isinstance(entries, list):
        return None
    present = [e for e in entries if _ollama_blob(root, _get(e, "digest")) is not None]
    chosen = next((e for e in present if _get(e, "format") == "gguf"), present[0] if present else None)
    if chosen is None:
        return None
    single = _json(_ollama_blob(root, chosen["digest"]))
    if isinstance(single, dict) and single.get("format") is None:
        single["format"] = chosen.get("format")
    return single


def _ollama_entry(root: Path, name: str, manifest) -> list[Entry]:
    """The entry of one manifest, and of its projectors (LST-025)."""
    layers = _get(manifest, "layers")
    if not isinstance(layers, list):
        return []
    config_path = _ollama_blob(root, _get(manifest, "config", "digest"))
    config = _json(config_path) if config_path else None
    fmt = _str(_get(config, "model_format")) or _str(_get(manifest, "format")) or ""
    quant = _str(_get(config, "file_type")) or ""

    def of(kind: str) -> list[tuple[Path, int]] | None:
        out = []
        for layer in layers:
            if _get(layer, "mediaType") == kind:
                path = _ollama_blob(root, _get(layer, "digest"))
                if path is None:
                    return None
                out.append((path, size(path)))
        return out

    if fmt in ("", "gguf"):
        parts = of(_MODEL)
        if not parts or not all(_is_gguf(p) for p, _ in parts):
            return []
        entry = Entry(name, parts[0][0], Format.GGUF, quant=quant, bytes=sum(b for _, b in parts))
        if len(parts) > 1:
            entry.parts = [p for p, _ in parts]
        # LST-025: each projector layer whose blob is present and is GGUF, kept together with the model.
        entry._groups = [f"model:{name}"]
        blobs = (_ollama_blob(root, _get(l, "digest")) for l in layers if _get(l, "mediaType") == _PROJECTOR)
        projectors = [p for p in blobs if p is not None and _is_gguf(p)]
        return [entry] + [role_entry(entry, Role.PROJECTOR, i, p) for i, p in enumerate(projectors)]
    # LST-008: the tensor layers whose blobs are present; a missing one counts nothing.
    tensors = [_ollama_blob(root, _get(l, "digest")) for l in layers if _get(l, "mediaType") == _TENSOR]
    return [Entry(name, root / "blobs", Format.OTHER, quant=quant, bytes=sum(size(p) for p in tensors if p),
                  note=f"an Ollama {fmt} model, not a GGUF file")]


# ----------------------------------------------------------------------------------------------------------- GPT4All

def gpt4all(root: Path, depth: int, found: list[Entry]) -> None:
    """LST-009: every `.gguf` file within the depth whose name does not start with `incomplete`."""
    visited: set[str] = set()

    def read(folder: Path, level: int) -> None:
        real = os.path.realpath(folder)
        if level >= depth or real in visited:
            return
        visited.add(real)
        for path in sorted_dir(folder):
            if path.is_dir():
                read(path, level + 1)
            elif path.name.endswith(".gguf") and not path.name.startswith("incomplete"):
                parsed = GgufName.parse(path.name)
                found.append(Entry(strip_gguf(relative(root, path)), path, Format.GGUF,
                                   quant=parsed.tag if parsed else "", bytes=size(path)))

    read(root, 0)


# -------------------------------------------------------------------------------------------------------- ModelScope

def _folders(folder: Path) -> list[Path]:
    return [p for p in sorted_dir(folder) if p.is_dir() and not p.name.startswith(".")]


def modelscope(root: Path, found: list[Entry]) -> None:
    """LST-010: the current layout's revisions, then the older layouts; each real folder once."""
    seen: set[str] = set()
    models = root / "models"
    for repo in _folders(models):
        if "--" in repo.name:
            owner, model = repo.name.split("--", 1)
            for snapshot in _folders(repo / "snapshots"):
                at = "" if snapshot.name == "master" else f"@{snapshot.name}"
                _modelscope_folder(f"{owner}/{model}", at, snapshot, seen, found)
    for base in (models, root / "hub" / "models"):
        for owner in (o for o in _folders(base) if "--" not in o.name):
            for repo in _folders(owner):
                _modelscope_folder(f"{owner.name}/{repo.name.replace('___', '.')}", "", repo, seen, found)


def _modelscope_folder(repo: str, at: str, folder: Path, seen: set[str], found: list[Entry]) -> None:
    real = os.path.realpath(folder)
    if real in seen:
        return
    seen.add(real)
    whole = directory_entry(f"modelscope:{repo}{at}", folder)
    if not (folder / "model_index.json").is_file():
        files: list[str] = []
        list_files(folder, folder, files)
        for file in sorted(files):
            if not file.endswith(".gguf"):
                continue
            parsed = GgufName.parse(file)
            tag = parsed.tag if parsed and is_gguf_model(file) else ""  # LST-010 as LST-005, LST-024
            entry = gguf_entry(f"modelscope:{repo}:{tag}{at}" if tag else f"modelscope:{repo}/{file}{at}",
                               folder / file)
            if entry is None:
                continue
            entry._groups = [f"snapshot:{folder}"]
            if any(e.id == entry.id for e in found):
                entry.id = f"modelscope:{repo}/{file}{at}"
            found.append(entry)
    if whole is not None:
        found.append(whole)


# --------------------------------------------------------------------------------------------------------------- Jan

def jan(data: Path, depth: int, found: list[Entry]) -> None:
    """LST-011: a model per `model.yml` below `llamacpp/models/`."""
    models = data / "llamacpp" / "models"
    visited: set[str] = set()

    def read(folder: Path, level: int) -> None:
        real = os.path.realpath(folder)
        if level > depth or real in visited:
            return
        visited.add(real)
        try:
            text = (folder / "model.yml").read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            text = None
        if text is not None:
            found.extend(_jan_model(data, folder, relative(models, folder), text))
            return
        for sub in sorted_dir(folder):
            if sub.is_dir() and not sub.name.startswith("."):
                read(sub, level + 1)

    read(models, 0)


def _jan_model(data: Path, folder: Path, id: str, text: str) -> list[Entry]:
    def at(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else data / path

    value = yaml_scalar(text, "model_path")
    if value is None or not at(value).is_file():
        return []
    path = at(value)
    parsed = GgufName.parse(f"{id}.gguf")
    entry = Entry(f"jan:{id}", path, Format.GGUF, quant=parsed.tag if parsed else "", bytes=size(path),
                  _groups=[f"model:{id}"])
    # LST-025: `mmproj_path`, read as `model_path` is, a projector; `mtp.gguf`, a draft model.
    found = [entry]
    projector = yaml_scalar(text, "mmproj_path")
    if projector is not None and at(projector).is_file():
        found.append(role_entry(entry, Role.PROJECTOR, 0, at(projector)))
    if (folder / "mtp.gguf").is_file():
        found.append(role_entry(entry, Role.DRAFT, 0, folder / "mtp.gguf"))
    return found


def yaml_scalar(text: str, key: str) -> str | None:
    """LST-019: the value of a top-level `key: value` line, plain or quoted."""
    line = next((l for l in text.splitlines() if l.startswith(key) and l[len(key):].startswith(":")), None)
    if line is None:
        return None
    value = line[len(key) + 1:].strip()
    if len(value) >= 2 and value.startswith("'") and value.endswith("'"):
        return value[1:-1].replace("''", "'")
    if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
        out, chars = [], iter(value[1:-1])
        for c in chars:
            if c == "\\":
                nxt = next(chars, None)
                if nxt not in ("\\", '"'):
                    return None
                out.append(nxt)
            else:
                out.append(c)
        return "".join(out)
    plain = value.split(" #", 1)[0].strip()
    return plain if plain and plain[0] not in "|>[{&*!" else None


# ----------------------------------------------------------------------------------------------- Docker Model Runner

_GGUF_LAYERS = ("application/vnd.docker.ai.gguf.v3", "application/vnd.cncf.model.weight.v1.gguf")


def docker(root: Path, found: list[Entry]) -> None:
    """LST-012: one entry per tag, from a model's GGUF layers, when every layer is present."""
    if _get(_json(root / "layout.json"), "version") != "1.0.0":
        return
    models = _get(_json(root / "models.json"), "models")
    for model in models if isinstance(models, list) else []:
        id_ = _str(_get(model, "id"))
        if id_ is None or ":" not in id_:
            continue
        algorithm, hex_ = id_.split(":", 1)
        manifest = _json(root / "manifests" / algorithm / hex_)
        if manifest is None:
            continue

        def blob(digest) -> Path | None:
            if not isinstance(digest, str) or ":" not in digest:
                return None
            a, h = digest.split(":", 1)
            return root / "blobs" / a / h

        layers = _get(manifest, "layers")
        layers = [(_str(_get(l, "mediaType")) or "", blob(_get(l, "digest"))) for l in
                  (layers if isinstance(layers, list) else [])]
        if any(p is None or not p.is_file() for _, p in layers):
            continue
        parts = [p for t, p in layers if t in _GGUF_LAYERS]
        total = sum(size(p) for p in parts)
        tags = _get(model, "tags")
        for tag in (t for t in (tags if isinstance(tags, list) else []) if isinstance(t, str)):
            if parts:
                entry = Entry(f"docker:{tag}", parts[0], Format.GGUF, bytes=total)
            else:
                entry = Entry(f"docker:{tag}", root / "blobs", Format.OTHER, bytes=total,
                              note="a model with no GGUF layer (safetensors), in Docker Model Runner's store")
            if len(parts) > 1:
                entry.parts = list(parts)
            # LST-025: the projector layer of a model with GGUF layers.
            entry._groups = [f"model:{tag}"]
            found.append(entry)
            projectors = [p for t, p in layers if parts and t == "application/vnd.docker.ai.mmproj"]
            found.extend(role_entry(entry, Role.PROJECTOR, i, p) for i, p in enumerate(projectors))


# ---------------------------------------------------------------------------------------------------------- RamaLama

def _is_ramalama_model(folder: Path) -> bool:
    return all((folder / d).is_dir() for d in ("refs", "blobs", "snapshots"))


def ramalama(store: Path, found: list[Entry]) -> None:
    """LST-013: `store/<transport>/[<organisation>/]<name>/`, one entry per tag."""
    for transport in _folders(store / "store"):
        for first in _folders(transport):
            if _is_ramalama_model(first):
                _ramalama_model(transport.name, first.name, first, found)
                continue
            for second in (s for s in _folders(first) if _is_ramalama_model(s)):
                _ramalama_model(transport.name, f"{first.name}/{second.name}", second, found)


def _ramalama_model(transport: str, name: str, folder: Path, found: list[Entry]) -> None:
    refs = [p for p in sorted_dir(folder / "refs") if p.is_file()]
    # A tag's JSON file before its text file (LST-013).
    refs.sort(key=lambda p: (p.name.removesuffix(".json"), not p.name.endswith(".json")))
    tags: set[str] = set()
    for path in refs:
        tag = path.name.removesuffix(".json")
        ref = _read_ref(path)
        if ref is None or tag in tags:
            continue
        tags.add(tag)
        snapshot, files = ref
        snap = folder / "snapshots" / snapshot
        if any(not (snap / f).is_file() for f, _ in files):
            continue
        parts = [snap / f for f, role in files if role == "model"]
        id_ = f"{transport}://{name}:{tag}"
        if parts:
            parsed = GgufName.parse(parts[0].name)
            entry = Entry(id_, parts[0], Format.GGUF, quant=parsed.tag if parsed else "")
        else:
            entry = Entry(id_, snap, Format.OTHER, note="a model with no GGUF file (safetensors), in RamaLama's store")
        entry.bytes = sum(size(p) for p in parts)
        if len(parts) > 1:
            entry.parts = parts
        # LST-025: the ref's projectors, for a model with a model file.
        entry._groups = [f"model:{id_}"]
        found.append(entry)
        projectors = [snap / f for f, role in files if parts and role == "mmproj"]
        found.extend(role_entry(entry, Role.PROJECTOR, i, p) for i, p in enumerate(projectors))


def _read_ref(path: Path) -> tuple[str, list[tuple[str, str]]] | None:
    """A ref file's snapshot and its files, each with what it is: `model` (a GGUF file of the model), `mmproj` (its
    projector) or empty."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    if path.suffix == ".json":
        try:
            value = json.loads(text)
        except ValueError:
            return None
        files, snapshot = _get(value, "files"), _get(value, "hash")
        if not isinstance(files, list) or not isinstance(snapshot, str):
            return None
        roles = {"gguf": "model", "mmproj": "mmproj"}
        return snapshot, [(f["name"], roles.get(f["type"], "") if isinstance(f.get("type"), str) else "")
                          for f in files if isinstance(f, dict) and isinstance(f.get("name"), str)]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    # As RamaLama reads its own text refs: a `.gguf` file starting `mmproj` is the projector.
    def role(f: str) -> str:
        return "" if not f.endswith(".gguf") else "mmproj" if f.startswith("mmproj") else "model"

    return lines[0], [(f, role(f)) for f in lines[1:]]
