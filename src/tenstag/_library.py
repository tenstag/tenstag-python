"""The library: the models in every location, the names that lead to them, and their tags.

`Library.resolve` takes a name and tries, in order (tenstag specs/names.md NAM-001):

    1. a path that exists                       /data/m.gguf, ./Qwen3-0.6B
    2. a nickname from the configuration        small               -> its target, resolved again
    3. the id of a model not from the Hugging   ollama:qwen3:0.6b, gguf/qwen3-0.6b-q8_0
       Face cache, ignoring ASCII case
    4. a Hugging Face repository name           org/name[:quant][@revision]: the model the cache holds
    5. any other id, ignoring ASCII case        Qwen/Qwen3-0.6B-GGUF/model.gguf
    6. a search                                 every word in the id, file name or tags: "qwen3 0.6 q8"

A search that matches several models is an error listing them. Nothing is downloaded.

Tags (tags.md) are kept by identity (fingerprint.md), and owned by the program that wrote them.

Spec: tenstag specs/names.md NAM-001 to NAM-006, tags.md, fingerprint.md.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ._errors import Ambiguous, NotFound, TagError
from ._fingerprint import Cache, members, path_text, set_identity, sha256_file
from ._gguf import best_model
from ._locations import Locations
from ._scan import Entry, ascii_lower, entry_for_path, scan
from ._tags import OwnerTags, Store, Tags, apply, is_owner, parse_tag

log = logging.getLogger("tenstag")

_SAFE_REVISION = re.compile(r"\s")


@dataclass(frozen=True)
class HubRef:
    """A Hugging Face repository name, `org/name[:quant][@revision]` (NAM-003)."""

    repo: str
    quant: str | None = None
    revision: str | None = None

    @classmethod
    def parse(cls, name: str) -> HubRef | None:
        """The repository name `name`, or None when it is not one.

        SPEC tenstag specs/names.md NAM-003 (MUST): `hf.co/` or `huggingface.co/` in front removed; at the last `@`, a
        revision non-empty, without `..` and whitespace; at the first `:`, a quant of letters, digits, `_`, `.` and
        `-`; the repository as llama.cpp checks it.
        """
        for prefix in ("hf.co/", "huggingface.co/"):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        revision = None
        if "@" in name:
            name, revision = name.rsplit("@", 1)
            if not revision or ".." in revision or _SAFE_REVISION.search(revision):
                return None
        quant = None
        if ":" in name:
            name, quant = name.split(":", 1)
            if not quant or not all(c.isascii() and (c.isalnum() or c in "_.-") for c in quant):
                return None
        if not _valid_repo(name):
            return None
        return cls(name, quant, revision)

    def __str__(self) -> str:
        return self.repo + (f":{self.quant}" if self.quant else "") + (f"@{self.revision}" if self.revision else "")


def _valid_repo(repo: str) -> bool:
    """NAM-003 step 4: 1 to 256 bytes, one `/`, ASCII letters, digits and `_`, with `/`, `.` and `-` only between."""
    base = lambda c: c.isascii() and (c.isalnum() or c == "_")  # noqa: E731
    if not 1 <= len(repo.encode("utf-8")) <= 256 or repo.count("/") != 1:
        return False
    for i, c in enumerate(repo):
        if base(c):
            continue
        if c in "/.-" and 0 < i < len(repo) - 1 and base(repo[i - 1]) and base(repo[i + 1]):
            continue
        return False
    return True


def _hex40(text: str) -> bool:
    return len(text) == 40 and all(c in "0123456789abcdefABCDEF" for c in text)


class Library:
    """The models in every location, the names that lead to them, and their tags.

    `Library.open()` reads the person's configuration; `Library(locations)` takes the locations a program built. Give
    `owner` and `version` (`Library.open(owner="com.example.myapp", version=1)`, or `set_owner`) to write tags.
    """

    def __init__(self, locations: Locations, *, owner: str | None = None, version: int = 0) -> None:
        self.locations = locations
        self._entries: list[Entry] | None = None
        self._store = Store(locations.cache)
        self._cache = Cache(locations.cache)
        self._only: Callable[[Entry], bool] | None = None
        self._owner: tuple[str, int] | None = None
        if owner is not None:
            self.set_owner(owner, version)

    @classmethod
    def open(cls, *, owner: str | None = None, version: int = 0) -> Library:
        """A library over the process's environment and the person's configuration file (`Locations.load`)."""
        return cls(Locations.load(), owner=owner, version=version)

    # ------------------------------------------------------------------------------------------------------ owners

    def set_owner(self, owner: str, version: int = 0) -> None:
        """From now on, the tags this library writes and reads as its own are `owner`'s, written at `version`.

        SPEC tenstag specs/tags.md TAG-009 (MUST): through this library a program writes only its own tags and reads
        anyone's (TAG-012: owner names are unchecked and the files are plain files; it is no protection). TAG-010
        (MUST): its tags written at another version count as missing, and its first write replaces them. TAG-011
        (SHOULD): a name no other program will choose, a reverse domain name (`com.example.myapp`) or a GitHub
        `user/repository` in lower case. Raises `TagError` for a name that is not an owner name.
        """
        if not is_owner(owner):
            raise TagError(f"{owner!r} is not an owner name: 1 to 128 lowercase letters, digits, `-`, `_`, `.` and "
                           "`/`, starting with a letter or a digit (a reverse domain name, com.example.myapp, or a "
                           "GitHub user/repository)")
        if isinstance(version, bool) or not isinstance(version, int) or not 0 <= version < 1 << 32:
            raise TagError(f"an owner's version is a whole number from 0 to 4294967295, not {version!r}")
        self._owner = (owner, version)

    @property
    def owner(self) -> tuple[str, int] | None:
        """The tag owner and version, if one was given."""
        return self._owner

    def _me(self, call: str) -> tuple[str, int]:
        if self._owner is None:
            raise TagError(f"{call} needs a tag owner: open the library with an owner, or call set_owner")
        return self._owner

    # ----------------------------------------------------------------------------------------------------- listing

    def only(self, rule: Callable[[Entry], bool] | None) -> None:
        """From now on, lists, searches, tag queries and names see only the models `rule` keeps (NAM-006); None keeps
        every model again. tenstag does not say what a model is for: the rule is the program's (`lambda e: e.format
        is Format.GGUF`). A path given to `resolve` is taken whatever the rule says."""
        self._only = rule
        self._entries = None

    def entries(self) -> list[Entry]:
        """Every model found that the rule keeps, scanning the locations the first time."""
        if self._entries is None:
            entries = scan(self.locations.read)
            self._entries = [e for e in entries if self._only is None or self._only(e)]
        return self._entries

    def stored_with(self, entry: Entry) -> list[Entry]:
        """The entries (that the `only` rule keeps) stored together with `entry` (`entry.stored_with`, LST-026): the other
        GGUF files of its folder or snapshot, or the model and the projector its store names for it. Where they are,
        not whether they fit: a program that needs to know reads the files."""
        return [e for e in self.entries() if e.id in entry.stored_with]

    def rescan(self) -> None:
        """Forgets what was found, so that the next call scans again (after a program adds or removes a model)."""
        self._entries = None

    def search(self, query: str) -> list[Entry]:
        """Every model whose id, file name or tags (every owner's keys and values) hold every word of `query`, ignoring
        case; every model for an empty query (NAM-005). Only models whose identity is already cached have their tags
        read, so a search never reads a model."""
        words = [w.lower() for w in query.split()]
        tagged = {identity: owners for identity, owners, _ in self._store.all()}
        found = []
        for entry in self.entries():
            text = f"{entry.id} {entry.path.name}"
            if tagged and (identity := self._known_identity(entry)) in tagged:
                text += Tags(tagged[identity], None).text()
            text = text.lower()
            if all(w in text for w in words):
                found.append(entry)
        self._cache.save()
        return found

    def resolve(self, name: str) -> Entry:
        """The model `name` names (NAM-001). Raises `NotFound`, or `Ambiguous` with the candidates."""
        return self._resolve(name, 0)

    def _resolve(self, name: str, depth: int) -> Entry:
        if os.path.exists(name):
            entry = entry_for_path(Path(name))
            if entry is None:
                raise NotFound(name, ": it is neither a model file nor a model directory")
            return entry
        target = self.locations.names.get(name)
        if target is not None:
            if depth >= 4:
                raise NotFound(name, ": its nickname leads to nicknames four deep")
            return self._resolve(target, depth + 1)
        lower = ascii_lower(name)
        for entry in self.entries():
            if entry.hub is None and ascii_lower(entry.id) == lower:
                return entry
        hub = HubRef.parse(name)
        if hub is not None:
            entry = self.cached(hub)
            if entry is None:
                raise NotFound(name, ": the Hugging Face cache does not hold it")
            return entry
        for entry in self.entries():
            if ascii_lower(entry.id) == lower:
                return entry
        found = self.search(name)
        if len(found) == 1:
            return found[0]
        if not found:
            raise NotFound(name, ": no model's id or tags hold every word")
        raise Ambiguous(name, [e.id for e in found])

    def cached(self, hub: HubRef) -> Entry | None:
        """The model the Hugging Face cache holds for `hub`, chosen as huggingface_hub and llama.cpp choose (NAM-004)."""
        repo = ascii_lower(hub.repo)
        in_repo = [e for e in self.entries() if e.hub is not None and ascii_lower(e.hub.repo) == repo]
        commit = None
        if hub.revision is not None and _hex40(hub.revision):
            commit = hub.revision.lower()
        elif hub.revision is not None:
            commit = next((e.hub.commit for e in in_repo if hub.revision in e.hub.refs), None)
        else:
            main = next((e.hub for e in in_repo if "main" in e.hub.refs), None)
            if main is None:
                with_refs = [e.hub for e in in_repo if e.hub.refs]
                main = min(with_refs, key=lambda h: h.refs[0]) if with_refs else None
            commit = main.commit if main else None
        if commit is None:
            return None
        candidates = [e for e in in_repo if e.hub.commit == commit]
        files = [e.hub.file for e in candidates if e.hub.file]
        chosen = best_model(files, hub.quant)
        if chosen is not None:
            return next(e for e in candidates if e.hub.file == chosen)
        if hub.quant is None and not files:
            return next((e for e in candidates if e.hub.file == ""), None)
        return None

    # ------------------------------------------------------------------------------------------------------ identity

    def identity(self, entry: Entry) -> str:
        """The identity of the entry's model, `tfp1:<64 hex>`: from the fingerprint cache when its files have not
        changed, else read (at most about 33 MiB of each). Raises `TagError` for a model with no files to identify it
        by (an `other` entry), `OSError` when a file cannot be read."""
        try:
            return self._identity(entry)
        finally:
            self._cache.save()

    def _identity(self, entry: Entry) -> str:
        identity = set_identity([self._cache.file_identity(f) for f in members(entry)])
        if identity is None:
            raise TagError(f"{entry.id}: it has no files to identify it by")
        return identity

    def _known_identity(self, entry: Entry) -> str | None:
        ids = [self._cache.known(f) for f in members(entry)]
        return set_identity(ids) if all(ids) else None  # type: ignore[arg-type]

    @staticmethod
    def _model_bytes(entry: Entry) -> int:
        total = 0
        for f in members(entry):
            try:
                total += f.stat().st_size
            except OSError:
                pass
        return total

    @staticmethod
    def _seen(entry: Entry) -> str | None:
        try:
            return path_text(os.path.realpath(entry.path))
        except OSError:
            return None

    # ---------------------------------------------------------------------------------------------------------- tags

    def tags(self, entry: Entry) -> Tags:
        """The entry's tags, of every owner: `.value(key)` and the like read the program's own (`.mine()`); `.of(owner)`
        another program's."""
        return Tags(self._store.tags(self.identity(entry)), self._owner)

    def tag(self, entry: Entry, tag: str) -> None:
        """Sets the program's tag `tag`: a word (`chat`) or `key=value` (`arch=qwen3`), replacing the key's value if
        it has one. Changes no other owner's tags.

        Tags are a cache (TAG-008): keep in them what the program can work out again from the model. Raises `TagError`
        without an owner, for a tag that is not one, or past 1,024 tags.
        """
        owner, version = self._me("tag")
        parse_tag(tag)
        identity = self.identity(entry)
        self._store.change(identity, owner, version, self._model_bytes(entry), self._seen(entry),
                           self._known_sha256(entry), lambda tags: apply(tags, tag))

    def untag(self, entry: Entry, key: str) -> None:
        """Removes the program's key `key`, whatever its value; nothing when it has no such key."""
        owner, version = self._me("untag")
        if parse_tag(key)[1] is not None:
            raise TagError(f"{key!r}: untag takes a key, not a key and a value")
        identity = self.identity(entry)
        if not Tags(self._store.tags(identity), self._owner).has(key):
            return
        self._store.change(identity, owner, version, self._model_bytes(entry), self._seen(entry), None,
                           lambda tags: tags._remove(key))

    def untag_all(self, entry: Entry) -> None:
        """Removes every one of the program's tags of the model, and no other program's."""
        owner, version = self._me("untag_all")
        identity = self.identity(entry)
        if owner not in self._store.tags(identity):
            return
        self._store.change(identity, owner, version, self._model_bytes(entry), None, None, lambda tags: tags._clear())

    def tagged(self, query: str) -> list[Entry]:
        """Every model the program has tagged `query`: a key (any value or none) or `key=value` (exactly), among its
        own tags at its version (TAG-005). Only models of a matching tag file's size are identified."""
        self._me("tagged")
        key, value = parse_tag(query)
        return self._matching(lambda tags: tags.mine().matches(key, value))

    def tagged_with(self, key: str, item: str) -> list[Entry]:
        """Every model whose value of the program's `key` holds the item `item` (TAG-006)."""
        self._me("tagged_with")
        if parse_tag(key)[1] is not None:
            raise TagError(f"{key!r}: tagged_with takes a key, not a key and a value")
        return self._matching(lambda tags: item in tags.mine().value_set(key))

    def tagged_by(self, owner: str, query: str) -> list[Entry]:
        """Every model another program, `owner`, has tagged `query`, whatever the version. Needs no owner of its own."""
        key, value = parse_tag(query)
        return self._matching(lambda tags: tags.of(owner).matches(key, value))

    def tagged_where(self, test: Callable[[Tags], bool]) -> list[Entry]:
        """Every model whose tags `test` accepts: any other question, across owners."""
        return self._matching(test)

    def _matching(self, test: Callable[[Tags], bool]) -> list[Entry]:
        wanted = {identity: size for identity, owners, size in self._store.all() if test(Tags(owners, self._owner))}
        if not wanted:
            return []
        sizes = set(wanted.values())
        found = []
        for entry in self.entries():
            if 0 not in sizes and self._model_bytes(entry) not in sizes:
                continue
            try:
                if self._identity(entry) in wanted:
                    found.append(entry)
            except (OSError, TagError) as e:
                log.debug("%s: not identified (%s)", entry.id, e)
        self._cache.save()
        return found

    def previous(self, entry: Entry) -> tuple[str, Tags] | None:
        """The identity the entry's file had before its contents last changed, and that identity's tags, when the cache
        remembers one. Only a model of one file has one."""
        self.identity(entry)
        files = members(entry)
        if len(files) != 1:
            return None
        identity = self._cache.previous(files[0])
        return (identity, Tags(self._store.tags(identity), self._owner)) if identity else None

    def verify(self, entry: Entry, progress: Callable[[int, int], None] | None = None) -> str:
        """The full SHA-256 of a model of one file, reading every byte; recorded in the cache and the tag file."""
        files = members(entry)
        if len(files) != 1:
            raise TagError(f"{entry.id}: a SHA-256 is of a model of one file")
        identity = self.identity(entry)
        sha = sha256_file(files[0], progress)
        self._cache.set_read_sha256(files[0], sha)
        self._cache.save()
        self._store.record_sha256(identity, sha, "read")
        return sha

    def sha256(self, entry: Entry) -> str | None:
        """A one-file model's SHA-256 known without reading it: its store's name for the file (fingerprint-cache.md
        TFC-006), or an earlier `verify`. A Hugging Face cache name is the Hub's claim, unchecked."""
        self.identity(entry)
        known = self._known_sha256(entry)
        return known[0] if known else None

    def _known_sha256(self, entry: Entry) -> tuple[str, str] | None:
        files = members(entry)
        return self._cache.sha256(files[0]) if len(files) == 1 else None

    def clean_tags(self) -> int:
        """Removes leftover temporary files and the cache rows of files gone from folders still there. No tags."""
        return self._cache.clean() + self._store.clean()


__all__ = ["HubRef", "Library", "OwnerTags", "Tags"]
