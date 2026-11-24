"""Tags: what programs worked out about models, kept by identity and by owner.

A tag is a word or a key and a value (`arch=qwen3`). Every tag has an *owner*, the program that wrote it, and that
program's version: through this library a program writes only its own tags and reads anyone's (a courtesy between
programs, not a protection: TAG-012). An owner's tags written at another version count as missing to it. Tags are a
cache (TAG-008), kept in the cache folder, and may be deleted at any time.

    <cache folder>/tags/tfp1/<64 hex>.json      one identity's tags
    {
      "format": "tenstag-tags/2",
      "identity": "tfp1:<64 hex>",
      "tags": {"com.example.chatrun": {"version": 2, "tags": {"arch": "qwen3", "context": "32768"}}},
      "bytes": 639446688,
      "seen": [{"path": "/models/m.gguf", "time": "2026-11-23T14:02:11Z"}]
    }
    <cache folder>/tags/tfp1/<64 hex>.lock      its lock, held while writing

Spec: tenstag specs/tags.md TAG-001 to TAG-012 and specs/tag-store.md TGS-001 to TGS-008. Any other implementation of
tenstag reads and writes the same files.

This module does not find models or compute identities; the `Library` does, and calls it.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from ._errors import TagError
from ._fingerprint import is_hex64, to_json_bytes, write_replacing
from ._locking import locked

log = logging.getLogger("tenstag")

#: TGS-003: the tag file's format.
FORMAT = "tenstag-tags/2"
#: TGS-004: the format before owners, read as no tags and replaced at the next write.
FORMAT_1 = "tenstag-tags/1"
#: TAG-007: the most tags an owner has of a model.
MOST_TAGS = 1024
#: TGS-003: the most paths kept in `seen`.
MOST_SEEN = 16
#: TGS-004: a file over this size need not be read.
MOST_FILE = 1 << 20

_SPACES = {0x20, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000}


def _is_control(c: str) -> bool:
    """TAG-002: U+0000 to U+001F, U+007F, U+0080 to U+009F."""
    return ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F


def _check_key(key: str) -> str | None:
    if not 1 <= len(key.encode("utf-8")) <= 256:
        return "a key is 1 to 256 bytes"
    if any(c == "=" or _is_control(c) or ord(c) in _SPACES for c in key):
        return "a key holds no space, `=` or control character"
    return None


def _check_value(value: str) -> str | None:
    if not 1 <= len(value.encode("utf-8")) <= 4096:
        return "a value is 1 to 4096 bytes (`key=` with nothing after is not a tag)"
    if any(_is_control(c) for c in value):
        return "a value holds no control character"
    return None


def parse_tag(text: str) -> tuple[str, str | None]:
    """The key and the value (None for a word) of the tag `text`.

    SPEC tenstag specs/tags.md TAG-001 (MUST): split at the first `=`. TAG-002 (MUST): a key is 1 to 256 bytes with no
    `=`, control or space. TAG-003 (MUST): a value is 1 to 4,096 bytes with no control. Raises `TagError` saying why
    `text` is not a tag.
    """
    key, sep, value = text.partition("=")
    why = _check_key(key) or (_check_value(value) if sep else None)
    if why:
        raise TagError(f"{text!r} is not a tag: {why}")
    return key, value if sep else None


def is_owner(name: str) -> bool:
    """Whether `name` is an owner name.

    SPEC tenstag specs/tags.md TAG-009 (MUST): 1 to 128 bytes of lowercase ASCII letters, digits, `-`, `_`, `.` and
    `/`, starting with a letter or a digit, a `/` only between two other characters. TAG-011 (SHOULD): one no other
    program will choose, a reverse domain name (`com.example.chatrun`) or a GitHub `user/repository` in lower case.
    """
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789-_./")
    return (isinstance(name, str) and 1 <= len(name) <= 128 and set(name) <= allowed and name[0] not in "-_./"
            and not name.endswith("/") and "//" not in name)


def value_set(value: str) -> set[str]:
    """TAG-006: a value's items: split at `,`, trimmed of spaces (U+0020), without empty ones."""
    return {part.strip(" ") for part in value.split(",")} - {""}


class OwnerTags:
    """One owner's tags of a model: each key once, with or without a value (TAG-004), and the owner's version that
    wrote them (TAG-010)."""

    def __init__(self, version: int = 0, tags: dict[str, str | None] | None = None) -> None:
        self.version = version
        self._map: dict[str, str | None] = dict(tags or {})

    def has(self, key: str) -> bool:
        """Whether the key is there, with or without a value."""
        return key in self._map

    def value(self, key: str) -> str | None:
        """The value of `key` exactly as written; None for a word or a key not there."""
        return self._map.get(key)

    def value_set(self, key: str) -> set[str]:
        """The items of `key`'s value (TAG-006); empty for a word or a key not there."""
        value = self._map.get(key)
        return value_set(value) if value is not None else set()

    def words(self) -> list[str]:
        """The keys with no value, in key order."""
        return [k for k, v in sorted(self._map.items()) if v is None]

    def items(self) -> list[tuple[str, str | None]]:
        """Every key and its value, in key order."""
        return sorted(self._map.items())

    def __len__(self) -> int:
        return len(self._map)

    def __bool__(self) -> bool:
        return bool(self._map)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, OwnerTags) and (self.version, self._map) == (other.version, other._map)

    def __repr__(self) -> str:
        return f"OwnerTags(version={self.version}, tags={dict(self.items())!r})"

    def matches(self, key: str, value: str | None) -> bool:
        """TAG-005: has the key (value None), or has exactly that value."""
        return self.has(key) if value is None else self._map.get(key) == value

    def _set(self, key: str, value: str | None) -> None:
        if key not in self._map and len(self._map) >= MOST_TAGS:
            raise TagError(f"an owner has at most {MOST_TAGS} tags of a model")
        self._map[key] = value

    def _remove(self, key: str) -> None:
        self._map.pop(key, None)

    def _clear(self) -> None:
        self._map.clear()


_NONE = OwnerTags()


class Tags:
    """A model's tags, of every owner, as a program sees them: its own (written at its version) and any other
    owner's by name."""

    def __init__(self, owners: dict[str, OwnerTags], me: tuple[str, int] | None) -> None:
        self._owners = owners
        self._me = me

    def mine(self) -> OwnerTags:
        """The program's own tags at its version; none when written at another version (TAG-010), or without an
        owner."""
        if self._me is None:
            return _NONE
        tags = self._owners.get(self._me[0])
        return tags if tags is not None and tags.version == self._me[1] else _NONE

    def of(self, owner: str) -> OwnerTags:
        """The owner `owner`'s tags, whatever version wrote them (`.version` says which)."""
        return self._owners.get(owner, _NONE)

    def owners(self) -> Iterator[tuple[str, OwnerTags]]:
        """Every owner with tags of this model, in owner order."""
        return iter(sorted(self._owners.items()))

    def has(self, key: str) -> bool:
        """Whether the program's own tags hold `key`."""
        return self.mine().has(key)

    def value(self, key: str) -> str | None:
        """The program's own value of `key`, exactly as written."""
        return self.mine().value(key)

    def value_set(self, key: str) -> set[str]:
        """The items of the program's own `key`'s value."""
        return self.mine().value_set(key)

    def is_empty(self) -> bool:
        """Whether no owner has tags of this model."""
        return not any(self._owners.values())

    def text(self) -> str:
        """Every owner's keys and values, in owner then key order, for a search (names.md NAM-005)."""
        return "".join(f" {k} {v or ''}" for _, tags in self.owners() for k, v in tags.items())


class _Duplicate(dict):
    """A JSON object that had a key twice (TGS-004)."""


def _pairs(pairs: list[tuple[str, object]]) -> dict:
    keys = [k for k, _ in pairs]
    return _Duplicate(pairs) if len(keys) != len(set(keys)) else dict(pairs)


class Store:
    """The tag folder of one cache folder (TGS-001): tags in `tags/tfp1/` (TGS-002)."""

    def __init__(self, cache: Path) -> None:
        self.folder = Path(cache) / "tags" / "tfp1"

    def _file(self, identity: str) -> Path:
        return self.folder / f"{identity[5:]}.json"

    def _read(self, path: Path, hex_: str) -> tuple[str, object, dict]:
        """TGS-004: ("missing" | "good" | "other" | "bad", owners or why, the whole file)."""
        try:
            if path.stat().st_size > MOST_FILE:
                return "bad", "it is over 1 MiB", {}
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return "missing", {}, {}
        except (OSError, UnicodeDecodeError) as e:
            return "bad", str(e), {}
        try:
            whole = json.loads(text, object_pairs_hook=_pairs)
        except ValueError as e:
            return "bad", str(e), {}
        if not isinstance(whole, dict):
            return "bad", "it is not a JSON object", {}
        fmt = whole.get("format")
        if fmt == FORMAT_1:
            return "missing", {}, {}
        if isinstance(fmt, str) and fmt != FORMAT:
            return "other", fmt, whole
        if fmt != FORMAT or whole.get("identity") != f"tfp1:{hex_}":
            return "bad", "its identity is not its name", whole
        owners_obj = whole.get("tags")
        if not isinstance(owners_obj, dict) or isinstance(owners_obj, _Duplicate):
            return "bad", "its tags are not an object of owners, each once", whole
        owners: dict[str, OwnerTags] = {}
        for owner, group in owners_obj.items():
            if not is_owner(owner):
                return "bad", f"{owner!r} is not an owner name", whole
            if not isinstance(group, dict):
                return "bad", f"{owner}: not an object", whole
            version, tags = group.get("version"), group.get("tags")
            if isinstance(version, bool) or not isinstance(version, int) or not 0 <= version < 1 << 32:
                return "bad", f"{owner}: its version is not a whole number", whole
            if not isinstance(tags, dict) or isinstance(tags, _Duplicate):
                return "bad", f"{owner}: its tags are not an object, each key once", whole
            for key, value in tags.items():
                if value is not None and not isinstance(value, str):
                    return "bad", f"{owner}: {key!r}: a value is a string or null", whole
                why = _check_key(key) or (_check_value(value) if value is not None else None)
                if why:
                    return "bad", f"{owner}: {key!r}: {why}", whole
            owners[owner] = OwnerTags(version, tags)
        return "good", owners, whole

    def tags(self, identity: str) -> dict[str, OwnerTags]:
        """Every owner's tags of `identity`; none when it has no good file (with a warning for a bad one)."""
        path = self._file(identity)
        kind, found, _ = self._read(path, identity[5:])
        if kind == "good":
            return found  # type: ignore[return-value]
        if kind == "other":
            log.warning("%s: of format %s, which this version does not read", path, found)
        elif kind == "bad":
            log.warning("%s: not a tag file (%s); taken as no tags", path, found)
        return {}

    def all(self) -> list[tuple[str, dict[str, OwnerTags], int]]:
        """Every identity with tags, with every owner's tags and its size (`bytes`, 0 when the file gives none)."""
        out = []
        try:
            names = os.listdir(self.folder)
        except OSError:
            return []
        for name in names:
            hex_ = name.removesuffix(".json")
            if not name.endswith(".json") or not is_hex64(hex_):
                continue
            kind, owners, whole = self._read(self.folder / name, hex_)
            if kind == "good":
                size = whole.get("bytes")
                size = size if isinstance(size, int) and not isinstance(size, bool) and size >= 0 else 0
                out.append((f"tfp1:{hex_}", owners, size))
        return sorted(out, key=lambda t: t[0])

    def change(self, identity: str, owner: str, version: int, size: int, seen: str | None,
               sha256: tuple[str, str] | None, change: Callable[[OwnerTags], None]) -> None:
        """Changes `owner`'s tags of `identity` with `change`, written at `version`; records the model's size, the
        path it was seen at, and its SHA-256 when known.

        SPEC tenstag specs/tag-store.md TGS-005 (MUST): under the identity's lock; format 1 replaced; a format not known
        never changed; a bad file renamed aside; only this owner's object changed, from none when another version
        wrote it (tags.md TAG-010); an owner left with no tags removed, a file with no owners deleted; else written to
        a temporary file and renamed over it. Other keys and owners kept as they are (TGS-003).
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        target = self._file(identity)
        with locked(self.folder / f"{identity[5:]}.lock"):
            kind, found, whole = self._read(target, identity[5:])
            if kind == "other":
                raise TagError(f"{target}: of format {found}, written by a newer program; not changed")
            if kind == "bad":
                aside = target.with_name(f"{target.name}.corrupt-{os.getpid()}-{time.time_ns()}")
                log.warning("%s: not a tag file (%s); kept as %s", target, found, aside)
                os.replace(target, aside)
            if kind != "good":
                found, whole = {}, {}
            owners: dict[str, OwnerTags] = found  # type: ignore[assignment]
            current = owners.get(owner)
            mine = OwnerTags(version, current.items() if current and current.version == version else None)
            change(mine)
            whole = dict(whole)
            objects = dict(whole.pop("tags", {}) or {})
            if mine:
                objects[owner] = {"version": version, "tags": dict(mine.items())}
            else:
                objects.pop(owner, None)
            if not objects:
                try:
                    target.unlink()
                except FileNotFoundError:
                    pass
                return
            seen_list = [s for s in whole.get("seen", []) if isinstance(s, dict)] if isinstance(
                whole.get("seen"), list) else []
            if seen is not None:
                seen_list = [s for s in seen_list if s.get("path") != seen]
                seen_list.insert(0, {"path": seen, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                seen_list = seen_list[:MOST_SEEN]
            whole.update(format=FORMAT, identity=identity, tags=objects, bytes=size, seen=seen_list)
            if sha256 is not None:
                _set_sha256(whole, *sha256)
            write_replacing(target, to_json_bytes(whole))

    def record_sha256(self, identity: str, sha256: str, source: str) -> None:
        """TGS-008: records a full SHA-256 in `identity`'s tag file, when it has one."""
        target = self._file(identity)
        if not target.is_file():
            return
        with locked(self.folder / f"{identity[5:]}.lock"):
            kind, _, whole = self._read(target, identity[5:])
            if kind == "good":
                whole = dict(whole)
                _set_sha256(whole, sha256, source)
                write_replacing(target, to_json_bytes(whole))

    def clean(self) -> int:
        """TGS-006 (MAY): deletes temporary files left over an hour; returns how many."""
        deleted = 0
        try:
            names = os.listdir(self.folder)
        except OSError:
            return 0
        for name in names:
            hex_, sep, _ = name.partition(".json.tmp-")
            if not sep or not is_hex64(hex_):
                continue
            path = self.folder / name
            try:
                if time.time() - path.stat().st_mtime > 3600:
                    path.unlink()
                    deleted += 1
            except OSError:
                pass
        return deleted


def _set_sha256(whole: dict, sha256: str, source: str) -> None:
    """TGS-008: a `read` value is never replaced by a `store` one."""
    if source == "store" and whole.get("sha256_from") == "read":
        return
    whole["sha256"], whole["sha256_from"] = sha256, source


def apply(tags: OwnerTags, text: str) -> None:
    """Sets the tag `text`, replacing its key (TAG-004)."""
    key, value = parse_tag(text)
    tags._set(key, value)
