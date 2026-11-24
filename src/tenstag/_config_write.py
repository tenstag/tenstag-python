"""Changing the configuration file for the person: adding a location, removing one, turning the defaults on or off.

The file is the person's, shared by every program using tenstag, and may hold their comments and their own order. So
a change touches only the lines it must, keeps every other line exactly as written, and is checked before it is
written: the new text, read as TOML, must say exactly what the old one said with the one change made. A file that
cannot be read, or says something in a form these line rules do not follow, is refused, never rewritten.

Spec: tenstag specs/configuration.md CFG-010 (MUST: the file, the lock, the check, the atomic write), CFG-011 (MUST:
adding), CFG-012 (MUST: removing), CFG-013 (MUST: defaults).
"""

from __future__ import annotations

import datetime
import os
import re
import tomllib
from collections.abc import Callable
from pathlib import Path

from ._env import Environment
from ._errors import ConfigError
from ._fingerprint import write_replacing
from ._locations import DEFAULT_MIN_SIZE, Kind, Location, _config_path, _read_config
from ._locking import locked

#: CFG-013: the `defaults` line, and its value.
_DEFAULTS_LINE = re.compile(r"^([ \t]*defaults[ \t]*=[ \t]*)(true|false)(.*)$")


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _basic_string(text: str) -> str:
    """CFG-011: a TOML basic string: `\\` and `"` escaped, U+0000 to U+001F and U+007F as `\\uXXXX`."""
    out = []
    for ch in text:
        if ch in ('\\', '"'):
            out.append("\\" + ch)
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04X}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _key(env: Environment, path: str | os.PathLike[str]) -> str:
    """CFG-011: a folder compared as CFG-006 compares, after CFG-008's `~`."""
    return os.path.realpath(env.expand(os.fspath(path)))


def _is_empty(line: str) -> bool:
    return line.strip(" \t") == ""


def _is_comment(line: str) -> bool:
    return line.lstrip(" \t").startswith("#")


def _is_table(line: str) -> bool:
    return line.lstrip(" \t").startswith("[")


def _is_location(line: str) -> bool:
    return line.lstrip(" \t").startswith("[[location]]")


def _change(env: Environment, edit: Callable[[str, dict, list[Location]], tuple[str | None, object]]):
    """CFG-010: runs `edit(old text, old TOML, old locations) -> (new text or None for no change, result)` on the
    configuration file under its lock, checks nothing else changed (the edit raises), and writes the new text."""
    path = _config_path(env)
    if env.path("TENSTAG_CONFIG") is not None and not path.is_file():
        raise ConfigError(str(path), "TENSTAG_CONFIG names it, and it is not there")
    if not path.parent.is_dir():
        # Nothing exists yet: create the folders only when there is something to write.
        new, result = edit("", {}, [])
        if new is None:
            return result
        path.parent.mkdir(parents=True, exist_ok=True)
    with locked(path.with_name(path.name + ".lock")):
        try:
            text = path.read_bytes().decode("utf-8") if path.exists() else ""
        except UnicodeDecodeError:
            raise ConfigError(str(path), "not UTF-8: it is not changed") from None
        # Step 3: a file that breaks CFG-002 to CFG-004 or CFG-009 is an error, and is never changed.
        locations = _read_config(path, env, text).locations
        new, result = edit(text, tomllib.loads(text), locations)
        if new is not None:
            write_replacing(path, new.encode("utf-8"))
    return result


def _check(path: Path, new: str, expected: dict) -> None:
    """CFG-010 step 5: the new text, as TOML, is exactly `expected`."""
    try:
        got = tomllib.loads(new)
    except tomllib.TOMLDecodeError:
        got = None
    if got != expected:
        raise ConfigError(str(path), "it says this in a form tenstag cannot change without rewriting it; change it by "
                                     "hand, with one `[[location]]` table for each location")


def _count_check(path: Path, lines: list[str], table: dict) -> None:
    """Every location is a `[[location]]` header line, so that the n-th header is the n-th location."""
    if sum(map(_is_location, lines)) != len(table.get("location", [])):
        _check(path, "", {"?": True})  # raises


def _join(lines: list[str], newline_at_end: bool) -> str:
    return "\n".join(lines) + ("\n" if lines and newline_at_end else "")


def add(env: Environment, location: Location, added_by: str | None, *, now: str | None = None) -> tuple[bool, Location]:
    """CFG-011: `location` added at the end of the file, unless the file lists its folder already."""
    path = _config_path(env)
    given = os.fspath(location.path)
    if not (Path(given).is_absolute() or given == "~" or given.startswith("~/")):
        raise ConfigError(str(path), f"{given}: a location added to the configuration has an absolute path, or one "
                                     "starting with ~/ (a relative one would mean a different folder to each program)")
    if added_by is not None:
        from ._tags import is_owner
        if not is_owner(added_by):
            raise ConfigError(str(path), f"added_by {added_by!r} is not an owner name (tags.md TAG-009)")
    kind = Kind(location.kind)
    lines = ["[[location]]", f"path = {_basic_string(given)}"]
    if kind is not Kind.DIRECTORY:
        lines.append(f"kind = {_basic_string(kind.value)}")
    if kind.walked and location.depth is not None and location.depth != kind.default_depth:
        lines.append(f"depth = {location.depth}")
    if kind is Kind.DIRECTORY and location.min_size != DEFAULT_MIN_SIZE:
        lines.append(f"min_size = {location.min_size}")
    if added_by is not None:
        lines.append(f"added_by = {_basic_string(added_by)}")
    lines.append(f"added = {now or _now()}")
    block = "\n".join(lines) + "\n"

    def edit(text: str, table: dict, read: list[Location]):
        key = _key(env, given)
        for existing in read:
            if _key(env, existing.path) == key:
                return None, (False, existing)
        new = text
        if new:
            new += ("" if new.endswith("\n") else "\n") + "\n"
        new += block
        expected = dict(table)
        expected["location"] = list(table.get("location", [])) + tomllib.loads(block)["location"]
        _count_check(path, text.split("\n"), table)
        _check(path, new, expected)
        return new, (True, _read_config(path, env, block).locations[0])

    return _change(env, edit)


def remove(env: Environment, folder: str | os.PathLike[str]) -> Location | None:
    """CFG-012: every `[[location]]` of `folder` removed, with the comments directly above it."""
    path = _config_path(env)
    key = _key(env, folder)

    def edit(text: str, table: dict, read: list[Location]):
        gone = [i for i, location in enumerate(read) if _key(env, location.path) == key]
        if not gone:
            return None, None
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        _count_check(path, lines, table)
        headers = [i for i, line in enumerate(lines) if _is_location(line)]
        for index in reversed(gone):
            header = headers[index]
            start = header
            while start > 0 and _is_comment(lines[start - 1]):
                start -= 1
            end = header + 1
            while end < len(lines) and not _is_table(lines[end]):
                end += 1
            while end > header + 1 and (_is_empty(lines[end - 1]) or _is_comment(lines[end - 1])):
                end -= 1
            del lines[start:end]
            if 0 < start < len(lines) and _is_empty(lines[start - 1]) and _is_empty(lines[start]):
                del lines[start]
        while lines and _is_empty(lines[-1]):
            lines.pop()
        new = _join(lines, True)
        expected = dict(table)
        kept = [item for i, item in enumerate(table.get("location", [])) if i not in gone]
        if kept:
            expected["location"] = kept
        else:
            expected.pop("location", None)
        _check(path, new, expected)
        return new, read[gone[0]]

    return _change(env, edit)


def set_defaults(env: Environment, on: bool) -> bool:
    """CFG-013: the `defaults` line's value replaced, or `defaults = false` put first."""
    path = _config_path(env)
    value = "true" if on else "false"

    def edit(text: str, table: dict, read: list[Location]):
        lines = text.split("\n")
        match = None
        for i, line in enumerate(lines):
            if _is_table(line):
                break
            match = _DEFAULTS_LINE.match(line)
            if match:
                if match.group(2) == value:
                    return None, False
                lines[i] = match.group(1) + value + match.group(3)
                new = "\n".join(lines)
                break
        if match is None:
            if on:
                return None, False
            new = "defaults = false\n" + text
        _check(path, new, {**table, "defaults": on})
        return new, True

    return _change(env, edit)
