"""Locations: where models are looked for, and the cache folder tenstag writes.

A *location* is a folder that may hold models, with a *kind* saying how it is laid out. They come from, in order:

    the configuration file   ->  TENSTAG_PATH  ->  the built-in locations  ->  the program's own
    ($TENSTAG_CONFIG, else       (more folders)     (the Hugging Face cache,     (Locations.add)
     $XDG_CONFIG_HOME/tenstag/                       llama.cpp's, LM Studio's,
     config.toml, else                               Ollama's and the others')
     ~/.config/tenstag/config.toml)

Every location is only read. One folder is written: the cache folder (`Locations.cache`), which holds the fingerprints
and the tags; and the configuration file, only when a program asks to change it (`_config_write`).

Spec: tenstag specs/configuration.md CFG-001 to CFG-009 and CFG-014, specs/locations.md LOC-001 to LOC-005 (which cite
the store documents, specs/stores/, for each program's folder), specs/fingerprint-cache.md TFC-001 and tag-store.md
TGS-001.

This module says where to look; `_scan` says what is there.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import tomllib
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path

from ._env import LINUX, MACOS, WINDOWS, Environment
from ._errors import ConfigError

log = logging.getLogger("tenstag")

#: CFG-004: how deep a folder of your own is walked when the configuration does not say.
DEFAULT_DEPTH = 6
#: CFG-004: how deep an application's folder that the application searches to any depth is walked (GPT4All, Jan).
APP_DEPTH = 8
#: listing.md LST-004: the smallest loose file listed from a folder of your own, when the configuration does not say.
DEFAULT_MIN_SIZE = 1 << 20


class Kind(str, Enum):
    """How a location is laid out (CFG-003). More kinds may be added in a minor version."""

    DIRECTORY = "directory"
    LMSTUDIO = "lmstudio"
    OLLAMA = "ollama"
    GPT4ALL = "gpt4all"
    MODELSCOPE = "modelscope"
    JAN = "jan"
    DOCKER = "docker"
    RAMALAMA = "ramalama"

    @property
    def default_depth(self) -> int | None:
        """How deep a location of this kind is walked by default; None for a store read by its fixed layout."""
        if self is Kind.DIRECTORY:
            return DEFAULT_DEPTH
        if self in (Kind.GPT4ALL, Kind.JAN):
            return APP_DEPTH
        return None

    @property
    def walked(self) -> bool:
        """Whether a location of this kind is walked to a depth (CFG-004)."""
        return self.default_depth is not None


class Source(str, Enum):
    """Which layer gave a location."""

    DEFAULT = "default"
    CONFIG = "config"
    ENVIRONMENT = "environment"
    PROGRAM = "program"


@dataclass(frozen=True)
class Location:
    """A folder that may hold models."""

    path: Path
    kind: Kind = Kind.DIRECTORY
    source: Source = Source.PROGRAM
    #: What it is, in a few words, for a person ("the Hugging Face cache (HF_HOME)").
    what: str = ""
    #: How deep a walked location is read: a model's path below it has at most this many parts (CFG-004); None for a
    #: store read by its own layout.
    depth: int | None = None
    #: The smallest loose file listed from a folder of your own (LST-004).
    min_size: int = DEFAULT_MIN_SIZE
    #: For a location in the configuration file: the program that added it, an owner name (CFG-009); None when a
    #: person wrote it, or the program did not say.
    added_by: str | None = None
    #: For a location in the configuration file: when it was added, `YYYY-MM-DD` or `YYYY-MM-DDTHH:MM:SSZ` (CFG-009).
    added: str | None = None

    @classmethod
    def new(cls, path: str | os.PathLike[str], kind: Kind = Kind.DIRECTORY, *, depth: int | None = None,
            min_size: int | None = None, what: str | None = None) -> Location:
        """A location as a program gives it (CFG-007): walked to `depth` (a walked kind only; the kind's default
        otherwise), listing loose files from `min_size` bytes, described as `what`."""
        path = Path(path)
        kind = Kind(kind)
        return cls(
            path=path,
            kind=kind,
            source=Source.PROGRAM,
            what=what if what is not None else f"given by the program ({path})",
            depth=depth if depth is not None and kind.walked else kind.default_depth,
            min_size=min_size if min_size is not None else DEFAULT_MIN_SIZE,
        )

    @classmethod
    def folder(cls, path: str | os.PathLike[str], *, depth: int | None = None, min_size: int | None = None,
               what: str | None = None) -> Location:
        """A folder of the program's own (`Kind.DIRECTORY`)."""
        return cls.new(path, Kind.DIRECTORY, depth=depth, min_size=min_size, what=what)


def _at(what: str, path: Path, kind: Kind, source: Source) -> Location:
    return Location(path=path, kind=kind, source=source, what=what, depth=kind.default_depth)


@dataclass
class Locations:
    """Every location, the nicknames, and the cache folder, as the layers give them."""

    #: The locations read, in the order they are searched (CFG-006).
    read: list[Location] = field(default_factory=list)
    #: Nicknames: a short name for any name (names.md NAM-002).
    names: dict[str, str] = field(default_factory=dict)
    #: The configuration file read, if there was one.
    config_file: Path | None = None
    #: The cache folder: the fingerprints and, in `tags/`, the tags. A program may set its own (TFC-001, TGS-001). A
    #: person may delete it at any time: everything in it is worked out again.
    cache: Path = Path(".")
    env: Environment = field(default_factory=Environment.from_process)

    @classmethod
    def load(cls, env: Environment | None = None) -> Locations:
        """The locations for the environment (the process's by default) and the person's configuration file.

        Raises `ConfigError` when the configuration file exists but cannot be read or understood.
        """
        return cls._build(env or Environment.from_process(), use_config=True)

    @classmethod
    def bare(cls, env: Environment | None = None) -> Locations:
        """No locations, for a program that gives its own (`add`) and wants nothing from the person's configuration
        or the built-in locations (CFG-007): no configuration file is read, so a broken one is no error. The cache
        folder is still the environment's (TENSTAG_CACHE_DIR, else the usual one), so the tags are the ones other
        programs see."""
        return cls._build(env or Environment.from_process(), use_config=False)

    def add(self, location: Location) -> None:
        """Adds a location the program gives, read after every other one (CFG-006 step 4, CFG-007)."""
        self.read.append(location)

    def config_path(self) -> Path:
        """The configuration file a change is written to (CFG-010 step 1): the one read, else the one that would be
        read, `tenstag/config.toml` in `$XDG_CONFIG_HOME` or `~/.config`, whether or not it exists."""
        return _config_path(self.env)

    def add_to_config(self, location: Location, added_by: str | None = None) -> tuple[bool, Location]:
        """Adds `location` (its path, kind, depth and min_size) to the configuration file, with `added_by` (an owner
        name, as for tags) and the time now (CFG-011). Returns `(True, the location added)`, or `(False, the location
        already there)` when the file lists the folder already, and then writes nothing. The rest of the file stays
        as it was. This `Locations` is not changed: `Locations.load()` again reads the new file.

        Raises `ConfigError` for a path that is not absolute (or `~/...`), an `added_by` that is not an owner name,
        or a configuration file that cannot be read or changed safely; `OSError` when it cannot be written."""
        from ._config_write import add
        return add(self.env, location, added_by)

    def remove_from_config(self, path: str | os.PathLike[str]) -> Location | None:
        """Removes every `[[location]]` of the folder `path` from the configuration file (CFG-012), and returns the
        first as it was read, with its `added_by` and `added`; None when the file does not list it (a folder from
        TENSTAG_PATH or the defaults is not in the file: see each location's `source`). Raises as `add_to_config`."""
        from ._config_write import remove
        return remove(self.env, path)

    def set_defaults(self, on: bool) -> bool:
        """Sets `defaults` in the configuration file: whether the built-in locations are read (CFG-013). Returns
        whether the file changed. Raises as `add_to_config`."""
        from ._config_write import set_defaults
        return set_defaults(self.env, on)

    def default_locations(self) -> list[Location]:
        """The built-in locations (LOC-001), in order, whatever `defaults` says (CFG-014): what turning them on
        would add."""
        home = self.env.home() or Path(".")
        return _defaults(self.env, home, self.env.path("XDG_CACHE_HOME") or home / ".cache")

    def describe(self) -> list[str]:
        """One line per location, for a person: what it is, where, which layer gave it, and whether it exists
        (LOC-005)."""
        lines = [f"configuration: {self.config_file}" if self.config_file else
                 "configuration: none (TENSTAG_CONFIG, or ~/.config/tenstag/config.toml)"]
        lines.append(f"fingerprints and tags are cached in {self.cache}")
        for location in self.read:
            absent = "" if location.path.is_dir() else " (absent)"
            lines.append(f"reads {location.what} [{location.source.value}]: {location.path}{absent}")
        return lines

    @classmethod
    def _build(cls, env: Environment, use_config: bool) -> Locations:
        home = env.home() or Path(".")
        xdg_cache = env.path("XDG_CACHE_HOME") or home / ".cache"
        # CFG-001: TENSTAG_CONFIG, else tenstag/config.toml in XDG_CONFIG_HOME or ~/.config when it exists.
        config_file: Path | None = None
        if use_config:
            config_file = env.path("TENSTAG_CONFIG")
            if config_file is None:
                candidate = _config_path(env)
                config_file = candidate if candidate.is_file() else None
        config = _read_config(config_file, env) if config_file else _Config()

        read: list[Location] = list(config.locations)
        if use_config and (paths := env.var("TENSTAG_PATH")):
            # CFG-005: separated as PATH is; empty parts skipped.
            for part in paths.split(os.pathsep):
                if part:
                    read.append(_at("TENSTAG_PATH", Path(part), Kind.DIRECTORY, Source.ENVIRONMENT))
        if use_config and config.defaults:
            read.extend(_defaults(env, home, xdg_cache))
        # CFG-006: a folder given twice is read once, at its first place.
        seen: set[str] = set()
        unique = []
        for location in read:
            key = os.path.realpath(location.path)
            if key not in seen:
                seen.add(key)
                unique.append(location)
        return cls(read=unique, names=config.names, config_file=config_file, cache=_cache_folder(env, home), env=env)


def _config_path(env: Environment) -> Path:
    """CFG-001, CFG-010 step 1: TENSTAG_CONFIG, else tenstag/config.toml in XDG_CONFIG_HOME or ~/.config."""
    given = env.path("TENSTAG_CONFIG")
    if given is not None:
        return given
    home = env.home() or Path(".")
    return (env.path("XDG_CONFIG_HOME") or home / ".config") / "tenstag" / "config.toml"


@dataclass
class _Config:
    defaults: bool = True
    locations: list[Location] = field(default_factory=list)
    names: dict[str, str] = field(default_factory=dict)


def _read_config(path: Path, env: Environment, text: str | None = None) -> _Config:
    """The configuration file at `path`.

    SPEC tenstag specs/configuration.md CFG-002 (MUST): TOML; every key optional; a key it does not have, or a value
    of the wrong type, is an error naming the file and the key. CFG-003 (MUST): the kinds. CFG-004 (MUST): `depth` only
    for a walked kind. CFG-008 (MUST): `~` in a path is the home folder.
    """
    def error(message: str) -> ConfigError:
        return ConfigError(str(path), message)

    try:
        table = tomllib.loads(text if text is not None else path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as e:
        raise error(str(e)) from None
    except tomllib.TOMLDecodeError as e:
        raise error(f"not TOML: {e}") from None
    config = _Config()
    for key, value in table.items():
        if key == "defaults":
            if not isinstance(value, bool):
                raise error("`defaults` is true or false")
            config.defaults = value
        elif key == "names":
            if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
                raise error("`[names]` maps each nickname to a name, a string")
            config.names = dict(value)
        elif key == "location":
            if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
                raise error("`location` is a list of `[[location]]` tables")
            config.locations = [_config_location(item, env, error) for item in value]
        elif key in ("download", "offline"):
            raise error(f"`{key}` is not a key: tenstag downloads nothing (it was tensfiler's, until 0.5.0)")
        else:
            raise error(f"`{key}` is not a key of the configuration file")
    return config


def _config_location(item: dict, env: Environment, error) -> Location:
    def whole(key: str) -> int | None:
        value = item.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise error(f"a location's `{key}` is a whole number")
        return value

    for key in item:
        if key == "class":
            raise error(f"{item.get('path')}: `class` was removed in tenstag 0.7.0: what kind of model a file is, is "
                        "for the program using it to decide")
        if key not in ("path", "kind", "depth", "min_size", "added_by", "added"):
            raise error(f"`{key}` is not a key of a `[[location]]`")
    path = item.get("path")
    if not isinstance(path, str):
        raise error("a `[[location]]` needs a `path`, a string")
    kind_name = item.get("kind", "directory")
    try:
        kind = Kind(kind_name)
    except ValueError:
        kinds = ", ".join(f'"{k.value}"' for k in Kind)
        raise error(f"location kind {kind_name!r}: it is one of {kinds}") from None
    depth, min_size = whole("depth"), whole("min_size")
    if depth is not None and not kind.walked:
        raise error(f"{path}: `depth` is for a folder that is walked; this kind of store is read by its own layout")
    added_by = item.get("added_by")
    if added_by is not None:
        from ._tags import is_owner
        if not isinstance(added_by, str) or not is_owner(added_by):
            raise error(f"{path}: `added_by` is the owner name of the program that added it (tags.md TAG-009), "
                        f"not {added_by!r}")
    location = _at("configured", env.expand(path), kind, Source.CONFIG)
    location = replace(location, added_by=added_by, added=_added(item.get("added"), path, error))
    if depth is not None:
        location = replace(location, depth=depth)
    if min_size is not None:
        location = replace(location, min_size=min_size)
    return location


def _added(value, path: str, error) -> str | None:
    """CFG-009: a TOML local date as `YYYY-MM-DD`; an offset date-time in UTC, whole seconds, `YYYY-MM-DDTHH:MM:SSZ`;
    anything else is an error."""
    if value is None:
        return None
    if isinstance(value, datetime.datetime):
        if value.tzinfo is None:
            raise error(f"{path}: `added` is a date or a date-time with its offset (Z for UTC), not a local time")
        return value.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, datetime.date):
        return value.isoformat()
    raise error(f"{path}: `added` is a TOML date (2026-11-24) or date-time (2026-11-24T18:48:18Z), not quoted")


def _cache_folder(env: Environment, home: Path) -> Path:
    """SPEC tenstag specs/fingerprint-cache.md TFC-001 (MUST), tag-store.md TGS-001 (MUST): TENSTAG_CACHE_DIR when
    absolute; else %LOCALAPPDATA%\\tenstag on Windows, ~/Library/Caches/tenstag on macOS, and elsewhere
    $XDG_CACHE_HOME/tenstag when it is absolute, else ~/.cache/tenstag."""
    given = env.path("TENSTAG_CACHE_DIR")
    if given is not None and given.is_absolute():
        return given
    if WINDOWS:
        base = env.path("LOCALAPPDATA") or home / "AppData" / "Local"
    elif MACOS:
        base = home / "Library" / "Caches"
    else:
        xdg = env.path("XDG_CACHE_HOME")
        base = xdg if xdg is not None and xdg.is_absolute() else home / ".cache"
    return base / "tenstag"


def _defaults(env: Environment, home: Path, xdg_cache: Path) -> list[Location]:
    """SPEC tenstag specs/locations.md LOC-001 (MUST): the built-in locations, in order."""
    hub, hub_why = _hub_cache(env, xdg_cache)
    out = [_at(f"the Hugging Face cache ({hub_why})", hub, Kind.DIRECTORY, Source.DEFAULT)]
    llama, why = _llama_cpp_cache(env, home, xdg_cache)
    out.append(_at(f"llama.cpp's cache ({why})", llama, Kind.DIRECTORY, Source.DEFAULT))
    studio, why = _lm_studio_models(home)
    out.append(_at(f"LM Studio's models ({why})", studio, Kind.LMSTUDIO, Source.DEFAULT))
    gpt4all, why = _gpt4all_models(env, home)
    out.append(_at(f"GPT4All's models ({why})", gpt4all, Kind.GPT4ALL, Source.DEFAULT))
    modelscope, why = _modelscope_cache(env, home)
    out.append(_at(f"the ModelScope cache ({why})", modelscope, Kind.MODELSCOPE, Source.DEFAULT))
    jan, why = _jan_data(env, home)
    out.append(_at(f"Jan's models ({why})", jan, Kind.JAN, Source.DEFAULT))
    docker, why = _docker_models(env, home)
    out.append(_at(f"Docker Model Runner's store ({why})", docker, Kind.DOCKER, Source.DEFAULT))
    ramalama, why = _ramalama_store(env, home)
    out.append(_at(f"RamaLama's store ({why})", ramalama, Kind.RAMALAMA, Source.DEFAULT))
    # LOC-001 row 9, LOC-004: OLLAMA_MODELS, surrounding spaces and quotes removed; else the user's store, and on Linux
    # the system service's too.
    ollama = (env.var("OLLAMA_MODELS") or "").strip().strip("\"'")
    if ollama:
        out.append(_at("Ollama's models (OLLAMA_MODELS)", env.expand(ollama), Kind.OLLAMA, Source.DEFAULT))
    else:
        out.append(_at("Ollama's models", home / ".ollama" / "models", Kind.OLLAMA, Source.DEFAULT))
        if LINUX:
            service = Path("/usr/share/ollama/.ollama/models")
            out.append(_at("Ollama's models (the Linux service)", service, Kind.OLLAMA, Source.DEFAULT))
    return out


def hf_home(env: Environment) -> Path:
    """`$HF_HOME`, defaulting as huggingface_hub defaults it."""
    value = env.var("HF_HOME")
    if value is not None:
        return env.expand_all(value)
    home = env.home() or Path(".")
    return (env.path("XDG_CACHE_HOME") or home / ".cache") / "huggingface"


def _hub_cache(env: Environment, xdg_cache: Path) -> tuple[Path, str]:
    """SPEC tenstag specs/stores/hf-hub-cache.md HFC-001 (IMPL), as HFC-003 (SUG-037) suggests; tenstag LOC-001
    row 1."""
    if (value := env.var("HF_HUB_CACHE")) is not None:
        return env.expand_all(value), "HF_HUB_CACHE"
    if (value := env.var("HUGGINGFACE_HUB_CACHE")) is not None:
        return env.expand_all(value), "HUGGINGFACE_HUB_CACHE"
    if env.var("HF_HOME") is not None:
        return hf_home(env) / "hub", "HF_HOME"
    return xdg_cache / "huggingface" / "hub", "default"


def _llama_cpp_cache(env: Environment, home: Path, xdg_cache: Path) -> tuple[Path, str]:
    """SPEC tenstag specs/stores/llama-cpp-cache.md LCC-001 (IMPL); tenstag LOC-001 row 2."""
    if (path := env.path("LLAMA_CACHE")) is not None:
        return path, "LLAMA_CACHE"
    if WINDOWS:
        base = env.path("LOCALAPPDATA") or home / "AppData" / "Local"
    elif MACOS:
        base = home / "Library" / "Caches"
    else:
        base = xdg_cache
    return base / "llama.cpp", "default"


def _json_string(path: Path, key: str) -> str | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    found = value.get(key) if isinstance(value, dict) else None
    return found if isinstance(found, str) else None


def _lm_studio_models(home: Path) -> tuple[Path, str]:
    """SPEC tenstag specs/stores/lm-studio.md LMS-001, LMS-002 (IMPL); tenstag LOC-001 row 3."""
    real_home = Path(os.path.realpath(home))
    try:
        pointer = (real_home / ".lmstudio-home-pointer").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        pointer = ""
    if pointer:
        studio, why = Path(pointer), ".lmstudio-home-pointer"
    elif (home / ".cache" / "lm-studio").is_dir():
        studio, why = home / ".cache" / "lm-studio", "~/.cache/lm-studio"
    else:
        studio, why = home / ".lmstudio", "~/.lmstudio"
    moved = _json_string(studio / "settings.json", "downloadsFolder")
    if moved is not None:
        return Path(moved), "settings.json downloadsFolder"
    return studio / "models", why


def _ini_value(text: str, section: str, key: str) -> str | None:
    current = ""
    for line in (line.strip() for line in text.splitlines()):
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
        elif current == section and "=" in line:
            k, v = line.split("=", 1)
            if k.strip() == key:
                return v.strip()
    return None


def _gpt4all_models(env: Environment, home: Path) -> tuple[Path, str]:
    """SPEC tenstag specs/stores/gpt4all.md G4A-001, G4A-002 (IMPL); tenstag LOC-002."""
    if WINDOWS:
        config = env.path("APPDATA") or home / "AppData" / "Roaming"
    elif MACOS:
        config = home / ".config"
    else:
        config = env.path("XDG_CONFIG_HOME") or home / ".config"
    ini = config / "nomic.ai" / "GPT4All.ini"
    try:
        value = _ini_value(ini.read_text(encoding="utf-8"), "General", "modelPath")
    except (OSError, UnicodeDecodeError):
        value = None
    if value is not None:
        value = value.strip('"')
        if "\\" in value:
            log.warning("%s: modelPath %r is escaped; using GPT4All's default folder", ini, value)
        elif value:
            return Path(value), "GPT4All.ini modelPath"
    if WINDOWS:
        data = env.path("LOCALAPPDATA") or home / "AppData" / "Local"
    elif MACOS:
        data = home / "Library" / "Application Support"
    else:
        data = env.path("XDG_DATA_HOME") or home / ".local" / "share"
    return data / "nomic.ai" / "GPT4All", "default"


def _modelscope_cache(env: Environment, home: Path) -> tuple[Path, str]:
    """SPEC tenstag specs/stores/modelscope-cache.md MSC-001 (IMPL); tenstag LOC-001 row 5."""
    for name in ("MODELSCOPE_CACHE", "MS_CACHE_HOME"):
        if (value := env.var(name)) is not None:
            return env.expand(value), name
    return home / ".cache" / "modelscope", "default"


def _jan_data(env: Environment, home: Path) -> tuple[Path, str]:
    """SPEC tenstag specs/stores/jan.md JAN-001, JAN-002 (IMPL); tenstag LOC-001 row 6."""
    if (value := env.var("JAN_DATA_FOLDER")) is not None:
        return env.expand(value), "JAN_DATA_FOLDER"
    root = env.path("JAN_DATA_ROOT")
    if root is None or not root.is_absolute():
        if WINDOWS:
            root = env.path("APPDATA") or home / "AppData" / "Roaming"
        elif MACOS:
            root = home / "Library" / "Application Support"
        else:
            root = env.path("XDG_DATA_HOME") or home / ".local" / "share"
    moved = _json_string(root / "Jan" / "settings.json", "data_folder")
    if moved:
        return Path(moved), "settings.json data_folder"
    return root / "Jan" / "data", "default"


def _docker_models(env: Environment, home: Path) -> tuple[Path, str]:
    """SPEC tenstag specs/stores/docker-model-runner.md DMR-001 (IMPL); tenstag LOC-001 row 7."""
    if (value := env.var("MODELS_PATH")) is not None:
        return env.expand(value), "MODELS_PATH"
    return home / ".docker" / "models", "default"


def _ramalama_store(env: Environment, home: Path) -> tuple[Path, str]:
    """SPEC tenstag specs/stores/ramalama.md RML-001 (IMPL); tenstag LOC-003: RAMALAMA_STORE; else `store` in the
    `[ramalama]` table of the configuration files, a later one winning; else /var/lib/ramalama for root; else
    `ramalama` in $XDG_DATA_HOME or ~/.local/share."""
    if (value := env.var("RAMALAMA_STORE")) is not None:
        return env.expand(value), "RAMALAMA_STORE"
    data = env.path("XDG_DATA_HOME") or home / ".local" / "share"
    given = env.path("RAMALAMA_CONFIG")
    if given is not None and given.is_file():
        files = [given]
    else:
        if WINDOWS:
            folders = [env.path("LOCALAPPDATA") or home / "AppData" / "Local",
                       env.path("APPDATA") or home / "AppData" / "Roaming"]
        else:
            folders = [Path("/etc"), data, env.path("XDG_CONFIG_HOME") or home / ".config"]
        files = []
        for folder in (f / "ramalama" for f in folders):
            files.append(folder / "ramalama.conf")
            try:
                more = sorted(p for p in (folder / "ramalama.conf.d").iterdir() if p.suffix == ".conf")
            except OSError:
                more = []
            files.extend(more)
    store = None
    for file in files:
        try:
            table = tomllib.loads(file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            continue
        section = table.get("ramalama")
        if isinstance(section, dict) and isinstance(section.get("store"), str):
            store = env.expand(section["store"])
    if store is not None:
        return store, "ramalama.conf store"
    if env.var("USER") == "root":
        return Path("/var/lib/ramalama"), "root's default"
    return data / "ramalama", "default"
