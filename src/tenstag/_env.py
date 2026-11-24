"""The environment: variables and the home folder.

Everything tenstag reads from the environment goes through `Environment`, so that tests and programs can give their
own variables instead of the process's. An empty variable counts as not set (tenstag specs/configuration.md CFG-001).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

WINDOWS = sys.platform == "win32"
MACOS = sys.platform == "darwin"
LINUX = sys.platform.startswith("linux")


class Environment:
    """Environment variables: the process's, or a mapping given for tests and embedding."""

    def __init__(self, variables: Mapping[str, str] | None = None) -> None:
        self._vars = dict(variables) if variables is not None else None

    @classmethod
    def from_process(cls) -> Environment:
        """The process's environment, read when asked."""
        return cls(None)

    def var(self, name: str) -> str | None:
        """A variable's value, or None when it is unset or empty."""
        value = os.environ.get(name) if self._vars is None else self._vars.get(name)
        return value or None

    def path(self, name: str) -> Path | None:
        """A variable's value as a path."""
        value = self.var(name)
        return Path(value) if value is not None else None

    def home(self) -> Path | None:
        """The home folder: HOME, or USERPROFILE on Windows."""
        return self.path("USERPROFILE" if WINDOWS else "HOME")

    def expand(self, path: str) -> Path:
        """`~/...` and `~` with the home folder put in (configuration.md CFG-008); other paths as they are."""
        home = self.home()
        if home is not None and path.startswith("~/"):
            return home / path[2:]
        if path == "~" and home is not None:
            return home
        return Path(path)

    def expand_all(self, text: str) -> Path:
        """`$VAR` and `${VAR}` replaced, a variable that is not set left as written, then `~`: as Python's
        `os.path.expanduser(os.path.expandvars(...))` does, but over this environment (tenstag specs/locations.md
        LOC-001, for the Hugging Face cache's variables)."""
        out: list[str] = []
        rest = text
        while (at := rest.find("$")) >= 0:
            out.append(rest[:at])
            after = rest[at + 1:]
            if after.startswith("{"):
                end = after.find("}")
                name, used = (after[1:end], end + 1) if end >= 0 else ("", 0)
            else:
                end = 0
                while end < len(after) and (after[end].isascii() and (after[end].isalnum() or after[end] == "_")):
                    end += 1
                name, used = after[:end], end
            value = self.var(name) if name else None
            out.append(value if value is not None else rest[at:at + 1 + used])
            rest = rest[at + 1 + used:]
        out.append(rest)
        return self.expand("".join(out))
