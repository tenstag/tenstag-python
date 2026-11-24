"""Errors.

One family of exceptions for the package, each message written for the person running the program: what went wrong
and, where there is one, what to do about it. Files that cannot be read or written raise the usual `OSError`.
"""

from __future__ import annotations


class TenstagError(Exception):
    """Something tenstag cannot do, for a reason it can explain."""


class ConfigError(TenstagError):
    """The configuration file could not be understood (tenstag specs/configuration.md CFG-002)."""

    def __init__(self, path: str, message: str) -> None:
        super().__init__(f"the configuration file {path}: {message}")
        self.path = path
        self.message = message


class NotFound(TenstagError):
    """No model has this name, in any location."""

    def __init__(self, name: str, hint: str = "") -> None:
        super().__init__(f"no model found for {name!r}{hint}")
        self.name = name
        self.hint = hint


class Ambiguous(TenstagError):
    """More than one model matches a partial name; `candidates` are their ids."""

    def __init__(self, name: str, candidates: list[str]) -> None:
        listed = "\n  ".join(candidates)
        super().__init__(f"{name!r} matches {len(candidates)} models; give more of the name:\n  {listed}")
        self.name = name
        self.candidates = candidates


class TagError(TenstagError):
    """A tag, key or owner name that is not one, a model that cannot be tagged, or a writing call without an owner
    (tenstag specs/tags.md)."""
