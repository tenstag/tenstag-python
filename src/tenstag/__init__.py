"""tenstag: finding models on disk, and a cache of what programs worked out about them.

Models live in many places: the Hugging Face cache, llama.cpp's cache, LM Studio's folder, Ollama's store, a
program's own folders. tenstag looks in all of them, gives every model a name, and turns a short or partial name into
the model it means. Programs tag models with what they worked out from them (`arch=qwen3`, `context=32768`), so that
they read each model once: tags are kept by the model's contents, not its path, so they follow a model that is moved,
renamed or copied. Each program owns its tags, under its own name and version.

    import tenstag

    library = tenstag.Library.open(owner="com.example.myapp", version=1)
    for entry in library.entries():
        if not library.tags(entry).has("arch"):
            library.tag(entry, f"arch={read_architecture(entry.path)}")   # your code, once per model
    qwen3 = library.tagged("arch=qwen3")

Tags are a cache (tenstag specs/tags.md TAG-008): a person may delete them at any time, and a program works out again
what it finds missing. Owners are a courtesy between programs, not a protection (TAG-012). Nothing is downloaded and
no model is changed; one folder is written, the cache folder.

This package follows the tenstag specification (tenstag/tenstag-spec) in the release `spec-pin.toml` names, as tenstag-rust
does, so the two read and write the same files.
"""

from ._env import Environment
from ._errors import Ambiguous, ConfigError, NotFound, TagError, TenstagError
from ._fingerprint import fingerprint_file
from ._library import HubRef, Library
from ._locations import DEFAULT_DEPTH, DEFAULT_MIN_SIZE, Kind, Location, Locations, Source
from ._scan import Entry, Format, HubOrigin, Role
from ._tags import OwnerTags, Tags, is_owner, parse_tag, value_set

__version__ = "0.4.1"

__all__ = [
    "Ambiguous", "ConfigError", "DEFAULT_DEPTH", "DEFAULT_MIN_SIZE", "Entry", "Environment", "Format", "HubOrigin",
    "HubRef", "Kind", "Library", "Location", "Locations", "NotFound", "OwnerTags", "Role", "Source", "TagError", "Tags",
    "TenstagError", "fingerprint_file", "is_owner", "parse_tag", "value_set",
]
