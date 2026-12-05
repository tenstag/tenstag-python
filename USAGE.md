# Using tenstag for Python

Every call tenstag offers and what it promises. README.md introduces it with examples; this is the reference. What it
does is the tenstag specification's (tenstag/tenstag-spec, in the release `spec-pin.toml` names), the same as tenstag-rust:
this file names the calls, and the specification's rule ids say exactly what each does. Anything described here
changes only with a note in CHANGELOG.md; while the version is 0.x, a change that could break a program takes a new
minor version.

## What it does and does not do

- It **finds** models in well-known places and folders you name (locations.md, listing.md), **names** them, and
  turns a name into a model (names.md).
- It keeps a **cache of what programs worked out** about models, as tags kept by the model's identity, a fingerprint
  of its contents (tags.md, tag-store.md, fingerprint.md, fingerprint-cache.md).
- It **does not interpret model data**: it reads a model's bytes only to fingerprint it (at most about 33 MiB of each
  file, once) or, when asked, to compute a full SHA-256; and the first four bytes of an Ollama blob.
- It **writes only** its cache folder, and the configuration file when a program asks it to add or remove a
  location or set `defaults`. No model is changed, and nothing is downloaded.
- It **does not say what kind of model** a file is (a language model, a text encoder, a model's projector), and never
  will: not from naming conventions, not by reading the file, not by guessing between two matches. It gives facts
  (format, path, id, location, the store's `role`, `stored_with`); the program decides and tags.

## The calls

```text
tenstag.Locations.load(env=None)        where to look: the configuration file, the environment, the defaults
tenstag.Locations.bare(env=None)        no locations: no configuration file, no defaults (CFG-007)
locations.add(location)                 a location the program gives, read after the others
locations.read / .names / .cache        the locations, the nicknames, the cache folder (a program may set it)
locations.describe()                    one line per location, for a person (LOC-005)
locations.default_locations()           the built-in locations, even when defaults = false (CFG-014)
locations.config_path()                 the configuration file a change is written to, whether or not it exists yet
locations.add_to_config(location, added_by=None)  -> (added: bool, Location)   a [[location]] added, with added_by
                                        (an owner name) and the time now; (False, the one there) when already listed
locations.remove_from_config(path)      -> Location | None   every [[location]] of that folder removed; the first given
locations.set_defaults(on)              -> bool              `defaults` set in the file; whether it changed
tenstag.Location.folder(path, depth=, min_size=, what=)      a folder of the program's own
tenstag.Location.new(path, kind, depth=, min_size=, what=)   a store of `kind` (tenstag.Kind)
tenstag.Environment(mapping)            variables for tests and embedding, in place of the process's

tenstag.Library.open(owner=None, version=0)      Locations.load() and a library over them
tenstag.Library(locations, owner=None, version=0)
library.set_owner(owner, version)       the tag owner from now on (com.example.myapp, or a GitHub user/repository)
library.owner                           (owner, version), or None
library.only(rule)                      list, search, tag-query and resolve among the models rule(entry) keeps;
                                        None for every model
library.entries()                       -> list[Entry]   every model found (scanned once; library.rescan() again)
library.resolve(name)                   -> Entry         (NAM-001); raises NotFound or Ambiguous
library.cached(HubRef)                  -> Entry | None  the Hugging Face cache's choice (NAM-004)
library.search(words)                   -> list[Entry]   every word in the id, file name or tags (NAM-005)
library.stored_with(entry)              -> list[Entry]   the entries its store keeps together with it (LST-026)

library.identity(entry)                 -> str           "tfp1:<64 hex>"
library.tags(entry)                     -> Tags          every owner's: .value(key) .has(key) .value_set(key) are
                                                         the program's own (.mine()); .of(owner) another's;
                                                         .owners(); OwnerTags: .version .words() .items()
library.tag(entry, "key=value")         sets the program's word or key's value, replacing the key's value
library.untag(entry, "key")             removes the program's key
library.untag_all(entry)                removes all the program's tags of the model, never another's
library.tagged("key" | "key=value")     -> list[Entry]   among the program's own tags (TAG-005)
library.tagged_with("key", "item")      -> list[Entry]   the item in the value's set (TAG-006)
library.tagged_by(owner, "key=value")   -> list[Entry]   another owner's
library.tagged_where(test)              -> list[Entry]   test(Tags) -> bool, across owners
library.previous(entry)                 -> (identity, Tags) | None   before the file last changed
library.verify(entry, progress=None)    -> str           a full SHA-256 of a model of one file, read now
library.sha256(entry)                   -> str | None    known without reading (TFC-006), or an earlier verify
library.clean_tags()                    -> int           leftover temporary files and stale cache rows

tenstag.HubRef.parse("org/name[:quant][@revision]")       (NAM-003)
tenstag.parse_tag("key=value")          -> (key, value | None), or TagError saying why
tenstag.value_set("en, fr")             -> {"en", "fr"}
tenstag.is_owner(name)                  -> bool
tenstag.fingerprint_file(path)          -> str           one file's identity, read now, without the cache
entry.files()                           every file of the model, from names and listings only (LST-017)
```

A `Location` has `path`, `kind`, `source` (`tenstag.Source`), `what`, `depth`, `min_size`, and for one in the
configuration file `added_by` and `added` (CFG-009).

An `Entry` has `id`, `path`, `format` (`tenstag.Format`), `quant`, `bytes`, `location`, `hub` (`HubOrigin`: `repo`,
`commit`, `refs`, `file`), `parts`, `note` (LST-001), `role` and `stored_with` (below).

### Projectors, draft models and what is stored together

tenstag doesn't decide what a file is from its name. A projector (`mmproj-….gguf`, the vision part a model that takes
pictures needs), a draft model for speculative decoding, and an importance matrix are GGUF files like any other, and
each is an entry (LST-024). Two fields say what tenstag knows without reading them:

- `role`: what the store's own records say the file is for, `tenstag.Role.PROJECTOR` or `Role.DRAFT`, and None when
  they say nothing (LST-025). Ollama, Docker Model Runner, RamaLama, Jan and llama.cpp's manifests name a model's
  projector; such an entry is named `<model id>/projector`. The Hugging Face cache, LM Studio and your own folders
  keep no such record, so there `role` is None, whatever the file is called.
- `stored_with`: the ids of the entries its store keeps together with it (LST-026): the GGUF files of one folder or
  snapshot, or a model and the projector its store names. `library.stored_with(entry)` gives the entries. It says
  where files are, not that they fit.

What a file really is, your program works out by reading it, keeps as a tag, and uses in its `only` rule, so that a
name like "gemma3" means the model and not its projector:

    for entry in library.entries():
        if not library.tags(entry).has("type"):
            library.tag(entry, f"type={read_general_type(entry.path)}")   # your code, once per file
    projectors = {e.id for e in library.tagged("type=mmproj")}
    library.only(lambda e: e.id not in projectors)
    model = library.resolve("gemma3")

A projector stored apart from its model, or in another store, is found the same way: among the entries, by what the
program tagged.

Errors: `tenstag.TenstagError` and its kinds `ConfigError` (the configuration file, CFG-002), `NotFound`, `Ambiguous`
(with `candidates`), `TagError` (a tag, key or owner name that is not one, a model that cannot be tagged, or a writing
call without an owner). Files that cannot be read or written raise `OSError`.

## Tags

Tags are a cache (TAG-008): a person may delete them at any time, so keep in them only what your program can work out
again, and work out again what is missing. Every tag has an owner (TAG-009) with a version (TAG-010): your own tags
written at another version count as missing, and your first write replaces them. Owner names should be unique
(TAG-011), and are not a protection (TAG-012): treat the tags you read as unchecked input.

A tag is a word or a key and a value split at the first `=`; a key has one value, kept exactly as written
(TAG-001 to TAG-004). Identity: fingerprint.md; a model's identity follows it through moves, renames and copies, and a
model whose bytes change is a new model with no tags.

## Configuration and environment

As configuration.md and locations.md say: `$TENSTAG_CONFIG`, else `tenstag/config.toml` in `$XDG_CONFIG_HOME` or
`~/.config`; the keys `defaults`, `[[location]]` (`path`, `kind`, `depth`, `min_size`, `added_by`, `added`) and `[names]`; the
variables TENSTAG_CONFIG, TENSTAG_PATH, TENSTAG_CACHE_DIR, and the stores' own.

`added_by` (an owner name) and `added` (a TOML date, or a date-time with its offset) say which program added a location
and when; `added` is given as `YYYY-MM-DD`, or `YYYY-MM-DDTHH:MM:SSZ` in UTC. Versions before 0.2.0 (and tenstag-rust
before 0.10.0) take them as unknown keys, an error: every program on the machine should be current.

**Changing the file** (CFG-010 to CFG-013). `add_to_config`, `remove_from_config` and `set_defaults` change only the
lines they must; the person's comments, order and `[names]` stay as written. A change is made under a lock
(`config.toml.lock` beside the file), checked by reading the new text back as TOML, and written by a rename. A file
that cannot be read, or that says something in a form these rules cannot change safely (an array of inline tables,
say), is refused with `ConfigError` and left alone. An added path must be absolute or start with `~/`. The file and
its folder are created when needed; `TENSTAG_CONFIG` naming a missing file is an error. Whether to ask the person
before removing a location another program added is your program's choice. A `Locations` is not changed by these
calls: `Locations.load()` again reads the new file.

## Known limits

- Tested on Linux. Windows and macOS follow the specification's folder rules, but have not been run there yet.
- On Windows a moved model is fingerprinted again (no file identity is read there).
- Python 3.11 or newer (for `tomllib`).

## Requests and problems

Open an issue on the tenstag-python repository, labelled `request` or `problem`, saying what you expected, what
happened, and how to see it.
