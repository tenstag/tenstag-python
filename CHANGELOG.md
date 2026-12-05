# Changes

The interface is USAGE.md. While the version is 0.x, a change that could break a program takes a new minor version;
an addition or a fix takes a new patch version.

## 0.4.1 (2026-12-05)

The first version on PyPI: `pip install tenstag`. The code is 0.4.0's.

- It follows the specification's first numbered release, 0.1.0 (`spec-pin.toml` names a version now, not a commit):
  the same documents as before, with LST-024 worded more plainly. The specification's repository is now
  github.com/tenstag/tenstag-spec, and the Rust version's github.com/tenstag/tenstag.

## 0.4.0 (2026-11-26)

Projectors are entries, and 0.3.0's side files are gone, as in tenstag-rust 0.12.0 (tenstag specs/listing.md LST-024
to LST-026, which withdraw LST-020 to LST-023). tenstag no longer decides from a file's name what it is: that was a
naming convention, and what a file is, a program works out by reading it.

- **Breaking:** every GGUF file is listed, whatever its name: a projector (`mmproj-….gguf`), a draft model and an
  importance matrix are entries. A name like "gemma3" may now match a model and its projector; a program says which
  it works with in its `only` rule, from what it tagged or from `role`.
- **Breaking:** in the Hugging Face and ModelScope caches, only a file llama.cpp would choose by its quant is named
  `<repo>:<QUANT>`; others, a projector among them, are `<repo>/<file>`.
- `Entry.role`: `Role.PROJECTOR` or `Role.DRAFT` when the store's own records say so (Ollama, Docker Model Runner,
  RamaLama, Jan, llama.cpp's manifests); such an entry is `<model id>/projector`. None otherwise.
- `Entry.stored_with` and `Library.stored_with(entry)`: the entries its store keeps together with it.
- **Breaking:** removed `Entry.side_files`, `SideFile`, `SideKind`, `Library.side_files()` and the 0.3.0
  `Library.stored_with(side)`.

## 0.3.0 (2026-11-25)

A model's side files: its projector (`mmproj`) and draft models, as tenstag-rust 0.11.0 has them (tenstag
specs/listing.md LST-020 to LST-023). They are still never entries, so nothing a program lists, searches or names
changes.

- `Entry.side_files`: the side files the model's store keeps with it, each a `SideFile` with `path`, `kind`
  (`SideKind.MMPROJ`, `MTP`, `DFLASH`, `EAGLE3`, `DSPARK`) and `location`. Found from names and the stores' own
  records; nothing is read.
- `Library.side_files()`: every side file in every location, stored with a model or not;
  `Library.stored_with(side)`: the models it is stored with.
- `SideFile.entry()`: a side file as an entry of its own, so it has an identity and can be tagged.

## 0.2.1 (2026-11-24)

Nothing a program uses changes.

- Licensed under MIT OR Apache-2.0, at your option (it was MIT): LICENSE is now LICENSE-MIT, with LICENSE-APACHE
  beside it.
- The store layouts are now cited from the tenstag specification's own copy of them (specs/stores/), so
  `make spec` needs only a tenstag specification checkout.
- The examples from 0.2.0 are out of the package for now, while they get more work.
- The documentation is plainer, and points at the GitHub repositories (github.com/tenstag).

## 0.2.0 (2026-11-24)

A program can change the configuration file for the person: add a folder, remove one, turn the defaults off; and a
location records which program added it and when (tenstag specs/configuration.md CFG-009 to CFG-014), as in
tenstag-rust 0.10.0.

- `Locations.add_to_config(location, added_by=None)` -> `(added, location)`, `Locations.remove_from_config(path)`,
  `Locations.set_defaults(on)`, `Locations.config_path()`. Only the lines a change needs are touched; comments, order
  and `[names]` stay. Locked, checked by reading back, written by a rename; a file that cannot be changed safely is
  refused.
- `Locations.default_locations()`: the built-in locations even when `defaults = false`.
- `[[location]]` keys `added_by` (an owner name) and `added` (a TOML date or offset date-time), read as
  `Location.added_by` and `Location.added`. Version 0.1.0 rejects a configuration file with them.
- Two runnable examples: `examples/llama_runner.py` (GGUF metadata: `arch`, `ctx`, memory hints) and
  `examples/comfy_encoders.py` (safetensors headers: a text encoder's kind, dtype and the image model families it
  fits; diffusion models' `needs`). The tests run both.

## 0.1.0 (2026-11-23)

The first release: tenstag in pure Python (3.11 or newer, the standard library only), written from the tenstag
specification at the commit `spec-pin.toml` names, and passing all its test vectors. It reads and writes the same
configuration, fingerprint cache and tag files as tenstag-rust 0.9: finding and naming models in every location the
specification lists, the `tfp1` fingerprint, and tags with owners and versions.
