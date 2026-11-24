# Changes

The interface is USAGE.md. While the version is 0.x, a change that could break a program takes a new minor version;
an addition or a fix takes a new patch version.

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
