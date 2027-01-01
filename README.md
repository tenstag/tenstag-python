# tenstag for Python

tenstag is a small Python library for programs that run AI models. It finds the models already on your machine,
lets people refer to them by the names they already use, and gives your program somewhere to remember what it
worked out about each one.

I wrote it because every tool I used kept its models somewhere different, and every program that wanted to run one
had to go looking through all of those places itself, then read every file again at each start. tenstag does the
looking once, for any program that wants it. This is the Python version; there's a Rust one too ([tenstag](https://github.com/tenstag/tenstag)),
and the two follow the same specification, so they find the same models and share the same tags.

- **Lists every model** wherever it was downloaded: the Hugging Face cache, llama.cpp's cache, LM Studio, Ollama,
  GPT4All, ModelScope, Jan, Docker Model Runner, RamaLama, and folders of your own.
- **Understands the names people type:** a path, a Hugging Face repository with a quant and revision
  (`org/name:Q4_K_M@main`), a nickname from the config file, or just a few words (`qwen3 0.6 q8`). For a
  repository name it picks the same file llama.cpp would.
- **Remembers what your program worked out** as tags, like `arch=qwen3` or `mem-4k=5.1GiB`, so you read each model
  once. Other programs can read your tags too, in Python, Rust or anything else following the format.
- **Keeps tags with the model, not the path.** A model is recognised by a fingerprint of its contents (at most
  about 33 MiB is read, however big the file), so moving or renaming it doesn't lose its tags.
- **Plain Python, no dependencies:** just the standard library, Python 3.11 or newer. No network, and your models
  are never changed; the only thing it writes is its own cache folder (and the config file, if you ask it to).

For a longer example, [Build a model picker](https://github.com/tenstag/tenstag-python/blob/main/docs/model-picker.md) goes from listing your models to measuring and choosing one.

If you're new to it, the [introduction](https://github.com/tenstag/tenstag-spec/blob/main/INTRODUCTION.md) in the specification
repository walks through a couple of example programs and how one config file can serve all of them.

It's a spare-time project and still 0.x, so expect the odd rough edge and the occasional breaking change (always
listed in [CHANGELOG.md](CHANGELOG.md)).

## Adding it

```sh
pip install tenstag
```

## Opening a model by name

```python
import tenstag

library = tenstag.Library.open()
entry = library.resolve("Qwen/Qwen3-0.6B-GGUF:Q8_0")   # a path, a nickname, an id, a repository, a search
print(entry.path)                                       # a GGUF file, or a model folder
```

A repository name finds whatever the Hugging Face cache holds for it. If the model isn't on the machine you get
`tenstag.NotFound`; downloading it is up to your program (`huggingface_hub` writes to the same cache). If a name
could mean more than one model you get `tenstag.Ambiguous`, and its `candidates` are there for you to show.

## Tagging models

Your program opens the library as the *owner* of its tags, with a version number. It can only write its own tags,
but it can read everyone's. The usual pattern is: look for a tag, and if it's missing, work it out from the model
and tag it:

```python
import tenstag

library = tenstag.Library.open(owner="com.example.myapp", version=1)
library.only(lambda e: e.format is tenstag.Format.GGUF)
for entry in library.entries():
    if not library.tags(entry).has("arch"):
        arch = read_architecture(entry.path)            # your code: the slow part, once per model
        library.tag(entry, f"arch={arch}")
        library.tag(entry, "needs=t5xxl,clip-l")        # a value may hold several items

qwen3 = library.tagged("arch=qwen3")                    # exactly that value; "arch" for any value
t5 = library.tagged_with("needs", "t5xxl")              # "t5xxl" is one of the value's items
tags = library.tags(qwen3[0])
tags.of("com.example.imagenode").value("encoder")       # another program's tags, read-only
loras = library.tagged_by("com.example.imagenode", "role=lora")
```

Each key has one value, so setting `arch=llama` replaces `arch=qwen3`. `tags.value(key)` gives you your value
exactly as you wrote it, and `tags.value_set(key)` splits it on commas. If you change how you work something out,
bump the version: your older tags then count as missing, and each model gets worked out again once.
`library.untag_all(entry)` removes all of your tags from a model, and never touches anyone else's.

**Tags are a cache.** They live in the cache folder, and people can delete that whenever they like; your program
just works its tags out again. So only put things in tags that you can work out again from the model itself.
Something only a person can tell you (a favourite, a rating) belongs in your own settings.

Pick an owner name nobody else will pick: a **reverse domain name** you control plus the program
(`com.example.myapp`), or your program's **GitHub repository** in lower case (`example/myapp`). Owners are a
convention, not a lock: nothing checks the name, and the tag files are plain files any program can change, so treat
other programs' tags as untrusted input and work out again anything that looks wrong.

## Listing and searching

```python
for entry in library.entries():
    print(f"{entry.id:<50} {entry.bytes:>14}  {entry.location}")
for entry in library.search("qwen3 q8"):               # every word in the id, the file name or the tags
    print(entry.path)
```

Each `Entry` has an `id`, the `path` to open, its `format` (`tenstag.Format.GGUF`, `HF_DIRECTORY`, `SAFETENSORS`,
`CHECKPOINT`, `DIFFUSERS`, `ADAPTER`, `OTHER`), its `quant`, its size in `bytes`, the `location` it came from, and,
for the Hugging Face cache, its `hub` origin. `entry.files()` lists every file that belongs to it.
A projector (the vision part a model that takes pictures needs) is listed like any other file; `entry.role` says what
the store's records say a file is for, and `entry.stored_with` what's kept with it (USAGE.md).

tenstag doesn't decide what a model is *for*: a GGUF file could be a chat model or an image tool's text encoder.
`library.only(rule)` keeps just the models your program works with, by whatever rule you like.

## Your program's own folders

```python
locations = tenstag.Locations.bare()                   # or tenstag.Locations.load() to keep the person's places
locations.add(tenstag.Location.folder("/srv/myapp/models", depth=3))
library = tenstag.Library(locations, owner="com.example.myapp", version=1)
```

`Locations.bare()` ignores the config file and the usual places, so nothing in someone's setup can change what your
program sees in its own folder. The tags still go in the shared cache folder (`locations.cache`).

## Configuration

You don't need one, but if you want it, it's `~/.config/tenstag/config.toml` (or wherever `$TENSTAG_CONFIG`
points), and every program using tenstag reads the same file, whatever language it's in:

```toml
defaults = true                    # false: look only in the locations listed here

[[location]]
path = "/mnt/nas/models"           # a folder of your own models
depth = 10                         # how deep to look (6 by default)
[[location]]
path = "/srv/ollama/models"
kind = "ollama"                    # or lmstudio, gpt4all, modelscope, jan, docker, ramalama

[names]
small = "Qwen/Qwen3-0.6B-GGUF:Q8_0"   # a nickname, resolved like any name
```

`TENSTAG_PATH` adds folders, and `TENSTAG_CACHE_DIR` moves the cache folder (`~/.cache/tenstag` by default).

Your program can also change the file for the person. Their comments and ordering are left alone:

```python
locations = tenstag.Locations.load()
added, location = locations.add_to_config(tenstag.Location.folder("/data/models"), added_by="com.example.myapp")
removed = locations.remove_from_config("/data/models")   # removed.added_by says which program added it
locations.set_defaults(False)                            # only the listed locations from now on
```

## More

- [USAGE.md](USAGE.md): every call and what it promises.
- [CHANGELOG.md](CHANGELOG.md): what changed in each version.
- The [specification](https://github.com/tenstag/tenstag-spec) says exactly what this package does (the same as tenstag-rust does).
  `make check` runs its test vectors.

## Licence

Copyright 2026 Nick Reynolds (goldnode).

tenstag is licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)), or
- the MIT licence ([LICENSE-MIT](LICENSE-MIT)),

at your option.

Unless you say otherwise, any contribution you submit for inclusion in tenstag is dual-licensed as above, with no
extra terms or conditions.
