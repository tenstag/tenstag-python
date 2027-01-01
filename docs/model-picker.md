# Build a model picker

People who run models end up with a lot of them, scattered between the folders of several programs. This page builds something to make sense of that: it lists
every model on your computer, works out what each one is, measures how fast it runs, remembers it all, and lets you pick one and chat.

tenstag does the finding and the remembering. It doesn't read or run models itself, so two other packages do that part.

**You'll need** `pip install tenstag tensformats tensrun`, and at least one model. If you have none, this downloads a small one (0.5 GB):

```bash
python -c "import tensrun; tensrun.pull('goldnode/Qwen3.5-0.8B-LowBit-GGUF:IQ4_XS')"
```

## 1. What's here?

```python
import tenstag

library = tenstag.Library.open()
for entry in library.entries():
    print(f"{entry.bytes / 1e9:6.1f} GB  {entry.format.value:<14} {entry.id}")
```

That looks in the places LM Studio, Ollama, Hugging Face, llama.cpp and others keep their models. Each `entry` has an `id`, which is its name, and a `path`,
which is where it is.

## 2. Keep the ones you can use

There may be image models and other things among them. `only` takes a rule, and everything after that leaves out what doesn't fit:

```python
def is_ours(entry):
    """GGUF files that a chat program could open, without projectors (the part that sees pictures, in a file of its own)."""
    return entry.format is tenstag.Format.GGUF and "mmproj" not in entry.path.name.lower()

library.only(is_ours)
print(len(library.entries()), "GGUF models")
```

## 3. Find one by name

`resolve` takes whatever a person might type: a path, a full name, or a few words. It never guesses. If the words fit more than one model, you get the list to
show them:

```python
def find(words):
    try:
        return library.resolve(words)
    except tenstag.Ambiguous as error:
        print(f"{words!r} could be:", *error.candidates, sep="\n   ")
    except tenstag.NotFound:
        print(f"There's no model called {words!r}")

find("gguf")
find("a model I made up")
```

## 4. Work something out, once

A file's name doesn't say much for certain. Its header does: what kind of model it is, and how long a text it can read. `tensformats` reads headers. But opening
every file each time your program starts is slow, so remember what you found, as tags:

```python
import tensformats

library = tenstag.Library.open(owner="com.example.picker", version=1)
library.only(is_ours)

def kind(header):
    """What a model is for: "chat", "search" (it makes embeddings, or reranks) or "other"."""
    if f"{header.get('general.architecture')}.pooling_type" in header:
        return "search"
    return "chat" if "tokenizer.chat_template" in header else "other"

def describe(entry):
    """Tags a model with what its header says, unless that's been done."""
    if library.tags(entry).has("arch"):
        return
    header = tensformats.open(entry.path).metadata
    arch = header.get("general.architecture", "none")      # some GGUF files aren't models, such as importance matrices
    library.tag(entry, f"arch={arch}")
    library.tag(entry, f"context={header.get(f'{arch}.context_length', 0)}")
    library.tag(entry, f"kind={kind(header)}")

for entry in library.entries():
    describe(entry)
    tags = library.tags(entry)
    print(f"{tags.value('arch'):<12} {tags.value('context'):>8} tokens  {tags.value('kind'):<7} {entry.id}")
```

The order in `kind` matters. Embedding models often have a chat template as well, left over from the model they were made from, and my first version offered one
of them for chatting. It answered with nonsense.

- **`owner`** says whose tags these are. Use a name that nobody else would, such as a web address of yours backwards. Other programs can read your tags, but not
  change them by accident.
- **`version`** is for when you change your mind. If you work something out in a new way, make it 2, and all your old tags count as missing.
- **Tags follow the model.** Move the file or rename it, and they're still there, because tenstag knows a model by what's in it.

Run that a second time and no file is opened.

## 5. Measure something worth keeping

How fast does each model run on this computer? That takes a few seconds to find out, which is exactly what tags are for:

```python
import tensrun

def measure(entry):
    """Tags a model with the speed it writes at, in tokens a second."""
    if library.tags(entry).has("speed"):
        return
    model = tensrun.load(entry.path)
    model.chat("Hello", max_tokens=8)      # the first one is slower, so it doesn't count
    reply = model.chat("Tell me about the sea.", max_tokens=64)
    library.tag(entry, f"speed={reply.timings['predicted_per_second']:.0f}")

for entry in library.entries():
    if library.tags(entry).value("kind") == "chat" and entry.bytes < 4e9:
        measure(entry)
        print(f"{library.tags(entry).value('speed'):>5} tokens a second  {entry.id}")
```

Only keep things in tags that you can work out again. They're a cache, and people are free to delete it. Something only a person can tell you, like which model
is their favourite, belongs in your program's own settings.

## 6. Ask questions of your tags

```python
print("All the Gemmas:", [entry.id for entry in library.tagged("arch=gemma4")])

measured = [entry for entry in library.tagged("speed")]
if measured:
    fastest = max(measured, key=lambda entry: float(library.tags(entry).value("speed")))
    print("The fastest:", fastest.id)
```

`library.tagged("speed")` finds the models that have the tag, whatever its value. For anything more involved, `library.tagged_where` takes a function.

## 7. Your own folder, and nobody else's

If your program keeps its models to itself, look there and nowhere else:

```python
from pathlib import Path

mine = Path("my-models")
mine.mkdir(exist_ok=True)

places = tenstag.Locations.bare()      # none of the usual places
places.add(tenstag.Location.folder(str(mine.resolve()), depth=3))
print(len(tenstag.Library(places).entries()), "models in", mine)
```

## The whole program

It measures each model the first time it sees it, so the first run takes a little while, and after that it's quick.

```python
import tensformats
import tensrun
import tenstag

LARGEST = 4e9      # bytes: leave larger models alone


def is_ours(entry):
    return entry.format is tenstag.Format.GGUF and "mmproj" not in entry.path.name.lower() and entry.bytes <= LARGEST


def is_for_chat(header):
    """Whether it's a chat model. Those that make embeddings or rerank pool what they read, and may have a chat template all the same."""
    return "tokenizer.chat_template" in header and f"{header['general.architecture']}.pooling_type" not in header


def learn(library, entry):
    """Works out what a model is and how fast it runs, and tags it, unless that's been done."""
    if library.tags(entry).has("speed"):
        return
    header = tensformats.open(entry.path).metadata
    speed = 0
    if is_for_chat(header):
        print("Measuring", entry.id)
        model = tensrun.load(entry.path)
        model.chat("Hello", max_tokens=8)
        speed = model.chat("Tell me about the sea.", max_tokens=64).timings["predicted_per_second"]
    library.tag(entry, f"arch={header['general.architecture']}")
    library.tag(entry, f"speed={speed:.0f}")      # last, so that a model is only finished when it has this


def main():
    library = tenstag.Library.open(owner="com.example.picker", version=2)
    library.only(is_ours)
    for entry in library.entries():
        try:
            learn(library, entry)
        except (tensrun.TenslibError, OSError, KeyError, ValueError) as error:
            print(f"Leaving out {entry.id}: {error}")

    models = [entry for entry in library.tagged("speed") if library.tags(entry).value("speed") != "0"]
    if not models:
        print("There are no chat models here yet.")
        return
    models.sort(key=lambda entry: -float(library.tags(entry).value("speed")))
    for number, entry in enumerate(models, 1):
        tags = library.tags(entry)
        print(f"{number:>3}. {entry.id}  ({entry.bytes / 1e9:.1f} GB, {tags.value('arch')}, {tags.value('speed')} tokens a second)")

    choice = models[int(input("Which one? ") or 1) - 1]
    chat = tensrun.chat(choice.path)
    while text := input("\nYou: ").strip():
        for piece in chat.say(text, stream=True):
            print(piece, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
```

An empty line ends the chat. For a proper one, see [Build a chat assistant](https://github.com/tenslib/tensrun-python/blob/main/docs/chat-assistant.md).

Everything else tenstag can do is in [USAGE.md](../USAGE.md).
