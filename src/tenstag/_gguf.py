"""GGUF file names: which files are models, how split files are named, which file a quant tag picks.

A Hugging Face repository of GGUF files usually holds one model in several quantisations (`Qwen3-0.6B-Q4_K_M.gguf`,
`Qwen3-0.6B-Q8_0.gguf`), sometimes split into parts (`...-00001-of-00003.gguf`), with side files that are not models
(a vision projector `mmproj-...`, an importance matrix). A *quant tag* such as `Q4_K_M` names one quantisation:
llama.cpp's `-hf <org>/<repo>:<tag>` picks a file by it, and so does tenstag, so that both pick the same file.

Spec: tenstag specs/listing.md LST-006 and names.md NAM-004, which follow tenstag specs/stores/hf-hub-cache.md
HFC-010 (llama.cpp's rules).

Only names are looked at; no file is read.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

#: LST-006: words that mark a GGUF file as a side file of a model rather than a model.
SIDECAR_WORDS = ("mmproj", "mtp-", "dflash-", "eagle3-", "dspark-")

#: NAM-004: the quant tags tried, in order, when a name gives none.
DEFAULT_TAGS = ("Q4_K_M", "Q8_0")


def is_gguf_model(path: str) -> bool:
    """Whether `path` (a file name, or a path in a repository) names a GGUF model: it ends in `.gguf`, and its file
    name holds neither `imatrix` nor a side file's word (LST-006)."""
    if not path.endswith(".gguf"):
        return False
    name = path.rsplit("/", 1)[-1]
    return "imatrix" not in name and not any(word in name for word in SIDECAR_WORDS)


def _five_digits(text: str) -> bool:
    return len(text) == 5 and text.isascii() and text.isdigit()


@dataclass(frozen=True)
class GgufName:
    """What a GGUF file's name says (LST-006)."""

    #: The path without `.gguf` and without a split suffix: the same for every part of a split model.
    prefix: str
    #: The quant tag, upper case (`Q4_K_M`), or empty.
    tag: str
    #: This part's number, from 1; 1 for a file that is not split.
    index: int
    #: How many parts the model has; 1 for a file that is not split.
    count: int

    @classmethod
    def parse(cls, path: str) -> GgufName | None:
        """A GGUF path's name, or None when it does not end in `.gguf`.

        SPEC tenstag specs/listing.md LST-006 (MUST): the split suffix `-NNNNN-of-MMMMM` (five digits each, `of` in any
        case); the quant tag is the last run of ASCII letters, digits and `_` after a `-` or `.`, in upper case.
        """
        if not path.endswith(".gguf"):
            return None
        prefix = path[: -len(".gguf")]
        index = count = 1
        parts = prefix.rsplit("-", 3)
        if len(parts) == 4:
            rest, i, of, n = parts
            if rest and of.lower() == "of" and _five_digits(i) and _five_digits(n):
                prefix, index, count = rest, int(i), int(n)
        end = len(prefix)
        while end > 0 and (prefix[end - 1].isascii() and (prefix[end - 1].isalnum() or prefix[end - 1] == "_")):
            end -= 1
        tag = prefix[end:].upper() if end < len(prefix) and end > 0 and prefix[end - 1] in "-." else ""
        return cls(prefix, tag, index, count)

    def part(self, index: int) -> str:
        """The path of part `index` (from 1); the file itself when it is not split."""
        if self.count == 1:
            return f"{self.prefix}.gguf"
        return f"{self.prefix}-{index:05d}-of-{self.count:05d}.gguf"


def has_tag(path: str, tag: str) -> bool:
    """Whether `path` carries `tag` as a whole token, ignoring case: `(^|[-./])<tag>[.-]` (NAM-004, HFC-010). So `F16`
    does not match a `BF16` file."""
    if not tag:
        return False
    path, tag = path.lower(), tag.lower()
    start = path.find(tag)
    while start >= 0:
        before = path[start - 1] if start > 0 else None
        after = path[start + len(tag)] if start + len(tag) < len(path) else None
        if before in (None, "-", ".", "/") and after in (".", "-"):
            return True
        start = path.find(tag, start + 1)
    return False


def best_model(paths: Iterable[str], tag: str | None) -> str | None:
    """The model file `tag` picks among `paths`, in their order, as llama.cpp's `-hf` picks it (NAM-004): the first
    GGUF model file that is its model's first part and carries the tag; with no tag, `Q4_K_M`, then `Q8_0`, then the
    first such file."""
    paths = list(paths)

    def first_part(path: str) -> bool:
        name = GgufName.parse(path)
        return is_gguf_model(path) and name is not None and name.index == 1

    for wanted in [tag] if tag is not None else list(DEFAULT_TAGS):
        for path in paths:
            if first_part(path) and has_tag(path, wanted):
                return path
    if tag is None:
        return next((p for p in paths if first_part(p)), None)
    return None
