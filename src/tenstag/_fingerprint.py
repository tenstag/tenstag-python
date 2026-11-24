"""Fingerprints: a model's identity from its contents, and the cache of fingerprints already computed.

A model's identity is `tfp1:` and 64 hex digits, a fingerprint that reads at most about 33 MiB of a file: its size,
its first 16 MiB, its last 1 MiB, and one 4 KiB block from each of 4,096 even runs between them. A model of several
files is identified by its files' fingerprints together. Fingerprints are cached by path, size and modification time,
and on Unix by file identity too, so a file is read once, and a file moved on the same file system is not read again.

    Entry.files()  ->  members (TFP-007)  ->  each file: the cache (TFC-003), else read and hashed (TFP-003, TFP-004)
                                          ->  one identity: the member's, or the set's hash of them

Spec: tenstag specs/fingerprint.md TFP-001 to TFP-007 and specs/fingerprint-cache.md TFC-001 to TFC-006. The cache
file is shared with every other implementation of tenstag.

Files are read only to hash them; what a model is, is never looked at.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from ._env import WINDOWS
from ._locking import locked
from ._scan import Entry

log = logging.getLogger("tenstag")

# TFP-002: the constants.
HEAD = 16 << 20
TAIL = 1 << 20
BLOCK = 4096
SAMPLES = 4096
WHOLE = HEAD + TAIL + SAMPLES * BLOCK
_MASK = (1 << 64) - 1

#: TFC-002: the cache file's format.
CACHE_FORMAT = "tenstag-fingerprints/1"


def is_hex64(text: str) -> bool:
    return len(text) == 64 and all(c in "0123456789abcdef" for c in text)


def is_identity(text: str) -> bool:
    """TFP-001: whether `text` is an identity, `tfp1:` and 64 lowercase hex digits."""
    return isinstance(text, str) and text.startswith("tfp1:") and is_hex64(text[5:])


def _splitmix64(state: int):
    """TFP-005: SplitMix64, seeded with `state`."""
    while True:
        state = (state + 0x9E3779B97F4A7C15) & _MASK
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        yield z ^ (z >> 31)


def sample_offsets(size: int) -> list[int]:
    """TFP-004: the offsets of the blocks sampled from a file of `size` bytes (more than WHOLE), in file order."""
    m = (size - HEAD - TAIL) // BLOCK
    rng = _splitmix64(size)
    out = []
    for i in range(SAMPLES):
        lo, hi = i * m // SAMPLES, (i + 1) * m // SAMPLES
        out.append(HEAD + (lo + next(rng) % (hi - lo)) * BLOCK)
    return out


def _read_exactly(f, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise OSError(f"{f.name}: shorter than its size (it changed while it was read)")
    return data


def _digest_file(path: str) -> tuple[bytes, int]:
    """TFP-003, TFP-004, TFP-006: the digest of the file at `path` (links followed), and its size."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        h = hashlib.sha256(b"tfp1" + size.to_bytes(8, "little"))
        if size <= WHOLE:
            left = size
            while left:
                chunk = _read_exactly(f, min(left, 1 << 20))
                h.update(chunk)
                left -= len(chunk)
        else:
            left = HEAD
            while left:
                chunk = _read_exactly(f, min(left, 1 << 20))
                h.update(chunk)
                left -= len(chunk)
            for offset in sample_offsets(size):
                f.seek(offset)
                h.update(_read_exactly(f, BLOCK))
            f.seek(size - TAIL)
            h.update(_read_exactly(f, TAIL))
        if os.fstat(f.fileno()).st_size != size:
            raise OSError(f"{path}: the file changed while it was read")
    return h.digest(), size


def fingerprint_file(path: str | os.PathLike[str]) -> str:
    """The identity of the file at `path`, read now, without the cache (TFP-001)."""
    return "tfp1:" + _digest_file(os.fspath(path))[0].hex()


def is_member(name: str) -> bool:
    """TFP-007: whether a file with this name is one of the members a model of several files is identified by."""
    lower = name.lower()
    return not (lower.endswith(".md") or lower.startswith(("license", "licence")) or name.startswith("."))


def set_identity(members: list[str]) -> str | None:
    """TFP-007: the identity of a model whose members have the identities `members`."""
    if not members:
        return None
    if len(members) == 1:
        return members[0]
    digests = sorted(bytes.fromhex(m[5:]) for m in members)
    h = hashlib.sha256(b"tfp1-set" + len(digests).to_bytes(8, "little") + b"".join(digests))
    return "tfp1:" + h.hexdigest()


def members(entry: Entry) -> list[Path]:
    """TFP-007: the members of an entry's model."""
    return [p for p in entry.files() if is_member(p.name)]


def path_text(path: str) -> str:
    """A path as the cache and tag files write it: on Windows without a `\\\\?\\` prefix on a drive path."""
    if path.startswith("\\\\?\\") and len(path) > 5 and path[5] == ":":
        return path[4:]
    return path


@dataclass(frozen=True)
class _Stat:
    path: str
    bytes: int
    modified: str
    file_id: str | None

    @classmethod
    def of(cls, path: str | os.PathLike[str]) -> _Stat:
        """TFC-003: what the file system says of a file now, links resolved."""
        real = os.path.realpath(path)
        st = os.stat(real)
        # TFC-002: `<st_dev>:<st_ino>` on Unix. Windows: none here (Python gives st_ino there, but not the volume's
        # serial number in a form other implementations share), so a moved file is read again there.
        file_id = None if WINDOWS else f"{st.st_dev}:{st.st_ino}"
        return cls(path_text(real), st.st_size, str(st.st_mtime_ns), file_id)


@dataclass(frozen=True)
class _Row:
    stat: _Stat
    identity: str
    previous: str | None = None
    #: The file's SHA-256 and where it came from (`store` or `read`, TFC-002).
    sha256: tuple[str, str] | None = None
    other: dict = field(default_factory=dict)

    _KEYS = ("path", "bytes", "modified", "file_id", "identity", "previous", "sha256", "sha256_from")

    @classmethod
    def from_json(cls, value) -> _Row | None:
        if not isinstance(value, dict):
            return None
        path, size, modified = value.get("path"), value.get("bytes"), value.get("modified")
        identity = value.get("identity")
        if (not isinstance(path, str) or isinstance(size, bool) or not isinstance(size, int) or size < 0
                or not isinstance(modified, str) or not is_identity(identity)):
            return None
        file_id = value.get("file_id") if isinstance(value.get("file_id"), str) else None
        previous = value.get("previous") if is_identity(value.get("previous")) else None
        sha, sha_from = value.get("sha256"), value.get("sha256_from")
        sha256 = (sha, sha_from) if isinstance(sha, str) and is_hex64(sha) and isinstance(sha_from, str) else None
        other = {k: v for k, v in value.items() if k not in cls._KEYS}
        return cls(_Stat(path, size, modified, file_id), identity, previous, sha256, other)

    def to_json(self) -> dict:
        out = dict(self.other)
        out.update(path=self.stat.path, bytes=self.stat.bytes, modified=self.stat.modified, identity=self.identity)
        if self.stat.file_id is not None:
            out["file_id"] = self.stat.file_id
        if self.previous is not None:
            out["previous"] = self.previous
        if self.sha256 is not None:
            out["sha256"], out["sha256_from"] = self.sha256
        return out


def store_sha256(path: str) -> str | None:
    """The SHA-256 the store names the file at the real path `path` by, or None.

    SPEC tenstag specs/fingerprint-cache.md TFC-006 (SHOULD): a Hugging Face cache blob of 64 lowercase hex digits in
    `models--*/blobs/` (tenstag specs/stores/hf-hub-cache.md HFC-020: the Hub's statement, unchecked); an Ollama
    `blobs/sha256-<hex>` whose `blobs` has a `manifests` folder beside it (specs/stores/ollama.md OLM-009); a Docker
    Model Runner `blobs/sha256/<hex>` (specs/stores/docker-model-runner.md DMR-007). Never RamaLama's
    (specs/stores/ramalama.md RML-006).
    """
    p = Path(path)
    if len(p.parts) < 3:
        return None
    name, parent, grand = p.name, p.parent.name, p.parent.parent.name
    if parent == "blobs" and grand.startswith("models--") and is_hex64(name):
        return name
    if parent == "blobs" and name.startswith("sha256-") and is_hex64(name[7:]) and (p.parent.parent / "manifests").is_dir():
        return name[7:]
    if parent == "sha256" and grand == "blobs" and is_hex64(name):
        return name
    return None


def write_replacing(target: Path, data: bytes) -> None:
    """`data` written to a temporary file beside `target`, flushed, and renamed over it (TGS-005, TFC-004); on Windows
    the rename is retried for a short while, as a reader may hold `target` open."""
    temporary = target.with_name(f"{target.name}.tmp-{os.getpid()}-{time.time_ns()}")
    with open(temporary, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(21):
        try:
            os.replace(temporary, target)
            return
        except OSError:
            if not WINDOWS or attempt == 20:
                with contextlib.suppress(OSError):
                    os.remove(temporary)
                raise
            time.sleep(0.025)


def to_json_bytes(value) -> bytes:
    """JSON as the files are written: two-space indents, keys sorted (TGS-003: owners and keys in byte order)."""
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")


class Cache:
    """The fingerprint cache of one cache folder: the rows read, and the rows found since, to write."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self._rows: dict[str, _Row] | None = None
        self._changed: list[tuple[_Row, str | None]] = []

    def _file(self) -> Path:
        return self.folder / "fingerprints.json"

    def _read_rows(self) -> tuple[dict[str, _Row], dict]:
        """TFC-004 step 2: the rows on disk; none when the file is missing, unreadable or of another format."""
        try:
            whole = json.loads(self._file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            whole = None
        if not isinstance(whole, dict) or whole.get("format") != CACHE_FORMAT:
            whole = {}
        rows = {}
        for value in whole.get("files", []) if isinstance(whole.get("files"), list) else []:
            row = _Row.from_json(value)
            if row is not None:
                rows[row.stat.path] = row
        return rows, whole

    def _all(self) -> dict[str, _Row]:
        if self._rows is None:
            self._rows = self._read_rows()[0]
        return self._rows

    def file_identity(self, path: str | os.PathLike[str]) -> str:
        """The identity of the file at `path`: from a row when TFC-003 allows, else read (and remembered)."""
        stat = _Stat.of(path)
        same = lambda r: r.stat.bytes == stat.bytes and r.stat.modified == stat.modified  # noqa: E731
        row = self._all().get(stat.path)
        if row is not None and same(row):
            if row.sha256 is None and (sha := store_sha256(stat.path)) is not None:
                self._remember(replace(row, sha256=(sha, "store")), None)
            return row.identity
        if stat.file_id is not None:
            moved = next((r for r in self._all().values() if r.stat.file_id == stat.file_id and same(r)), None)
            if moved is not None:
                log.debug("%s: moved from %s; not read again", stat.path, moved.stat.path)
                self._remember(replace(moved, stat=stat), moved.stat.path)
                return moved.identity
        digest, size = _digest_file(stat.path)
        if size != stat.bytes:
            raise OSError(f"{path}: the file changed while it was read")
        identity = "tfp1:" + digest.hex()
        old = self._all().get(stat.path)
        # TFC-004 step 3: a path whose contents changed keeps the identity it had before.
        previous = (old.previous if old.identity == identity else old.identity) if old is not None else None
        sha = store_sha256(stat.path)
        self._remember(_Row(stat, identity, previous, (sha, "store") if sha else None), None)
        return identity

    def known(self, path: str | os.PathLike[str]) -> str | None:
        """The identity of the file at `path` when a row gives it, without reading the file or writing."""
        try:
            stat = _Stat.of(path)
        except OSError:
            return None
        same = lambda r: r.stat.bytes == stat.bytes and r.stat.modified == stat.modified  # noqa: E731
        row = self._all().get(stat.path)
        if row is not None and same(row):
            return row.identity
        if stat.file_id is None:
            return None
        return next((r.identity for r in self._all().values() if r.stat.file_id == stat.file_id and same(r)), None)

    def previous(self, path: str | os.PathLike[str]) -> str | None:
        """The identity `path` had before its contents last changed, if the cache knows one."""
        row = self._all().get(path_text(os.path.realpath(path)))
        return row.previous if row else None

    def sha256(self, path: str | os.PathLike[str]) -> tuple[str, str] | None:
        """The SHA-256 the cache knows for the file at `path`, and where it came from, while its row is current."""
        try:
            stat = _Stat.of(path)
        except OSError:
            return None
        row = self._all().get(stat.path)
        if row is None or row.stat.bytes != stat.bytes or row.stat.modified != stat.modified:
            return None
        return row.sha256

    def set_read_sha256(self, path: str | os.PathLike[str], sha256: str) -> None:
        """Records a SHA-256 computed from the bytes (TFC-006: it replaces one from the store's name)."""
        try:
            stat = _Stat.of(path)
        except OSError:
            return
        row = self._all().get(stat.path)
        if row is not None and row.stat == stat:
            self._remember(replace(row, sha256=(sha256, "read")), None)

    def _remember(self, row: _Row, moved_from: str | None) -> None:
        rows = self._all()
        if moved_from is not None:
            rows.pop(moved_from, None)
        rows[row.stat.path] = row
        self._changed.append((row, moved_from))

    def save(self) -> None:
        """TFC-004: the rows found since the last save, merged into the file under its lock. A write that fails is
        logged, not raised: the fingerprints are still right, and are computed again next time."""
        if not self._changed:
            return
        changed, self._changed = self._changed, []
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            with locked(self.folder / "fingerprints.lock"):
                rows, whole = self._read_rows()
                for row, moved_from in changed:
                    if moved_from is not None:
                        rows.pop(moved_from, None)
                    rows[row.stat.path] = row
                self._write(rows, whole)
        except OSError as e:
            log.debug("%s: the fingerprint cache was not written (%s)", self.folder, e)

    def _write(self, rows: dict[str, _Row], whole: dict) -> None:
        whole = dict(whole)
        whole["format"] = CACHE_FORMAT
        whole["files"] = [rows[p].to_json() for p in sorted(rows)]
        write_replacing(self._file(), to_json_bytes(whole))

    def clean(self) -> int:
        """TFC-005: drops the rows of files gone from folders that are still there; returns how many."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with locked(self.folder / "fingerprints.lock"):
            rows, whole = self._read_rows()

            def gone(path: str) -> bool:
                return not os.path.lexists(path) and os.path.isdir(os.path.dirname(path))

            kept = {p: r for p, r in rows.items() if not gone(p)}
            dropped = len(rows) - len(kept)
            if dropped:
                self._write(kept, whole)
            self._rows = kept
        return dropped


def sha256_file(path: str | os.PathLike[str], progress: Callable[[int, int], None] | None = None) -> str:
    """The full SHA-256 of the file at `path`, with `progress(read, size)` told as it goes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        done = 0
        while chunk := f.read(4 << 20):
            h.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, size)
    return h.hexdigest()
