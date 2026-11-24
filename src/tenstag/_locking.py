"""Exclusive locks on lock files, as every implementation takes them.

SPEC tenstag specs/tag-store.md TGS-005 step 1 (MUST), fingerprint-cache.md TFC-004 step 1 (MUST): `flock(LOCK_EX)` on
Unix; `LockFileEx` with `LOCKFILE_EXCLUSIVE_LOCK` over byte 0 on Windows (here `msvcrt.locking`, which locks byte 0
with `LockFile`, and so conflicts with every other implementation's lock). Waited for. The lock file stays.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from pathlib import Path

from ._env import WINDOWS


@contextlib.contextmanager
def locked(path: Path) -> Iterator[None]:
    """Holds an exclusive lock on the file `path` (created if missing) for the `with` block."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        if WINDOWS:
            import msvcrt
            import time

            os.lseek(fd, 0, os.SEEK_SET)
            while True:
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
            try:
                yield
            finally:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
