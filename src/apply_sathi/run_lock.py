"""One apply-sathi at a time on this Mac.

`run`, `dry-run`, `login`, `inspect` and `telegram link` hold an exclusive flock on
profiles/.run.lock. The OS drops the lock when the process exits, even on a crash,
so a stale lock never needs cleaning up.
"""

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from apply_sathi.profiles import PROFILE_ID_PATTERN

RUN_LOCK_FILENAME = ".run.lock"
_UNKNOWN_HOLDER = "another profile"
_HOLDER_READ_BYTES = 64


class RunLockBusy(Exception):
    def __init__(self, holder: str) -> None:
        super().__init__(f"apply-sathi is already running for {holder}")
        self.holder = holder


def _open_lock_file(profiles_directory: Path) -> int:
    profiles_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(profiles_directory / RUN_LOCK_FILENAME, os.O_RDWR | os.O_CREAT, 0o600)
    os.fchmod(descriptor, 0o600)
    return descriptor


def _read_holder(descriptor: int) -> str:
    text = os.pread(descriptor, _HOLDER_READ_BYTES, 0).decode("utf-8", "replace").strip()
    return text if PROFILE_ID_PATTERN.fullmatch(text) else _UNKNOWN_HOLDER


def _try_lock(descriptor: int) -> bool:
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


@contextmanager
def hold_run_lock(profiles_directory: Path, profile_id: str) -> Iterator[None]:
    descriptor = _open_lock_file(profiles_directory)
    try:
        if not _try_lock(descriptor):
            raise RunLockBusy(_read_holder(descriptor))
        os.ftruncate(descriptor, 0)
        os.pwrite(descriptor, profile_id.encode("utf-8"), 0)
        yield
    finally:
        os.close(descriptor)  # closing the descriptor releases the flock


def run_lock_holder(profiles_directory: Path) -> str | None:
    """The profile holding the lock right now, or None when nothing is running."""
    descriptor = _open_lock_file(profiles_directory)
    try:
        if _try_lock(descriptor):
            return None  # free; the lock is released again when the descriptor closes
        return _read_holder(descriptor)
    finally:
        os.close(descriptor)
