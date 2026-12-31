"""Cross-platform advisory file locks.

POSIX delegates to ``fcntl.flock``.  Windows uses ``msvcrt.locking`` byte-range
locks.  A directory lock on Windows hashes the resolved directory path into a
lock file under the system temporary directory so no sidecar appears beside
``memory.md``.
"""

from __future__ import annotations

import errno
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Protocol


class _Lockable(Protocol):
    def fileno(self) -> int: ...


try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

if fcntl is None:
    import hashlib
    import msvcrt
    import tempfile

    def _try_lock_fd(fd: int) -> bool:
        # The locked range may extend past EOF. Writing a placeholder byte
        # before locking can race with another process locking the same file.
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno != errno.EACCES:
                raise
            return False
        return True

    def _unlock_fd(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

    def try_lock_exclusive(file_obj: _Lockable) -> bool:
        return _try_lock_fd(file_obj.fileno())

    def unlock(file_obj: _Lockable) -> None:
        _unlock_fd(file_obj.fileno())

    @contextmanager
    def exclusive_directory_lock(directory: Path) -> Iterator[None]:
        lock_root = Path(tempfile.gettempdir()) / "agentpilot-locks"
        lock_root.mkdir(parents=True, exist_ok=True)
        resolved = str(Path(directory).resolve()).lower().encode("utf-8")
        digest = hashlib.sha256(resolved).hexdigest()
        lock_path = lock_root / f"{digest}.lock"
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            while not _try_lock_fd(fd):
                time.sleep(0.05)
            try:
                yield
            finally:
                _unlock_fd(fd)
        finally:
            os.close(fd)
else:

    def try_lock_exclusive(file_obj: _Lockable) -> bool:
        try:
            fcntl.flock(file_obj.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False

    def unlock(file_obj: _Lockable) -> None:
        fcntl.flock(file_obj.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def exclusive_directory_lock(directory: Path) -> Iterator[None]:
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        descriptor = os.open(directory, flags)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)
