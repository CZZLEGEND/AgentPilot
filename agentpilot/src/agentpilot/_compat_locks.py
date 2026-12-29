"""Cross-platform advisory file locks.

POSIX delegates to ``fcntl.flock``.  Windows uses ``msvcrt.locking`` byte-range
locks.  A directory lock on Windows hashes the resolved directory path into a
lock file under the system temporary directory so no sidecar appears beside
``memory.md``.
"""

from __future__ import annotations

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

    def _prepare_fd(fd: int) -> None:
        if os.fstat(fd).st_size == 0:
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, b"\0")
        os.lseek(fd, 0, os.SEEK_SET)

    def try_lock_exclusive(file_obj: _Lockable) -> bool:
        fd = file_obj.fileno()
        _prepare_fd(fd)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    def unlock(file_obj: _Lockable) -> None:
        fd = file_obj.fileno()
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass

    @contextmanager
    def exclusive_directory_lock(directory: Path) -> Iterator[None]:
        lock_root = Path(tempfile.gettempdir()) / "agentpilot-locks"
        lock_root.mkdir(parents=True, exist_ok=True)
        resolved = str(Path(directory).resolve()).lower().encode("utf-8")
        digest = hashlib.sha256(resolved).hexdigest()
        lock_path = lock_root / f"{digest}.lock"
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            _prepare_fd(fd)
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
                try:
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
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
