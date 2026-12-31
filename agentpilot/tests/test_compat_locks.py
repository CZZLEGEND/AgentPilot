"""Exercise the POSIX and Windows advisory lock compatibility layer."""

import errno
import importlib.util
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agentpilot import _compat_locks

from agentpilot._compat_locks import (
    exclusive_directory_lock,
    try_lock_exclusive,
    unlock,
)


class CompatLockTests(unittest.TestCase):
    def test_try_lock_exclusive_reports_contention(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "lock"
            with path.open("a") as first, path.open("a") as second:
                self.assertTrue(try_lock_exclusive(first))
                try:
                    self.assertFalse(try_lock_exclusive(second))
                finally:
                    unlock(first)
                self.assertTrue(try_lock_exclusive(second))
                unlock(second)

    def test_exclusive_directory_lock_round_trip(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with exclusive_directory_lock(root):
                pass
            with exclusive_directory_lock(root):
                pass
            self.assertEqual(list(root.iterdir()), [])


class WindowsLockTests(unittest.TestCase):
    """Run the Windows error paths on every platform."""

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.crt = Mock(LK_NBLCK=2, LK_UNLCK=0)
        spec = importlib.util.spec_from_file_location("win_locks", _compat_locks.__file__)
        self.locks = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"fcntl": None, "msvcrt": self.crt}):
            spec.loader.exec_module(self.locks)
        self.enterContext(patch.object(self.locks.tempfile, "gettempdir", return_value=self.temp.name))

    def test_directory_retries_contention_then_releases(self):
        self.crt.locking.side_effect = [OSError(errno.EACCES, "busy"), None, None]
        with patch.object(self.locks.time, "sleep") as sleep:
            with self.locks.exclusive_directory_lock(self.root):
                pass
        sleep.assert_called_once()
        self.assertEqual([c.args[1] for c in self.crt.locking.call_args_list], [2, 2, 0])

    def test_permanent_lock_errors_are_not_contention(self):
        for code in (errno.EBADF, errno.EINVAL):
            with self.subTest(code=code):
                self.crt.locking.side_effect = OSError(code, "permanent failure")
                with (self.root / "ticket").open("a") as ticket:
                    with self.assertRaises(OSError) as error:
                        self.locks.try_lock_exclusive(ticket)
                    self.assertEqual(error.exception.errno, code)
                with patch.object(self.locks.time, "sleep", side_effect=AssertionError):
                    with self.assertRaises(OSError) as error:
                        with self.locks.exclusive_directory_lock(self.root):
                            self.fail("lock unexpectedly acquired")
                self.assertEqual(error.exception.errno, code)

    def test_unlock_errors_are_reported(self):
        self.crt.locking.side_effect = [None, OSError(errno.EBADF, "unlock failed")]
        with (self.root / "ticket").open("a") as ticket:
            self.assertTrue(self.locks.try_lock_exclusive(ticket))
            with self.assertRaises(OSError):
                self.locks.unlock(ticket)


if __name__ == "__main__":
    unittest.main()
