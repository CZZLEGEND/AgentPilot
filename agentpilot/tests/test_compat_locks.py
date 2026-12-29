"""Exercise the POSIX and Windows advisory lock compatibility layer."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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


if __name__ == "__main__":
    unittest.main()
