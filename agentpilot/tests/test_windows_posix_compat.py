"""Windows compatibility for the POSIX-only lock/permission call sites (#131).

Importing these modules at all is part of the regression coverage: both
``agentpilot.research.coordinator`` and ``agentpilot.policy.memory.carrier``
used to do an unconditional ``import fcntl``, which raises
``ModuleNotFoundError`` on Windows before any test body can run, and
``TraceStore`` called ``os.geteuid()`` on every store construction.
"""

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from agentpilot.policy.memory import carrier
from agentpilot.research import coordinator
from agentpilot.search import trace_store as trace_store_module
from agentpilot.search.trace_store import TraceStore, TraceStoreSecurityError


class _OsProxy:
    """Stand-in for the ``os`` module inside one module's namespace.

    Flips ``os.name`` / ``os.geteuid`` for the module under test without
    touching the real ``os`` module, which pathlib consults at runtime.
    """

    def __init__(self, name, geteuid):
        self._name = name
        self._geteuid = geteuid

    @property
    def name(self):
        return self._name

    def __getattr__(self, item):
        if item == "geteuid":
            if self._geteuid is None:
                raise AttributeError("module 'os' has no attribute 'geteuid'")
            return lambda: self._geteuid
        return getattr(os, item)


class _FakeDirStat:
    """Minimal lstat() result with POSIX owner/mode fields."""

    def __init__(self, uid, mode):
        self.st_uid = uid
        self.st_mode = mode


class TraceStorePlatformTests(unittest.TestCase):
    def test_constructs_without_posix_owner_semantics(self):
        """Windows has no usable st_uid/geteuid: the owner/mode guard is
        skipped there instead of raising AttributeError (#131)."""
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "run"
            proxy = _OsProxy(name="nt", geteuid=None)
            with mock.patch.object(trace_store_module, "os", proxy):
                store = TraceStore(target)
        self.assertEqual(store.run_root, target.absolute())

    def test_owner_only_check_still_enforced_on_posix(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "run"
            target.mkdir()
            owner_uid = target.stat().st_uid
            proxy = _OsProxy(name="posix", geteuid=owner_uid + 1)
            with mock.patch.object(trace_store_module, "os", proxy):
                with self.assertRaises(TraceStoreSecurityError):
                    TraceStore(target)

    def test_constructs_on_posix_for_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "run"
            target.mkdir()
            # lstat is stubbed so this test pins POSIX semantics even on
            # hosts (Windows) whose real st_mode carries no 0o700 bits.
            import stat as stat_module

            listing = _FakeDirStat(uid=1234, mode=stat_module.S_IFDIR | 0o700)
            proxy = _OsProxy(name="posix", geteuid=1234)
            with mock.patch.object(trace_store_module, "os", proxy), mock.patch.object(
                Path, "lstat", return_value=listing
            ):
                store = TraceStore(target)
        self.assertEqual(store.run_root, target.absolute())


class CoordinatorLockFallbackTests(unittest.TestCase):
    def test_fcntl_path_acquires_and_releases(self):
        if coordinator.fcntl is None:
            self.skipTest("fcntl is unavailable on this host")
        with tempfile.TemporaryDirectory() as tmp:
            lock_file = Path(tmp) / "ticket.lock"
            with lock_file.open("a") as handle:
                with coordinator._ticket_lock(handle) as acquired:
                    self.assertTrue(acquired)

    def test_fallback_lock_reports_contention(self):
        """With no fcntl, a second holder of the same ticket must observe the
        lock as contended instead of raising or corrupting state (#131)."""
        with tempfile.TemporaryDirectory() as tmp:
            lock_file = Path(tmp) / "ticket.lock"
            with mock.patch.object(coordinator, "fcntl", None):
                with lock_file.open("a") as first, lock_file.open("a") as second:
                    with coordinator._ticket_lock(first) as acquired:
                        self.assertTrue(acquired)
                        with coordinator._ticket_lock(second) as contended:
                            self.assertFalse(contended)


class CarrierRunLockFallbackTests(unittest.TestCase):
    def test_fallback_lock_serializes_threads(self):
        """The Windows fallback keeps the run-scoped critical section: a
        second thread blocks until the first holder leaves (#131)."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "runs" / "run-1"
            run_dir.mkdir(parents=True)
            memory_path = run_dir / "memory.md"
            entered = threading.Event()
            started = threading.Event()

            def contender():
                started.wait(timeout=5)
                with carrier._exclusive_run_lock(memory_path):
                    entered.set()

            with mock.patch.object(carrier, "fcntl", None):
                thread = threading.Thread(target=contender)
                thread.start()
                with carrier._exclusive_run_lock(memory_path):
                    started.set()
                    time.sleep(0.2)  # let the contender reach its blocking acquire
                    self.assertFalse(entered.is_set())
                thread.join(timeout=5)
                self.assertTrue(entered.is_set())


if __name__ == "__main__":
    unittest.main()
