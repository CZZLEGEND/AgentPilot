"""Background execution and polling scoped to a single MCP connection."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import anyio
from anyio.abc import TaskGroup

from openspace.cloud.redaction import redact_cloud_secret

_TASK_LOG_LIMIT = 200
_TASK_KEEP_MAX = 50


@dataclass
class TaskState:
    task_id: str = field(default_factory=lambda: "task_" + uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)
    status: str = "running"
    percent: int = 0
    logs: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=_TASK_LOG_LIMIT))
    result: dict[str, Any] | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        self.update("Queued")

    def update(self, message: str, percent: int | None = None) -> None:
        if percent is not None:
            self.percent = max(self.percent, percent)
        self.logs.append({"ts": time.time(), "percent": self.percent, "message": message})

    def on_event(self, event: str, data: dict[str, Any]) -> None:
        # Only expose iteration counts for this task. Other events can contain
        # prompts, tool output or activity from a different agent.
        if event != "agent_progress" or data.get("task_id") != self.task_id:
            return
        if data.get("agent_id", "primary") != "primary":
            return
        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            return
        step, total = metadata.get("iteration"), metadata.get("max_iterations")
        if isinstance(step, int) and isinstance(total, int) and 0 < step <= total:
            self.update(f"Iteration {step}/{total}", min(99, step * 100 // total))

    async def run(self, execute: Callable[[TaskState], Awaitable[dict[str, Any]]]) -> None:
        try:
            result = await execute(self)
        except asyncio.CancelledError:
            self.status = "cancelled"
            self.update("Cancelled")
            raise
        except Exception as exc:
            self.fail(str(exc))
            return

        status = result.get("status")
        if status in ("success", "completed"):
            self.result = result
            self.status = "completed"
            self.update("Completed", 100)
        elif status in ("cancelled", "incomplete"):
            self.result = result
            self.status = status
            self.update(status.capitalize())
        else:
            detail = result.get("error") or result.get("response")
            self.fail(detail or f"Task ended with status {status}")

    def fail(self, error: str) -> None:
        self.status = "failed"
        self.error = redact_cloud_secret(str(error))[:2000]
        self.update("Failed")

    def snapshot(self, include_logs: bool) -> dict[str, Any]:
        out = {
            "task_id": self.task_id,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.logs[-1]["ts"],
            "progress": self.percent,
            "total": 100,
            "percent": self.percent,
            "current_step": self.logs[-1]["message"],
        }
        if include_logs:
            out["logs"] = list(self.logs)
        if self.result is not None:
            out["result"] = self.result
        if self.error is not None:
            out["error"] = self.error
        return out


class SessionTasks:
    def __init__(self, workers: TaskGroup):
        self._workers = workers
        self._tasks: dict[str, TaskState] = {}

    def get(self, task_id: str) -> TaskState | None:
        return self._tasks.get(task_id)

    def submit(self, execute: Callable[[TaskState], Awaitable[dict[str, Any]]]) -> str:
        # No await between making room and reserving the slot. Never evict a
        # running task, even if the client submits faster than it can poll.
        if len(self._tasks) >= _TASK_KEEP_MAX:
            finished = (t for t in self._tasks.values() if t.status != "running")
            oldest = min(finished, key=lambda t: t.logs[-1]["ts"], default=None)
            if oldest is None:
                raise RuntimeError("Too many pending tasks. Wait for a task to finish.")
            del self._tasks[oldest.task_id]

        state = TaskState()
        self._workers.start_soon(state.run, execute)
        self._tasks[state.task_id] = state
        return state.task_id


@asynccontextmanager
async def task_lifespan(app: Any) -> AsyncIterator[SessionTasks]:
    """Keep jobs alive across calls, cancel them when the MCP session closes."""
    async with anyio.create_task_group() as workers:
        try:
            yield SessionTasks(workers)
        finally:
            workers.cancel_scope.cancel()
