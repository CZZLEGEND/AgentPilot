"""Exercise the actual FastMCP session lifecycle without a remote model."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mcp.shared.memory import create_connected_server_and_client_session as connect

from openspace.entrypoints.mcp import server, tasks
from openspace.entrypoints.mcp.response import format_task_result
from openspace.runtime import ExecutionResult


@pytest.fixture
def runtime(monkeypatch):
    sinks = []
    runtime = SimpleNamespace(
        sinks=sinks,
        register_event_sink=sinks.append,
        unregister_event_sink=sinks.remove,
        execute=AsyncMock(return_value=ExecutionResult(status="success", text="ok")),
    )
    monkeypatch.setattr(server, "_execution_lock", asyncio.Lock())
    monkeypatch.setattr(server, "_get_openspace", AsyncMock(return_value=runtime))
    monkeypatch.setattr(server, "_cloud_available_for_implicit_use", lambda: False)
    monkeypatch.delenv("OPENSPACE_HOST_SKILL_DIRS", raising=False)
    return runtime


async def call(client, name, **kwargs):
    response = await asyncio.wait_for(client.call_tool(name, kwargs), timeout=5)
    assert not response.isError, response.content
    return json.loads(response.content[0].text)


async def poll(client, task_id):
    async with asyncio.timeout(5):
        while True:
            data = await call(client, "get_task_status", task_id=task_id)
            if data["status"] != "running":
                return data
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_existing_client_gets_original_result(runtime):
    async with connect(server.mcp) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        schema = tools["execute_task"].inputSchema
        assert schema["properties"]["wait"]["default"] is True
        assert "wait" not in schema["required"]
        assert "get_task_status" in tools
        server._get_openspace.assert_not_called()
        result = await call(client, "execute_task", task="hello", max_iterations=4)
        assert result == format_task_result(runtime.execute.return_value)
        request = runtime.execute.await_args.args[0]
        assert request.task_id is None and request.max_iterations == 4
        assert not runtime.sinks


@pytest.mark.asyncio
async def test_progress_result_and_session_isolation(runtime):
    started, finish = asyncio.Event(), asyncio.Event()

    async def execute(request):
        assert request.capture_skill_dir is None
        for task_id, agent_id, step in [
            (request.task_id, "primary", 2),
            ("other", "primary", 3),
            (request.task_id, "child", 4),
        ]:
            runtime.sinks[0]("agent_progress", {
                "task_id": task_id, "agent_id": agent_id,
                "summary": "private output",
                "metadata": {"iteration": step, "max_iterations": 4},
            })
        started.set()
        await finish.wait()
        return ExecutionResult(status="success", text="done", task_id=request.task_id)

    runtime.execute.side_effect = execute
    async with connect(server.mcp) as client, connect(server.mcp) as other:
        submitted = await call(client, "execute_task", task="private prompt", wait=False)
        key = submitted["task_id"]
        assert submitted["status"] == "running"
        assert submitted["poll_tool"] == "get_task_status"
        await asyncio.wait_for(started.wait(), timeout=3)
        foreign = await call(other, "get_task_status", task_id=key)
        assert foreign["status"] == "not_found"
        progress = await call(client, "get_task_status", task_id=key)
        assert progress["status"] == "running"
        assert progress["percent"] == 50
        assert progress["current_step"] == "Iteration 2/4"
        assert "private" not in str(progress)
        assert "logs" in progress and "result" not in progress
        finish.set()
        done = await poll(client, key)
        assert done["status"] == "completed" and done["percent"] == 100
        assert done["result"]["task_id"] == key
        assert done["result"]["response"] == "done"
        short = await call(client, "get_task_status", task_id=key, include_logs=False)
        assert "logs" not in short and short["result"] == done["result"]
        assert not runtime.sinks


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "error", "incomplete", "cancelled"])
async def test_failure_does_not_report_success(runtime, failure):
    msg = "api_key=secret-value"
    if failure == "exception":
        runtime.execute.side_effect = RuntimeError(msg)
    else:
        runtime.execute.return_value = ExecutionResult(
            status=failure, text="partial", error=msg if failure == "error" else None,
        )
    async with connect(server.mcp) as client:
        submitted = await call(client, "execute_task", task="do work", wait=False)
        done = await poll(client, submitted["task_id"])
        if failure in ("exception", "error"):
            assert done["status"] == "failed" and done["error"]
            assert "secret-value" not in str(done)
        else:
            assert done["status"] == failure and done["result"]["response"] == "partial"
        assert done["percent"] < 100
        assert not runtime.sinks


@pytest.mark.asyncio
async def test_capacity_queue_and_disconnect(runtime, monkeypatch):
    monkeypatch.setattr(tasks, "_TASK_KEEP_MAX", 2)
    started, stopped = asyncio.Event(), asyncio.Event()

    async def block(request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    runtime.execute.side_effect = block
    async with connect(server.mcp) as client:
        first = await call(client, "execute_task", task="first", wait=False)
        await asyncio.wait_for(started.wait(), timeout=3)
        second = await call(client, "execute_task", task="second", wait=False)
        rejected = await call(client, "execute_task", task="third", wait=False)
        assert rejected["status"] == "error"
        assert first["task_id"] != second["task_id"]
        assert runtime.execute.await_count == 1
        queued = await call(client, "get_task_status", task_id=second["task_id"])
        assert queued["current_step"] == "Queued"
    await asyncio.wait_for(stopped.wait(), timeout=3)
    assert runtime.execute.await_count == 1
    assert not runtime.sinks and not server._execution_lock.locked()


@pytest.mark.asyncio
async def test_evict_finished_jobs_and_bound_logs(runtime, monkeypatch):
    monkeypatch.setattr(tasks, "_TASK_KEEP_MAX", 1)
    monkeypatch.setattr(tasks, "_TASK_LOG_LIMIT", 2)
    async with connect(server.mcp) as client:
        first = await call(client, "execute_task", task="first", wait=False)
        done = await poll(client, first["task_id"])
        assert len(done["logs"]) == 2
        second = await call(client, "execute_task", task="second", wait=False)
        gone = await call(client, "get_task_status", task_id=first["task_id"])
        assert gone["status"] == "not_found"
        assert (await poll(client, second["task_id"]))["status"] == "completed"


@pytest.mark.asyncio
async def test_task_id_and_polling_available_during_cold_start(monkeypatch):
    started, release = threading.Event(), threading.Event()

    def build_config():
        started.set()
        if not release.wait(timeout=5):
            raise AssertionError("Client could not poll during configuration")
        raise ValueError("Missing test configuration")

    monkeypatch.setattr(server, "_openspace_instance", None)
    monkeypatch.setattr(server, "_openspace_lock", asyncio.Lock())
    monkeypatch.setattr(server, "_build_runtime_config", build_config)
    async with connect(server.mcp) as client:
        try:
            submitted = await call(client, "execute_task", task="hello", wait=False)
            key = submitted["task_id"]
            assert await asyncio.to_thread(started.wait, 3)
            progress = await call(client, "get_task_status", task_id=key)
            assert progress["status"] == "running"
            assert progress["current_step"] == "Initializing OpenSpace"
        finally:
            release.set()
        done = await poll(client, key)
        assert done["status"] == "failed"
        assert done["error"] == "Missing test configuration"
