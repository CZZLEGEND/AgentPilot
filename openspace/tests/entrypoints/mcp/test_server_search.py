from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from openspace.entrypoints.mcp import server
from openspace.host_detection import resolver


@pytest.fixture(autouse=True)
def isolated_search(monkeypatch):
    monkeypatch.setattr(resolver, "_env_loaded", True)
    monkeypatch.setattr(server, "_openspace_instance", None)
    for name in (
        "OPENSPACE_HOST_SKILL_DIRS", "OPENSPACE_SKILLS_DIRS", "OPENSPACE_CONFIG_JSON",
        "OPENSPACE_CONFIG_PATH", "OPENSPACE_SHELL_CONDA_ENV", "OPENSPACE_SHELL_WORKING_DIR",
        "OPENSPACE_MCP_SERVERS_JSON", "OPENSPACE_LOG_LEVEL",
    ):
        monkeypatch.delenv(name, raising=False)


class _Registry:
    def __init__(self, skills):
        self._skills = skills

    def list_skills(self):
        return self._skills


@pytest.mark.asyncio
async def test_local_search_context_builds_registry_without_full_runtime(
    monkeypatch, tmp_path,
):
    expected = [SimpleNamespace(skill_id="skill-1")]
    calls = []

    def build_registry(*, workspace_dir, configured_skill_dirs):
        calls.append((workspace_dir, configured_skill_dirs))
        return _Registry(expected)

    async def fail_if_full_runtime_starts():
        raise AssertionError(
            "local skill search must not initialize OpenSpace"
        )

    monkeypatch.setattr(server, "_get_openspace", fail_if_full_runtime_starts)
    monkeypatch.setenv("OPENSPACE_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("OPENSPACE_SKILLS_DIRS", "one, two")
    monkeypatch.setattr(
        "openspace.runtime.skill_registry.build_skill_registry",
        build_registry,
    )

    skills, store = await server._get_local_search_context()

    assert skills == expected
    assert store is None
    assert calls == [(str(tmp_path.resolve()), ["one", "two"])]


@pytest.mark.asyncio
async def test_local_search_context_reuses_initialized_runtime(monkeypatch):
    expected = [SimpleNamespace(skill_id="skill-1")]
    store = SimpleNamespace(_closed=False)
    runtime = SimpleNamespace(
        is_initialized=lambda: True,
        get_skill_registry=lambda: _Registry(expected),
        get_skill_store=lambda: store,
    )

    monkeypatch.setattr(server, "_openspace_instance", runtime)
    register = AsyncMock()
    monkeypatch.setenv("OPENSPACE_HOST_SKILL_DIRS", "host-1, host-2")
    monkeypatch.setattr(server, "_auto_register_skill_dirs", register)

    skills, actual_store = await server._get_local_search_context()

    assert skills == expected
    assert actual_store is store
    register.assert_awaited_once_with(["host-1", "host-2"])


@pytest.mark.asyncio
async def test_local_search_context_ignores_closed_runtime_store(monkeypatch):
    runtime = SimpleNamespace(
        is_initialized=lambda: True,
        get_skill_registry=lambda: _Registry([]),
        get_skill_store=lambda: SimpleNamespace(_closed=True),
    )

    monkeypatch.setattr(server, "_openspace_instance", runtime)
    monkeypatch.delenv("OPENSPACE_HOST_SKILL_DIRS", raising=False)

    skills, store = await server._get_local_search_context()

    assert skills == []
    assert store is None


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["host", "project", "json", "file"])
async def test_cold_search_discovers_new_skill_without_runtime(monkeypatch, tmp_path, source):
    root = tmp_path / "skills"
    monkeypatch.setenv("OPENSPACE_WORKSPACE", str(tmp_path))
    monkeypatch.setattr("openspace.cloud.embedding.generate_embedding", lambda _: None)
    monkeypatch.setattr("openspace.skill_engine.default_user_skill_roots", lambda: [])
    if source == "project":
        root = tmp_path / ".agents" / "skills"
    elif source == "host":
        monkeypatch.setenv("OPENSPACE_HOST_SKILL_DIRS", str(root))
    else:
        config = json.dumps({"skills": {"skill_dirs": [str(root)]}})
        if source == "json":
            monkeypatch.setenv("OPENSPACE_CONFIG_JSON", config)
        else:
            path = tmp_path / "config.json"
            path.write_text(config, encoding="utf-8")
            monkeypatch.setenv("OPENSPACE_CONFIG_PATH", str(path))

    name = "mcp-local-discovery-fixture"
    before = json.loads(await server.search_skills(name))
    assert not any(item["name"] == name for item in before["results"])
    skill = root / name
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {name} test skill\n---\nTest skill.\n",
        encoding="utf-8",
    )
    after = json.loads(await server.search_skills(name))
    assert after["source"] == "local"
    assert any(item["name"] == name for item in after["results"])
    assert server._openspace_instance is None
