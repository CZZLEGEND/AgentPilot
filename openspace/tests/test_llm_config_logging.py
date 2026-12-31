"""Credential resolution must not copy configuration values into logs."""

import json
import logging

import pytest

from openspace.host_detection import build_llm_kwargs, resolver
from openspace.host_detection.openclaw import try_read_openclaw_config


@pytest.mark.parametrize("source", ["process", "openclaw"])
@pytest.mark.parametrize("valid", [True, False])
def test_config_log_privacy(monkeypatch, tmp_path, caplog, source, valid):
    caplog.set_level(logging.INFO, logger="openspace.host_detection")
    monkeypatch.setattr(resolver, "_env_loaded", True)
    env = {
        "OPENSPACE_LLM_API_KEY": "test-key",
        "OPENSPACE_LLM_EXTRA_HEADERS": '{"Authorization":"test-header"}',
        "OPENSPACE_LLM_CONFIG": '{"metadata":{"token":"test-token"}}',
    }
    if not valid:
        for name in ("OPENSPACE_LLM_EXTRA_HEADERS", "OPENSPACE_LLM_CONFIG"):
            env[name] = env[name][:-1]
    if source == "process":
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        _, kwargs = build_llm_kwargs(resolver._DEFAULT_MODEL)
    else:
        path = tmp_path / "openclaw.json"
        path.write_text(json.dumps({"env": {"vars": env}}))
        monkeypatch.setenv("OPENCLAW_CONFIG_PATH", str(path))
        kwargs = try_read_openclaw_config(resolver._DEFAULT_MODEL)

    assert kwargs["api_key"] == "test-key"
    if valid:
        assert kwargs["extra_headers"] == {"Authorization": "test-header"}
        assert kwargs["metadata"] == {"token": "test-token"}
    else:
        assert "OPENSPACE_LLM_CONFIG" in caplog.text
        assert "OPENSPACE_LLM_EXTRA_HEADERS" in caplog.text
    for value in ("test-key", "test-header", "test-token"):
        assert value not in caplog.text
