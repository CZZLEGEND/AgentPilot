"""Unit tests for the TrustedRouter model provider."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from openspace.cloud import embedding
from openspace.host_detection import build_llm_kwargs, resolver
from openspace.llm.thinking import ThinkingConfig, build_thinking_request_params
from openspace.services.runtime_support.cost import canonical_model_name

TRUSTEDROUTER_BASE = "https://api.trustedrouter.com/v1"
MODEL = "trustedrouter/anthropic/claude-sonnet-5.5"


@pytest.fixture(autouse=True)
def isolated_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hide the developer's keys, .env files, and host-agent configs."""
    monkeypatch.setattr(resolver, "_env_loaded", True)
    names = {name for group in resolver._PROVIDER_NATIVE_ENV_VARS.values() for name in group}
    names |= {
        "OPENAI_BASE_URL",
        "MINIMAX_API_BASE",
        "OPENSPACE_LLM_API_BASE",
        "OPENSPACE_LLM_API_KEY",
        "OPENSPACE_LLM_CONFIG",
        "OPENSPACE_LLM_EXTRA_HEADERS",
    }
    for name in names:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NANOBOT_CONFIG_PATH", str(tmp_path / "nanobot.json"))
    monkeypatch.setenv("OPENCLAW_CONFIG_PATH", str(tmp_path / "openclaw.json"))


def _write_nanobot(tmp_path: Path, providers: dict[str, Any], **defaults: str) -> None:
    config = {"providers": providers, "agents": {"defaults": defaults}}
    (tmp_path / "nanobot.json").write_text(json.dumps(config), encoding="utf-8")


def _write_openclaw(tmp_path: Path, env: dict[str, str]) -> None:
    config = {"env": {"vars": env}}
    (tmp_path / "openclaw.json").write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.parametrize(
    ("model", "sent"),
    [
        (MODEL, "openai/anthropic/claude-sonnet-5.5"),
        ("trustedrouter/auto", "openai/trustedrouter/auto"),
        ("trustedrouter/trustedrouter/auto", "openai/trustedrouter/auto"),
    ],
)
def test_env_key_routes_to_trustedrouter(
    monkeypatch: pytest.MonkeyPatch, model: str, sent: str
) -> None:
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-key")

    resolved, kwargs = build_llm_kwargs(model)

    assert resolved == sent
    assert kwargs == {
        "api_key": "tr-key",
        "api_base": TRUSTEDROUTER_BASE,
        "extra_headers": {"X-Title": "OpenSpace"},
    }


def test_env_key_ignores_api_base_of_another_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_BASE", "https://openrouter.ai/api/v1")

    _, kwargs = build_llm_kwargs(MODEL)

    assert kwargs["api_base"] == TRUSTEDROUTER_BASE


def test_env_key_wins_over_a_generic_key_without_a_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "generic-key")
    assert build_llm_kwargs(MODEL)[1]["api_key"] == "generic-key"

    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-key")
    _, kwargs = build_llm_kwargs(MODEL)

    assert kwargs["api_key"] == "tr-key"
    assert kwargs["api_base"] == TRUSTEDROUTER_BASE


def test_explicit_key_and_base_win(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "explicit-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_BASE", "http://127.0.0.1:9000/v1")

    _, kwargs = build_llm_kwargs(MODEL)

    assert kwargs == {"api_key": "explicit-key", "api_base": "http://127.0.0.1:9000/v1"}


def test_missing_key_never_uses_another_providers_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    _write_nanobot(
        tmp_path,
        {"anthropic": {"apiKey": "anthropic-key"}, "openrouter": {"apiKey": "or-key"}},
        provider="anthropic",
    )
    _write_openclaw(tmp_path, {"ANTHROPIC_API_KEY": "claw-anthropic-key"})

    _, kwargs = build_llm_kwargs(MODEL)

    # A non-empty value stops LiteLLM from falling back to OPENAI_API_KEY.
    assert kwargs["api_key"] == "trustedrouter-api-key-not-set"
    assert kwargs["api_base"] == TRUSTEDROUTER_BASE


def test_minimax_model_does_not_export_trustedrouter_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-key")

    resolved, _ = build_llm_kwargs("trustedrouter/minimax/minimax-m3")

    assert resolved == "openai/minimax/minimax-m3"
    assert "MINIMAX_API_KEY" not in resolver.os.environ


@pytest.mark.parametrize("provider", ["auto", "trustedrouter", "openrouter"])
def test_nanobot_key(tmp_path: Path, provider: str) -> None:
    _write_nanobot(
        tmp_path,
        {"openrouter": {"apiKey": "or-key"}, "trustedrouter": {"apiKey": "nano-key"}},
        provider=provider,
    )

    resolved, kwargs = build_llm_kwargs(MODEL)

    assert resolved == "openai/anthropic/claude-sonnet-5.5"
    assert kwargs["api_key"] == "nano-key"
    assert kwargs["api_base"] == TRUSTEDROUTER_BASE


def test_nanobot_default_provider_adds_prefix(tmp_path: Path) -> None:
    _write_nanobot(
        tmp_path, {"trustedrouter": {"apiKey": "nano-key"}}, provider="trustedrouter"
    )

    resolved, kwargs = build_llm_kwargs("anthropic/claude-sonnet-5.5")

    assert resolved == "openai/anthropic/claude-sonnet-5.5"
    assert kwargs["api_key"] == "nano-key"


def test_openclaw_key(tmp_path: Path) -> None:
    _write_openclaw(
        tmp_path, {"OPENROUTER_API_KEY": "or-key", "TRUSTEDROUTER_API_KEY": "claw-key"}
    )

    _, kwargs = build_llm_kwargs(MODEL)

    assert kwargs["api_key"] == "claw-key"
    assert kwargs["api_base"] == TRUSTEDROUTER_BASE


def test_openrouter_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-key")
    model = "openrouter/anthropic/claude-sonnet-4.5"

    assert build_llm_kwargs(model) == (model, {"api_key": "or-key"})


def test_cost_lookup_uses_the_vendor_model_name() -> None:
    assert canonical_model_name("openai/anthropic/claude-sonnet-4.5") == "claude-sonnet-4.5"
    assert canonical_model_name("openai/openai/gpt-5.2") == "gpt-5.2"
    assert canonical_model_name("openai/gpt-5.2") == "gpt-5.2"


def test_claude_thinking_is_sent_as_an_effort_level() -> None:
    from litellm.utils import get_optional_params

    model, _ = build_llm_kwargs("trustedrouter/anthropic/claude-sonnet-4.6")
    params, budget = build_thinking_request_params(
        ThinkingConfig.adaptive(), model, effort="high", max_output_tokens=8192
    )

    # The parameters pass LiteLLM's own check for the OpenAI client.
    sent = get_optional_params(
        model="anthropic/claude-sonnet-4.6", custom_llm_provider="openai", **params
    )
    assert sent["reasoning_effort"] == "high"
    assert budget == 0

    direct, _ = build_thinking_request_params(
        ThinkingConfig.adaptive(),
        "openrouter/anthropic/claude-sonnet-4.6",
        effort="high",
        max_output_tokens=8192,
    )
    assert direct == {"thinking": {"type": "adaptive"}}


class _Response:
    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def read(self) -> bytes:
        return b'{"data": [{"embedding": [0.5]}]}'


@pytest.mark.parametrize(
    ("env", "url", "model", "title"),
    [
        (
            {"TRUSTEDROUTER_API_KEY": "tr-key"},
            f"{TRUSTEDROUTER_BASE}/embeddings",
            "openai/text-embedding-3-small",
            "OpenSpace",
        ),
        (
            {"TRUSTEDROUTER_API_KEY": "tr-key", "OPENROUTER_API_KEY": "or-key"},
            "https://openrouter.ai/api/v1/embeddings",
            "text-embedding-3-small",
            None,
        ),
    ],
)
def test_embedding_request(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    url: str,
    model: str,
    title: str | None,
) -> None:
    from openspace.skill_engine.skill_ranker import SkillRanker

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    sent: list[Any] = []

    def fake_urlopen(request: Any, timeout: float) -> _Response:
        sent.append(request)
        return _Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    assert embedding.generate_embedding("text") == [0.5]
    assert SkillRanker._generate_embedding("text") == [0.5]

    assert len(sent) == 2
    for request in sent:
        assert request.full_url == url
        assert json.loads(request.data)["model"] == model
        assert request.get_header("X-title") == title
