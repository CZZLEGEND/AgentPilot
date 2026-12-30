"""Bind a frozen Polymarket release and Pi runtime to AgentPilot's Arena."""

import json
import math
import os
import re
from pathlib import Path

from rsi_arena.benchmarks.harbor_runtime.pi_benchmark import (
    FrozenPiBenchmark,
    PiTasks,
    solver_model,
)
from rsi_arena.contracts import canonical_digest
from rsi_arena.development import DevelopmentArtifact, DevelopmentMaterial
from rsi_arena.run_layout import RunValidationError, file_digest

from .release import MarketRelease
from .trial import PROMPT, run_trial


class ForecastTasks(PiTasks):
    benchmark_id = "polymarket"

    def public_material(self, task_id):
        self.check(task_id)
        task = self.package.release.task(task_id)
        return DevelopmentMaterial(
            task_id,
            {**task.market, "news_snapshot": task.snapshot},
            tuple(
                DevelopmentArtifact(
                    "news/" + name, (task.directory / "news" / name).read_bytes()
                )
                for name in ("manifest.json", "news.py", "news.sqlite")
            ),
        )

    def run_trial(self, candidate, task_id, root, *, development):
        return run_trial(self.package, candidate, task_id, root)

    def batch_row(self, trial):
        # Keep the prediction, resolution and provenance in the forecast report.
        return dict(trial.result)


class FrozenPolymarket(FrozenPiBenchmark):
    benchmark_id = "polymarket"
    tasks_type = ForecastTasks

    def __init__(self, config, *, control_root, inner_agent_selection):
        super().__init__(
            config,
            control_root=control_root,
            inner_agent_selection=inner_agent_selection,
        )
        path = Path(config["runtime_file"]).expanduser().resolve(strict=True)
        runtime = json.loads(path.read_bytes())
        self.release = MarketRelease(path.parent / runtime["release_dir"], self.plan)
        self.model = solver_model(runtime, config["model"])
        self.effort = config.get("reasoning_effort", "low")
        self.npm_cache = (path.parent / runtime["npm_cache"]).resolve(strict=True)
        self.provider = runtime["provider"]
        self.api_base = runtime["base_url"]
        self.credential = os.environ.get(runtime["credential_env"])
        if not self.credential:
            raise ValueError(
                "Set the Polymarket solver credential environment variable"
            )
        self.image = runtime["solver_image"]
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", self.image):
            raise ValueError("Pin the Polymarket Pi image by immutable ID")
        self.docker_host = runtime.get("docker_host") or "unix:///var/run/docker.sock"
        self.enable_subagents = runtime.get("enable_subagents", False)
        if type(self.enable_subagents) is not bool:
            raise ValueError("enable_subagents must be a boolean")
        self.timeout = runtime.get("timeout_sec", 1800)
        if (
            type(self.timeout) not in (int, float)
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("timeout_sec must be a positive finite number")
        self.resolved_identity = {
            "benchmark_id": self.benchmark_id,
            "freeze_id": self.plan.freeze_id,
            "release": self.plan.source_reference,
            "model": self.model,
            "effort": self.effort,
            "runtime_sha256": file_digest(path),
            "prompt_sha256": canonical_digest(PROMPT),
            "inner_agent": dict(inner_agent_selection.identity),
        }


def resume_polymarket(config, identity, **kwargs):
    package = FrozenPolymarket(config, **kwargs)
    if package.resolved_identity != identity:
        raise RunValidationError("Frozen Polymarket identity changed")
    return package
