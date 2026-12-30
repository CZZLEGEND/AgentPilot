"""Bind Parametric CAD Bench v3 to Arena's Pi and Open Learning runtime."""

import hashlib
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
from rsi_arena.run_layout import RunValidationError

from .release import CADRelease
from .solver import PROMPT
from .trial import run_trial


class CADTasks(PiTasks):
    benchmark_id = "cadbench"

    def public_material(self, task_id):
        self.check(task_id)
        task = self.package.release.task(task_id)
        return DevelopmentMaterial(
            task_id,
            {
                "instruction": (task / "instruction.md").read_text(),
                "workflow": self.package.release.rows[task_id]["kind"],
            },
            tuple(
                DevelopmentArtifact(f.name, f.read_bytes())
                for f in sorted((task / "environment").glob("*.png"))
            ),
        )

    def run_trial(self, candidate, task_id, root, *, development):
        return run_trial(
            self.package, candidate, task_id, root, development=development
        )


class FrozenCAD(FrozenPiBenchmark):
    benchmark_id = "cadbench"
    tasks_type = CADTasks

    def __init__(self, config, *, control_root, inner_agent_selection):
        super().__init__(
            config,
            control_root=control_root,
            inner_agent_selection=inner_agent_selection,
        )
        path = Path(config["runtime_file"]).expanduser().resolve(strict=True)
        raw = path.read_bytes()
        runtime = json.loads(raw)
        self.release = CADRelease(path.parent / runtime["dataset_dir"], self.plan)
        self.npm_cache = (path.parent / runtime["npm_cache"]).resolve(strict=True)
        self.model = solver_model(runtime, config["model"])
        self.effort = config.get("reasoning_effort", "low")
        self.provider = runtime["provider"]
        self.api_base = runtime["base_url"]
        self.credential = os.environ.get(runtime["credential_env"])
        if not self.credential:
            raise ValueError("Set the CAD solver credential environment variable")
        self.docker_host = runtime.get("docker_host") or "unix:///var/run/docker.sock"
        self.image = runtime["solver_image"]
        self.verifier = runtime["verifier_image"]
        for image in (self.image, self.verifier):
            if not isinstance(image, str) or not re.fullmatch(
                r"sha256:[a-f0-9]{64}", image
            ):
                raise ValueError("Pin both CAD runtime images by immutable image ID")
        self.timeout = runtime.get("timeout_sec")
        if self.timeout is not None and (
            type(self.timeout) not in (int, float)
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("timeout_sec must be a positive finite number")
        self.resolved_identity = {
            "benchmark_id": self.benchmark_id,
            "revision": self.plan.source_reference,
            "freeze_id": self.plan.freeze_id,
            "roster_sha256": self.release.roster_digest,
            "runtime_sha256": hashlib.sha256(raw).hexdigest(),
            "model": self.model,
            "effort": self.effort,
            "solver_image": self.image,
            "verifier_image": self.verifier,
            "prompt_sha256": canonical_digest(PROMPT),
            "inner_agent": dict(inner_agent_selection.identity),
        }


def resume_cadbench(config, identity, **kwargs):
    package = FrozenCAD(config, **kwargs)
    if package.resolved_identity != identity:
        raise RunValidationError("Frozen CAD benchmark identity changed")
    return package
