"""Run a public CAD brief and grade an immutable snapshot in a separate image."""

import asyncio
import json
import os
import shutil
import subprocess
import time
import tomllib
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4

from rsi_arena.benchmarks.harbor_runtime.execution import _trusted_docker_env
from rsi_arena.benchmarks.harbor_runtime.pi_benchmark import summarize
from rsi_arena.benchmarks.harbor_runtime.pi_checkout import (
    _build,
    _json,
    _mount,
    _remove_container,
    _trace_result,
)
from rsi_arena.benchmarks.harbor_runtime.trial_files import (
    TrialFileBoundaryError,
    TrialFileMissing,
    read_bounded_trial_file,
)
from rsi_arena.development import DevelopmentArtifact, DevelopmentExecution
from rsi_arena.open_learning import MANIFEST_NAME, SOLVER_TRACE_NAME, artifact_manifest

from .solver import runtime_args, saved_session, solve

_MIB = 1024 * 1024
_EXPORTS = {"answer.py", "answer.FCStd", "answer_base.FCStd", "answer_edit.FCStd"}


def _execute(site, root, mounts, command, log, timeout):
    # Bound both processes. Killing just the Docker client can orphan a verifier.
    name = "arena-cad-verify-" + uuid4().hex
    args = [
        *runtime_args(site.docker_host, root / "passwd"),
        "--name",
        name,
        *_mount(root / "submission", "/app"),
        *_mount(root / "logs", "/logs", writable=True),
        *mounts,
        site.verifier,
        "timeout",
        "--kill-after=5",
        str(timeout),
        *command,
    ]
    with (root / log).open("wb") as out:
        try:
            subprocess.run(
                args,
                env=_trusted_docker_env(),
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=timeout + 30,
            )
        except subprocess.TimeoutExpired:
            _remove_container(site.docker_host, name)
            raise


def _grade(site, root, tests, timeout):
    _execute(
        site,
        root,
        [*_mount(tests, "/tests"), *_mount(tests / "grader", "/opt/grader")],
        ["bash", "/tests/test.sh"],
        "verifier.log",
        timeout,
    )
    reports = {
        "score/" + name: read_bounded_trial_file(
            root, "logs/verifier/" + name, maximum=8 * _MIB
        )
        for name in ("reward.json", "reward_details.json")
    }
    # The official script also writes zero on an internal scorer crash.
    details = json.loads(reports["score/reward_details.json"])
    reward = json.loads(reports["score/reward.json"])
    score = reward.get("reward") if isinstance(reward, dict) else None
    if (
        not isinstance(details, dict)
        or details.get("reason") == "scorer crashed"
        or type(score) not in (int, float)
        or not 0 <= score <= 1
    ):
        raise ValueError("Invalid official scoring result")
    return score, reports


def inspect_models(site, root, models, grader, timeout):
    """Run optional diagnostics on the scored snapshot, never on the live workspace."""
    jobs = []
    for name in models:
        png = Path(name).stem + ".png"
        jobs.append(
            (
                "previews/" + png,
                "image/png",
                png,
                "preview.py",
                ["/app/" + name, "/logs/" + png],
                "preview-" + png + ".log",
            )
        )
    if models and grader is not None:
        jobs.append(
            (
                "score/parameters.json",
                "application/json",
                "verifier/parameters.json",
                "parameters.py",
                [],
                "parameters.log",
            )
        )
    for key, media, path, script, arguments, log in jobs:
        try:
            helper = "/opt/cadbench_" + script
            mounts = _mount(Path(__file__).with_name(script), helper)
            if script == "parameters.py":
                mounts.extend(_mount(grader, "/opt/grader"))
            _execute(
                site, root, mounts, ["python", "-I", helper, *arguments], log, timeout
            )
            data = read_bounded_trial_file(root, "logs/" + path, maximum=16 * _MIB)
        except (subprocess.SubprocessError, OSError, TrialFileBoundaryError) as exc:
            yield key, media, None, type(exc).__name__
        else:
            yield key, media, data, None


def _identity(site, task_id, compiled):
    return {
        **compiled,
        "task_id": task_id,
        "task_ref": site.release.rows[task_id]["ref"],
        "solver_image": site.image,
        "verifier_image": site.verifier,
        "model": site.model["id"],
    }


def _restore(previous_root, work, identity):
    prior = json.loads((previous_root / "trial.json").read_bytes())["provenance"]
    if any(prior.get(key) != value for key, value in identity.items()):
        raise ValueError(
            "Cannot resume a different CAD task, harness, model, or runtime"
        )
    workspace = previous_root / "workspace"
    if workspace.is_symlink():
        raise ValueError("Invalid prior CAD workspace")
    shutil.copytree(workspace, work, dirs_exist_ok=True, symlinks=True)
    return saved_session(previous_root)


def run_trial(
    site, candidate, task_id, root, rollout=None, *, development, previous_root=None
):
    started = time.monotonic()
    task = site.release.task(task_id)
    config = tomllib.loads((task / "task.toml").read_text())
    timeout = config["agent"]["timeout_sec"]
    if site.timeout is not None:
        timeout = min(timeout, site.timeout)
    work = root / "workspace"
    work.mkdir(parents=True)
    shutil.copyfile(task / "instruction.md", work / "instruction.md")
    for drawing in (task / "environment").glob("*.png"):
        shutil.copyfile(drawing, work / drawing.name)
    (root / "passwd").write_text(
        f"arena:x:{os.getuid()}:{os.getgid()}:Arena:/tmp:/bin/sh\n"
    )
    compiled = {}
    try:
        try:
            compiled = _build(
                candidate, root, site.image, site.npm_cache, site.docker_host
            )
        except ValueError:
            # Invalid build output (e.g. a missing compile digest).
            code = 1
        else:
            _json(root / "build.json", compiled)
            continuation = {}
            if previous_root is not None:
                continuation["previous_session"] = _restore(
                    previous_root, work, _identity(site, task_id, compiled)
                )
            with rollout(task_id) if rollout else nullcontext(None) as ticket:
                code = asyncio.run(solve(root, site, timeout, ticket, **continuation))
    except (TimeoutError, subprocess.TimeoutExpired):
        code = None
    except (subprocess.CalledProcessError, OSError):
        code = 1
    finally:
        # Recovery needs only the build identity, saved Pi state and workspace.
        shutil.rmtree(root / "build", ignore_errors=True)
        (root / "candidate.tar").unlink(missing_ok=True)
    return collect_trial(
        site, task_id, root, compiled, code, development=development, started=started
    )


def collect_trial(site, task_id, root, compiled, code, *, development, started=None):
    """Grade files from a stopped solver and publish only approved development data."""
    if started is None:
        started = time.monotonic()
    task = site.release.task(task_id)
    config = tomllib.loads((task / "task.toml").read_text())
    last, calls = _trace_result(root / SOLVER_TRACE_NAME)
    status = (
        "timed_out"
        if code is None
        else ("completed" if code == 0 and last == "stop" else "failed")
    )
    submission = root / "submission"
    submission.mkdir()
    (root / "logs").mkdir()
    expected = {SOLVER_TRACE_NAME: "application/x-ndjson"}
    issues = {}
    files = {}
    models = []
    for path in config["artifacts"]:
        name = Path(path).name
        if name not in _EXPORTS:
            raise ValueError("Unexpected CAD export")
        key = "exports/" + name
        native = name.endswith(".FCStd")
        expected[key] = "application/x-extension-fcstd" if native else "text/x-python"
        try:
            data = read_bounded_trial_file(
                root, "workspace/" + name, maximum=(128 if native else 16) * _MIB
            )
        except (TrialFileMissing, TrialFileBoundaryError) as exc:
            issues[key] = str(exc)
            continue
        (submission / name).write_bytes(data)
        if development:
            files[key] = data
        if native:
            models.append(name)

    tests = task / "tests"
    timeout = config["verifier"]["timeout_sec"]
    score = None
    reason = None
    if status == "completed":
        try:
            score, reports = _grade(site, root, tests, timeout)
        except (subprocess.SubprocessError, ValueError, OSError, RecursionError) as exc:
            # Keep commands, private grader paths and stderr in the trusted trial root.
            reason = f"Verifier failed ({type(exc).__name__})"
        else:
            files.update(reports)
            expected.update(dict.fromkeys(reports, "application/json"))
    else:
        reason = f"Pi ended with {status}"

    if development:
        grader = tests / "grader" if score is not None else None
        for key, media, content, error in inspect_models(
            site, root, models, grader, timeout
        ):
            expected[key] = media
            if error:
                issues[key] = error
            else:
                files[key] = content
    outcome = "measured" if score is not None else "inconclusive"
    row = {"task_id": task_id, "outcome": outcome, "score": score, "summary": reason}
    result = {
        **summarize([row]),
        "task_id": task_id,
        "task_results": [row],
        "execution_status": status,
        "provenance": {**_identity(site, task_id, compiled), "last_model_stop": last},
    }
    if reason:
        result["reason"] = reason
    _json(root / "trial.json", result)
    artifacts = []
    if development:
        try:
            files[SOLVER_TRACE_NAME] = read_bounded_trial_file(
                root, SOLVER_TRACE_NAME, maximum=128 * _MIB
            )
        except (TrialFileMissing, TrialFileBoundaryError) as exc:
            issues[SOLVER_TRACE_NAME] = str(exc)
        expected["logs/trial.json"] = "application/json"
        files["logs/trial.json"] = (root / "trial.json").read_bytes()
        artifacts = [DevelopmentArtifact(k, data) for k, data in files.items()]
        manifest = artifact_manifest(expected, artifacts, issues=issues)
        artifacts.append(
            DevelopmentArtifact(MANIFEST_NAME, json.dumps(manifest, indent=2).encode())
        )
    return DevelopmentExecution(
        outcome=outcome,
        result=result,
        usage={
            "tasks": [
                {
                    "task_id": task_id,
                    "calls": calls,
                    "wall_seconds": time.monotonic() - started,
                }
            ]
        },
        trajectory=(
            {
                "event": "cad_submission_evaluated",
                "task_id": task_id,
                "execution_status": status,
            },
        ),
        artifacts=tuple(artifacts),
    )
