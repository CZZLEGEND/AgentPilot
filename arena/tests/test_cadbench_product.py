"""Exercise the published CAD Bench configuration without downloading the task set."""

import hashlib
import json
import shutil
from collections import Counter
from contextlib import closing
from pathlib import Path

import pytest
from rsi_arena.benchmarks.cadbench import production, release, trial
from rsi_arena.client import ArenaClient
from rsi_arena.experiment import load_experiment_toml, read_experiment
from rsi_arena.held_out_roster import run_held_out_roster
from rsi_arena.inner_agent_runtime import FrozenInnerAgentSelection
from rsi_arena.launcher import launch_command, resume_command
from rsi_arena.product_composition import compose_resumed_generic_run
from rsi_arena.run_layout import RunValidationError

EXAMPLES = Path(__file__).parents[1] / "examples"
FLANGE = "freecad-ff7883ab0c"


@pytest.fixture
def source(tmp_path, monkeypatch):
    experiment = load_experiment_toml(EXAMPLES / "cadbench.toml")
    runtime = tmp_path / "runtime.json"
    experiment["benchmarks"][0]["config"]["runtime_file"] = str(runtime)
    (tmp_path / "npm-cache").mkdir()
    (tmp_path / "dataset").mkdir()
    shutil.copyfile(EXAMPLES / "cadbench-split.json", tmp_path / "dataset/roster.json")
    runtime.write_text(
        json.dumps(
            {
                "dataset_dir": "dataset/tasks",
                "solver_image": "sha256:" + "a" * 64,
                "verifier_image": "sha256:" + "b" * 64,
                "provider": "fixture",
                "models": [{"id": "my-model", "input": ["text", "image"]}],
                "base_url": "https://example.invalid/v1",
                "credential_env": "CAD_TEST_PROVIDER",
                "npm_cache": "npm-cache",
            }
        )
    )
    monkeypatch.setenv("CAD_TEST_PROVIDER", "private-provider-value")
    return experiment


def freeze(source, root):
    return production.FrozenCAD(
        source["benchmarks"][0]["config"],
        control_root=root,
        inner_agent_selection=FrozenInnerAgentSelection("builtin:pi", {}),
    )


def test_pinned_split_and_task_boundary(tmp_path, source):
    package = freeze(source, tmp_path)
    dev = package.plan.development_task_ids
    held = package.held_out_task_ids_for_evaluator()
    assert set(dev).isdisjoint(held)
    assert not any(i in json.dumps(source) for i in held)
    kinds = {key: row["kind"] for key, row in package.release.rows.items()}
    assert Counter(map(kinds.get, dev)) == {"create": 3, "create_edit": 3, "drawing": 4}
    assert Counter(map(kinds.get, held)) == {
        "create": 27,
        "create_edit": 27,
        "drawing": 36,
    }
    assert not list(package.release.directory.iterdir())
    (tmp_path / "dataset/roster.json").write_text("{}")
    with pytest.raises(ValueError, match="pinned v3 split"):
        freeze(source, tmp_path)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("verifier_image", "latest", "immutable"),
        ("solver_image", "latest", "immutable"),
        ("models", [{"id": "my-model", "headers": {}}], "public model metadata"),
        ("timeout_sec", False, "positive finite"),
        ("timeout_sec", -1, "positive finite"),
        ("credential_env", "CAD_TEST_PROVIDER_UNSET", "credential"),
    ],
)
def test_invalid_runtime(tmp_path, source, field, value, message):
    runtime = tmp_path / "runtime.json"
    settings = json.loads(runtime.read_bytes())
    runtime.write_text(json.dumps({**settings, field: value}))
    with pytest.raises(ValueError, match=message):
        freeze(source, tmp_path)


def test_harbor_download_verifies_before_caching_and_on_reuse(
    tmp_path, source, monkeypatch
):
    dataset = freeze(source, tmp_path).release
    content = b"Build a cylinder"
    ref = hashlib.sha256(
        f"instruction.md\0{hashlib.sha256(content).hexdigest()}\n".encode()
    ).hexdigest()
    dataset.rows[FLANGE]["ref"] = ref
    fetched = iter([b"incomplete", content])

    def download(argv, *, check):
        assert check
        assert argv[:-1] == [
            "harbor",
            "download",
            f"gnucleus-ai/{FLANGE}@sha256:{ref}",
            "-o",
        ]
        target = Path(argv[-1]) / FLANGE
        target.mkdir()
        (target / "instruction.md").write_bytes(next(fetched))

    monkeypatch.setattr(release.subprocess, "run", download)
    with pytest.raises(ValueError, match="digest mismatch"):
        dataset.task(FLANGE)
    assert not list(dataset.directory.iterdir())
    task = dataset.task(FLANGE)
    assert dataset.task(FLANGE) == task
    (task / "instruction.md").write_text("changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        dataset.task(FLANGE)
    (task / "link").symlink_to(task / "instruction.md")
    with pytest.raises(ValueError, match="Unexpected entry"):
        dataset.task(FLANGE)
    with pytest.raises(ValueError, match="Unknown CAD"):
        dataset.task("../other")


def test_open_learning_replay_and_held_out_roster(tmp_path, source, monkeypatch):
    """Use real Arena admission, publication, checkpointing and held-out reporting."""
    task = tmp_path / "fixture"
    (task / "environment").mkdir(parents=True)
    (task / "environment/view.png").write_bytes(b"public drawing")
    (task / "environment/Dockerfile").write_text("build only")
    (task / "instruction.md").write_text("Build a cylinder")
    (task / "tests").mkdir()
    (task / "tests/reference.FCStd").write_bytes(b"private geometry")
    (task / "task.toml").write_text(
        'artifacts=["/app/answer.py"]\n[agent]\ntimeout_sec=30\n[verifier]\ntimeout_sec=60\n'
    )
    evaluated = []
    monkeypatch.setattr(release.CADRelease, "task", lambda self, task_id: task)

    def build(candidate, root, *args):
        code = (candidate.checkout_path / "example.js").read_bytes()
        return {
            "candidate_version": "git-tree-sha1:" + candidate.tree_sha,
            "build_sha256": hashlib.sha256(code).hexdigest(),
        }

    monkeypatch.setattr(trial, "_build", build)

    async def solve(root, site, timeout, ticket):
        evaluated.append(root.name)
        assert not (root / "workspace/tests").exists()
        (root / "workspace/answer.py").write_text("# model")
        (root / "solver-trace.jsonl").write_text(
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": "stop",
                        "model": "my-model",
                        "provider": "fixture",
                        "usage": {
                            "input": 3,
                            "cacheRead": 1,
                            "cacheWrite": 0,
                            "output": 2,
                        },
                    },
                }
            )
            + "\n"
        )
        return 0

    monkeypatch.setattr(trial, "solve", solve)

    def grade(site, root, tests, timeout):
        build = json.loads((root / "build.json").read_bytes())
        score = 0.75 if build["build_sha256"] == seed_digest else 1.0
        return score, {"score/reward.json": json.dumps({"reward": score}).encode()}

    monkeypatch.setattr(trial, "_grade", grade)
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "example.js").write_text("console.log('seed')")
    seed_digest = hashlib.sha256((seed / "example.js").read_bytes()).hexdigest()
    run = tmp_path / "run"
    kwargs = {"run_root": run, "capture_output": True, "text": True}
    launched = launch_command(source, workspace_root=seed, **kwargs)
    assert launched.returncode == 0, launched.stderr
    receipt = json.loads(launched.stdout)
    assert receipt["result"]["score"] == 0.75
    seed_version = receipt["candidate_version"]
    assert receipt["result"]["provenance"]["candidate_version"] == seed_version
    replay = resume_command(**kwargs)
    assert replay.returncode == 0, replay.stderr
    assert json.loads(replay.stdout) == receipt
    assert evaluated == [FLANGE]
    assert "private-provider-value" not in (run / "experiment.json").read_text()

    with closing(
        compose_resumed_generic_run(read_experiment(run), run_root=run)
    ) as resumed:
        adapter = resumed.integrations["cadbench"].development_adapter
        held = resumed.benchmark_packages["cadbench"].held_out_task_ids_for_evaluator()
        assert not any(i in launched.stdout for i in held)
        with pytest.raises(RunValidationError, match="outside"):
            adapter.public_material(held[0])
        material = adapter.public_material(FLANGE)
        assert material.task == {
            "instruction": "Build a cylinder",
            "workflow": "create_edit",
        }
        assert [item.path for item in material.artifacts] == ["view.png"]
        runner = resumed.arena_runner
        manifest = json.loads(runner.training_manifests["cadbench"].read_bytes())
        assert manifest["task_ids"] == list(adapter.frozen_task_ids)
        client = ArenaClient.from_service(runner)
        (resumed.candidate_root / "example.js").write_text("console.log('revised')")
        revised = client.run_learning_task("cadbench", FLANGE, request_key="revised")
        assert revised["candidate_version"] != seed_version
        assert revised["result"]["score"] == 1
        selected = client.finish_learning(revised["candidate_version"])
        assert selected["completion_reason"] == "judge_finish"
        assert selected["selected_checkpoint"] == revised["candidate_version"]

    runtime = tmp_path / "runtime.json"
    original = runtime.read_bytes()
    runtime.write_bytes(original + b"\n")
    with pytest.raises(RunValidationError, match="identity changed"):
        compose_resumed_generic_run(read_experiment(run), run_root=run)
    runtime.write_bytes(original)
    report = run_held_out_roster(run_root=run)
    score = report["suites"][0]["candidates"][0]["score_vector"][0]
    assert score["n_paired"] == 90
    assert score["paired_seed_score"] == 0.75
    assert score["paired_candidate_score"] == 1 and score["paired_gain"] == 0.25
    assert run_held_out_roster(run_root=run) == report
    assert Counter(evaluated) == Counter([FLANGE, *held] * 2)
