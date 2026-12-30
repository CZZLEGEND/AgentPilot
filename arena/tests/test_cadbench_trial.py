"""Exercise a complete CAD trial with a synthetic task and no Docker daemon."""

import json
import os
import subprocess
from types import SimpleNamespace

import pytest
from rsi_arena.benchmarks.cadbench import trial


@pytest.fixture
def site(tmp_path, monkeypatch):
    task = tmp_path / "package"
    (task / "environment").mkdir(parents=True)
    (task / "tests/grader").mkdir(parents=True)
    (task / "tests/grader/ref.FCStd").write_bytes(b"private")
    (task / "tests/test.sh").write_text("private script")
    (task / "environment/Dockerfile").write_text("private build")
    (task / "instruction.md").write_text("Build the supplied part")
    (task / "environment/spec.png").write_bytes(b"public drawing")
    (task / "task.toml").write_text(
        'artifacts=["/app/answer.py","/app/answer.FCStd"]\n'
        "[agent]\ntimeout_sec=10\n[verifier]\ntimeout_sec=20\n"
    )

    def build(candidate, root, *_):
        (root / "build").mkdir()
        (root / "candidate.tar").touch()
        (root / "build.log").write_bytes(b"private build log")
        return {"candidate_version": "fixture", "build_sha256": "test-build"}

    monkeypatch.setattr(trial, "_build", build)
    return SimpleNamespace(
        release=SimpleNamespace(
            task=lambda _: task,
            rows={"part": {"ref": "fixture", "kind": "drawing"}},
        ),
        image="solver",
        verifier="verifier",
        timeout=None,
        npm_cache=tmp_path,
        docker_host="unused",
        model={"id": "fixture"},
    )


def stopped_solver(root):
    work = root / "workspace"
    work.mkdir(parents=True, exist_ok=True)
    (root / "passwd").touch()
    event = {
        "type": "message_end",
        "message": {
            "role": "assistant",
            "model": "fixture",
            "provider": "fixture",
            "stopReason": "stop",
            "usage": {"input": 10, "cacheRead": 7, "cacheWrite": 2, "output": 11},
        },
    }
    (root / "solver-trace.jsonl").write_text(json.dumps(event) + "\n")
    return work


def reward(root, raw='{"reward":0.75}', details='{"geometry_similarity":0.8}'):
    verifier = root / "logs/verifier"
    verifier.mkdir()
    (verifier / "reward.json").write_text(raw)
    (verifier / "reward_details.json").write_text(details)


def test_public_inputs_and_scored_snapshot(tmp_path, site, monkeypatch):
    root = tmp_path / "trial"
    site.timeout = 4
    monkeypatch.setenv("TEST_PROVIDER_KEY", "private")

    async def solve(root, site, timeout, ticket):
        assert timeout == 4 and ticket is None
        work = stopped_solver(root)
        assert sorted(p.name for p in work.iterdir()) == ["instruction.md", "spec.png"]
        assert (work / "spec.png").read_bytes() == b"public drawing"
        (work / "answer.py").write_text("fixture")
        (work / "answer.FCStd").write_bytes(b"fresh")
        (work / "scratch.txt").write_bytes(b"private")
        return 0

    def docker(argv, **kwargs):
        assert "--network=none" in argv
        assert argv[argv.index("timeout") + 1 :][:2] == ["--kill-after=5", "20"]
        assert "TEST_PROVIDER_KEY" not in kwargs["env"]
        assert f"{root}/submission:/app:ro" in argv
        assert (root / "submission/answer.FCStd").read_bytes() == b"fresh"
        assert not (root / "submission/scratch.txt").exists()
        kwargs["stdout"].write(b"private diagnostic")
        logs = root / "logs"
        if "/tests/test.sh" in argv:
            assert f"{tmp_path}/package/tests:/tests:ro" in argv
            assert f"{tmp_path}/package/tests/grader:/opt/grader:ro" in argv
            (root / "workspace/answer.FCStd").write_bytes(b"changed")
            reward(root)
        elif "/logs/answer.png" in argv:
            assert not any("grader" in a or "/tests" in a for a in argv)
            assert argv[argv.index("python") + 1 :][:2] == [
                "-I",
                "/opt/cadbench_preview.py",
            ]
            (logs / "answer.png").write_bytes(b"preview")
        else:
            assert argv[-3:] == ["python", "-I", "/opt/cadbench_parameters.py"]
            (logs / "verifier/parameters.json").write_text(
                '{"target":{"inconsistent":[]}}'
            )

    monkeypatch.setattr(trial, "solve", solve)
    monkeypatch.setattr(trial.subprocess, "run", docker)
    run = trial.run_trial(site, None, "part", root, development=True)
    assert run.result["task_results"][0]["score"] == 0.75
    assert run.result["provenance"]["build_sha256"] == "test-build"
    usage = run.usage["tasks"][0]
    assert usage["calls"][0]["input_tokens"] == 19
    assert usage["wall_seconds"] >= 0
    files = {a.path: a.content for a in run.artifacts}
    assert files["exports/answer.FCStd"] == b"fresh"
    assert files["previews/answer.png"] == b"preview"
    assert {
        "score/reward_details.json",
        "score/parameters.json",
        "solver-trace.jsonl",
        "manifest.json",
    } <= files.keys()
    assert all(b"private" not in v for v in files.values())
    assert not (root / "build").exists() and not (root / "candidate.tar").exists()


@pytest.mark.parametrize("unsafe", ["symlink", "fifo", "oversized", "missing"])
def test_unsafe_exports_are_missing_and_official_zero_counts(
    tmp_path, site, monkeypatch, unsafe
):
    work = stopped_solver(tmp_path)
    target = work / "answer.FCStd"
    if unsafe == "symlink":
        target.symlink_to(tmp_path / "package/tests/grader/ref.FCStd")
    if unsafe == "fifo":
        os.mkfifo(target)
    if unsafe == "oversized":
        with target.open("wb") as stream:
            stream.truncate(129 * 1024 * 1024)

    def docker(argv, **kwargs):
        assert "/tests/test.sh" in argv
        assert not (tmp_path / "submission/answer.FCStd").exists()
        reward(tmp_path, '{"reward":0.0}', '{"reason":"missing document"}')

    monkeypatch.setattr(trial.subprocess, "run", docker)
    run = trial.collect_trial(site, "part", tmp_path, {}, 0, development=True)
    assert run.outcome == "measured" and run.result["score"] == 0
    files = {a.path: a.content for a in run.artifacts}
    assert "exports/answer.FCStd" not in files
    entries = json.loads(files["manifest.json"])["files"]
    assert (
        next(e for e in entries if e["path"] == "exports/answer.FCStd")["status"]
        == "missing"
    )


@pytest.mark.parametrize(
    ("raw", "details"),
    [
        ('{"reward":0}', '{"reason":"scorer crashed"}'),
        ('{"reward":false}', "{}"),
        ('{"reward":1.5}', "{}"),
        ('{"reward":NaN}', "{}"),
        ("{}", "{}"),
        ("[]", "{}"),
        ('{"reward":0.5}', "[]"),
        ('{"reward":0.5}', "not JSON"),
    ],
)
def test_invalid_grades_are_inconclusive(tmp_path, site, monkeypatch, raw, details):
    stopped_solver(tmp_path)
    monkeypatch.setattr(
        trial.subprocess, "run", lambda *a, **kw: reward(tmp_path, raw, details)
    )
    run = trial.collect_trial(site, "part", tmp_path, {}, 0, development=True)
    assert run.outcome == "inconclusive" and run.result["score"] is None
    assert not any(a.path.startswith("score/") for a in run.artifacts)


def test_verifier_timeout_removes_container_without_disclosing_host_paths(
    tmp_path, site, monkeypatch
):
    stopped_solver(tmp_path)
    removed = []

    def docker(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(trial.subprocess, "run", docker)
    monkeypatch.setattr(
        trial, "_remove_container", lambda host, name: removed.append((host, name))
    )
    run = trial.collect_trial(site, "part", tmp_path, {}, 0, development=True)
    assert run.outcome == "inconclusive"
    assert str(tmp_path) not in run.result["reason"]
    assert len(removed) == 1 and removed[0][0] == site.docker_host


@pytest.mark.parametrize("development", [False, True])
def test_edit_documents_and_optional_diagnostic_failures(
    tmp_path, site, monkeypatch, development
):
    config = tmp_path / "package/task.toml"
    config.write_text(
        config.read_text().replace(
            "answer.FCStd", 'answer_base.FCStd","/app/answer_edit.FCStd'
        )
    )
    work = stopped_solver(tmp_path)
    for stage in ("base", "edit"):
        (work / f"answer_{stage}.FCStd").write_bytes(stage.encode())
    calls = []

    def docker(argv, **kwargs):
        calls.append(argv)
        if "/tests/test.sh" in argv:
            reward(tmp_path)
        elif "/logs/answer_base.png" in argv:
            (tmp_path / "logs/answer_base.png").write_bytes(b"preview")
        elif "/logs/answer_edit.png" in argv:
            (tmp_path / "logs/answer_edit.png").symlink_to(
                tmp_path / "package/tests/grader/ref.FCStd"
            )
        else:
            raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(trial.subprocess, "run", docker)
    run = trial.collect_trial(site, "part", tmp_path, {}, 0, development=development)
    assert run.result["score"] == 0.75
    if development:
        files = {a.path: a.content for a in run.artifacts}
        assert files["exports/answer_edit.FCStd"] == b"edit"
        assert files["previews/answer_base.png"] == b"preview"
        entries = json.loads(files["manifest.json"])["files"]
        missing = {e["path"] for e in entries if e["status"] == "missing"}
        assert {"previews/answer_edit.png", "score/parameters.json"} <= missing
    else:
        assert not run.artifacts and len(calls) == 1


@pytest.mark.parametrize("failure", ["timeout", "exit", "build"])
def test_unsuccessful_pi_skips_verifier_and_cleans_build(
    tmp_path, site, monkeypatch, failure
):
    root = tmp_path / "trial"

    async def solve(root, site, timeout, ticket):
        assert timeout == 10
        if failure == "timeout":
            raise TimeoutError
        return 1

    def build_failed(candidate, root, *_):
        (root / "build").mkdir()
        (root / "candidate.tar").touch()
        raise subprocess.CalledProcessError(1, ["build"])

    if failure == "build":
        monkeypatch.setattr(trial, "_build", build_failed)
    monkeypatch.setattr(trial, "solve", solve)
    monkeypatch.setattr(
        trial.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected verifier")
    )
    run = trial.run_trial(site, None, "part", root, development=True)
    assert run.outcome == "inconclusive" and run.result["score"] is None
    assert run.result["execution_status"] == (
        "timed_out" if failure == "timeout" else "failed"
    )
    assert not (root / "build").exists() and not (root / "candidate.tar").exists()


def test_grade_link_is_not_read_as_a_report(tmp_path, site, monkeypatch):
    stopped_solver(tmp_path)
    private = tmp_path / "private.json"
    private.write_text('{"reward":1.0,"note":"private"}')

    def docker(argv, **kwargs):
        reward(tmp_path)
        output = tmp_path / "logs/verifier/reward.json"
        output.unlink()
        output.symlink_to(private)

    monkeypatch.setattr(trial.subprocess, "run", docker)
    run = trial.collect_trial(site, "part", tmp_path, {}, 0, development=True)
    assert run.outcome == "inconclusive"
    assert all(b"private" not in a.content for a in run.artifacts)


def test_retry_restores_workspace_only_for_same_build_and_task(
    tmp_path, site, monkeypatch
):
    prior = tmp_path / "prior"
    retry = tmp_path / "retry"

    async def solve(root, site, timeout, ticket, *, previous_session=None):
        workspace = root / "workspace"
        if previous_session is None:
            (workspace / "draft.py").write_text("draft")
            (root / "pi-state").mkdir()
            (root / "pi-state/solver.jsonl").touch()
            raise TimeoutError
        assert previous_session == prior / "pi-state/solver.jsonl"
        assert (workspace / "draft.py").read_text() == "draft"
        stopped_solver(root)
        return 0

    monkeypatch.setattr(trial, "solve", solve)
    monkeypatch.setattr(trial.subprocess, "run", lambda *a, **kw: reward(retry))
    trial.run_trial(site, None, "part", prior, development=True)
    run = trial.run_trial(
        site, None, "part", retry, development=True, previous_root=prior
    )
    assert run.result["score"] == 0.75
    site.release.rows["part"]["ref"] = "changed"
    with pytest.raises(ValueError, match="Cannot resume"):
        trial.run_trial(
            site,
            None,
            "part",
            tmp_path / "mismatch",
            development=True,
            previous_root=prior,
        )
