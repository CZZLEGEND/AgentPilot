"""Load the pinned CAD Bench split and verify each Harbor task before use."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from rsi_arena.manifests import resolve_held_out_task_ids_for_evaluator

ROSTER_SHA256 = "9d4557e00ef49a8c48683ec009b7b1e8133d6c662da072db00b661cb360f7cc8"


def _verify_task(path, expected):
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Invalid CAD task directory: {path.name}")
    digest = hashlib.sha256()
    for f in sorted(path.rglob("*")):
        if f.is_dir() and not f.is_symlink():
            continue
        if f.is_symlink() or not f.is_file():
            raise ValueError(f"Unexpected entry in CAD task package: {f.name}")
        with f.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        digest.update(f"{f.relative_to(path).as_posix()}\0{checksum}\n".encode())
    if digest.hexdigest() != expected:
        raise ValueError(f"CAD task package digest mismatch for {path.name}")


class CADRelease:
    def __init__(self, directory, plan):
        self.directory = Path(directory)
        data = (self.directory.parent / "roster.json").read_bytes()
        self.roster_digest = hashlib.sha256(data).hexdigest()
        if self.roster_digest != ROSTER_SHA256:
            raise ValueError("CAD roster differs from the pinned v3 split")
        roster = json.loads(data)
        self.rows = {row["id"]: row for row in roster["tasks"]}
        development = tuple(
            i for i, v in self.rows.items() if v["split"] == "development"
        )
        if (
            plan.source_reference != roster["revision"]
            or plan.development_task_ids != development
            or dict(plan.dataset_boundary.development_set.task_clusters)
            != {i: self.rows[i]["kind"] for i in development}
        ):
            raise ValueError(
                "CAD release or development roster differs from the frozen plan"
            )
        self.held_out = resolve_held_out_task_ids_for_evaluator(
            plan.dataset_boundary.held_out_set,
            [i for i, v in self.rows.items() if v["split"] == "held_out"],
        )
        self.directory.mkdir(parents=True, exist_ok=True)

    def task(self, task_id):
        if task_id not in self.rows:
            raise ValueError("Unknown CAD task")
        expected = self.rows[task_id]["ref"]
        path = self.directory / task_id
        if not path.exists() and not path.is_symlink():
            with tempfile.TemporaryDirectory(dir=self.directory) as tmp:
                subprocess.run(
                    [
                        "harbor",
                        "download",
                        f"gnucleus-ai/{task_id}@sha256:{expected}",
                        "-o",
                        tmp,
                    ],
                    check=True,
                )
                downloaded = Path(tmp) / task_id
                _verify_task(downloaded, expected)
                try:
                    os.rename(downloaded, path)
                    return path
                except OSError:
                    if not path.is_dir():
                        raise
        _verify_task(path, expected)
        return path
