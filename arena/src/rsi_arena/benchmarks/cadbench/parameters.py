"""Extract individual parameter findings with the same v2 checker as the official score."""

import json
import shutil
import tempfile
from pathlib import Path

from freecad_validator.consistency.checker import ConsistencyChecker


def report():
    grader = Path("/opt/grader")
    spec = json.loads((grader / "spec.json").read_bytes())
    if (grader / "reference_base.FCStd").is_file():
        base = {
            "description": spec.get("base_description", ""),
            "key_parameters": spec.get("base_key_parameters", ""),
            "conditions": "",
        }
        if "base_geometry_bindings" in spec:
            base["geometry_bindings"] = spec["base_geometry_bindings"]
        target = {
            k: spec.get(k, "") for k in ("description", "key_parameters", "conditions")
        }
        target.update(
            {
                k: spec[k]
                for k in ("geometry_bindings", "custom_geometry_bindings")
                if k in spec
            }
        )
        cases = {
            "base": (base, "answer_base.FCStd"),
            "target": (target, "answer_edit.FCStd"),
        }
    else:
        cases = {"target": (spec, "answer.FCStd")}
    checker = ConsistencyChecker(use_geometry_bindings=True)
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "spec.json"
        if (grader / "param_check.py").is_file():
            shutil.copyfile(grader / "param_check.py", path.with_name("param_check.py"))
        for stage, (description, name) in cases.items():
            if not (Path("/app") / name).is_file():
                continue
            path.write_text(json.dumps(description))
            result = checker.check(path, Path("/app") / name)
            out[stage] = {
                k: [p.model_dump(mode="json") for p in getattr(result, k)]
                for k in ("consistent", "inconsistent", "not_found")
            }
            if result.error:
                out[stage]["error"] = result.error
    Path("/logs/verifier/parameters.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    report()
