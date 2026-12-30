"""Run native Pi with FreeCAD and only the task's public inputs."""

import base64
import io
from functools import lru_cache
from pathlib import Path

from rsi_arena.benchmarks.harbor_runtime.native_pi import (
    SESSION_FILE,
    invoke_pi,
    prepare_session,
)
from rsi_arena.benchmarks.harbor_runtime.pi_checkout import _docker, _mount
from rsi_arena.benchmarks.harbor_runtime.trial_files import read_bounded_trial_file

PROMPT = (
    "Complete the CAD task in /app/instruction.md. Read any supplied engineering drawing "
    "from /app. Use the installed FreeCAD 1.1 Python modules to create and execute "
    "/app/answer.py and save the native documents specified in the brief. The command "
    "/opt/conda/bin/python can import FreeCAD, Part and Sketcher headlessly. "
    "Reopen your saved documents and check the finished solids before reporting completion."
)


def jpeg_for_provider(url: str) -> str:
    """Keep the original drawing in the workspace and downsize the model copy."""
    from PIL import Image

    prefix, _, encoded = url.partition(",")
    if not prefix.startswith("data:image/") or not prefix.endswith(";base64"):
        raise ValueError("Expected an inline image")
    data = base64.b64decode(encoded, validate=True)
    try:
        with Image.open(
            io.BytesIO(data), formats=("PNG", "JPEG", "WEBP", "GIF")
        ) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError("Image is too large")
            image.thumbnail((960, 960), Image.Resampling.LANCZOS)
            rgba = image.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, "white")
            canvas.paste(rgba, mask=rgba.getchannel("A"))
            buf = io.BytesIO()
            canvas.save(buf, format="JPEG", quality=86, optimize=True)
    except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("Invalid image") from exc
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def saved_session(root: Path) -> Path:
    """Pi migrates old top-level session files under sessions/ on startup."""
    state = root / "pi-state"
    current = state / SESSION_FILE
    return current if current.is_file() else state / "solver.jsonl"


def _read_session(path: Path) -> bytes:
    # Never follow a solver-created symlink in pi-state on the host.
    for relative in (Path("pi-state") / SESSION_FILE, Path("pi-state/solver.jsonl")):
        if path.match(str(relative)):
            trial = path.parents[len(relative.parts) - 1]
            return read_bounded_trial_file(
                trial, str(relative), maximum=128 * 1024 * 1024
            )
    raise ValueError("Unrecognized Pi session location")


def runtime_args(host, passwd: Path) -> list[str]:
    return [
        *_docker(host, cpus=2),
        "--memory=4g",
        *_mount(passwd, "/etc/passwd"),
        "-e",
        "QT_QPA_PLATFORM=offscreen",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        "OMP_NUM_THREADS=1",
    ]


async def solve(root, site, timeout, ticket, *, previous_session=None):
    session = prepare_session(root, site)
    prompt = PROMPT
    if previous_session is not None:
        session.write_bytes(_read_session(previous_session))
        prompt = (
            "Continue the interrupted CAD task in /app/instruction.md using your "
            "restored workspace and session. Finish the requested submission."
        )
    return await invoke_pi(
        root,
        site,
        timeout,
        ticket,
        prompt=prompt,
        trace=root / "solver-trace.jsonl",
        stderr=root / "solver-stderr.log",
        docker_args=runtime_args(site.docker_host, root / "passwd"),
        encode_image=lru_cache(maxsize=4)(jpeg_for_provider),
    )
