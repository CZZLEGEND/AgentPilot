"""Exercise the FreeCAD Pi runtime with local drawings and a loopback provider."""

import asyncio
import base64
import io
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from rsi_arena.benchmarks.cadbench import solver
from rsi_arena.benchmarks.harbor_runtime.trial_files import TrialFileBoundaryError


@pytest.fixture
def site(tmp_path):
    (tmp_path / "passwd").touch()
    return SimpleNamespace(
        docker_host="unix:///test",
        image="freecad-test",
        model={"id": "vision"},
        provider="test",
        effort="low",
        api_base="https://example.invalid/v1",
        credential="host-only-test-key",
    )


@pytest.mark.parametrize("migrated", [False, True])
def test_cad_retry_loads_latest_pi_session(tmp_path, site, monkeypatch, migrated):
    prior = tmp_path / "previous"
    old = prior / "pi-state/solver.jsonl"
    current = prior / "pi-state" / solver.SESSION_FILE
    current.parent.mkdir(parents=True)
    old.write_bytes(b'{"id":"old"}\n')
    if migrated:
        current.write_bytes(b'{"id":"current"}\n')
    previous = solver.saved_session(prior)
    assert previous == (current if migrated else old)

    async def invoke(root, site, timeout, ticket, **kwargs):
        assert (
            root / "pi-state" / solver.SESSION_FILE
        ).read_bytes() == previous.read_bytes()
        assert "Continue" in kwargs["prompt"]
        return 0

    monkeypatch.setattr(solver, "invoke_pi", invoke)
    assert (
        asyncio.run(solver.solve(tmp_path, site, 5, None, previous_session=previous))
        == 0
    )


def test_cad_retry_does_not_follow_session_links(tmp_path, site):
    prior = tmp_path / "previous"
    state = prior / "pi-state"
    state.mkdir(parents=True)
    (state / "sessions").symlink_to(tmp_path / "outside")
    target = tmp_path / "outside/--app--/solver.jsonl"
    target.parent.mkdir(parents=True)
    target.touch()
    with pytest.raises(TrialFileBoundaryError):
        asyncio.run(
            solver.solve(
                tmp_path, site, 5, None, previous_session=solver.saved_session(prior)
            )
        )


def test_cad_pi_downsizes_only_the_provider_copy(tmp_path, site, monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    (tmp_path / "build").mkdir()
    (tmp_path / "workspace").mkdir()
    drawing = tmp_path / "workspace/part.png"
    source = Image.new("RGBA", (1600, 800))
    source.paste("black", (0, 0, 800, 800))
    source.save(drawing)
    original = drawing.read_bytes()
    inline = "data:image/png;base64," + base64.b64encode(original).decode("ascii")
    text = {"type": "text", "text": "Read the drawing."}
    calls = []

    async def upstream(request):
        assert request.headers["Authorization"] == "Bearer " + site.credential
        calls.append(await request.json())
        return web.json_response({"ok": True})

    async def launch(*args, env, stdout, stderr):
        assert "--network=none" in args and "--memory=4g" in args
        assert "QT_QPA_PLATFORM=offscreen" in args
        assert (
            args[args.index("--session") + 1]
            == "/pi-state/sessions/--app--/solver.jsonl"
        )
        assert args[-1] == solver.PROMPT
        assert site.credential not in env.values() and site.credential not in args
        assert site.credential not in (tmp_path / "pi-state/models.json").read_text()
        assert all(":/tests" not in arg for arg in args)
        route = "http://localhost" + env["RSI_PI_ROUTE_PREFIX"] + "/chat/completions"
        headers = {"Authorization": "Bearer " + env["ARENA_PI_ROUTE_KEY"]}
        fd = os.open(tmp_path / "relay", os.O_DIRECTORY)
        try:
            sock = Path(env["RSI_PI_PROVIDER_SOCKET"]).name
            connector = aiohttp.UnixConnector(path=f"/proc/self/fd/{fd}/{sock}")
            async with aiohttp.ClientSession(connector=connector) as client:
                for url, status in [(inline, 200), ("data:image/png;base64,AAAA", 400)]:
                    part = {
                        "type": "image_url",
                        "image_url": {"url": url, "detail": "high"},
                    }
                    body = {
                        "model": "vision",
                        "messages": [{"role": "user", "content": [text, part]}],
                    }
                    async with client.post(
                        route, headers=headers, json=body
                    ) as response:
                        assert response.status == status
        finally:
            os.close(fd)

        async def wait():
            return 0

        return SimpleNamespace(returncode=0, wait=wait)

    async def exercise():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", upstream)
        async with TestServer(app) as server:
            site.api_base = str(server.make_url("/v1"))
            assert await solver.solve(tmp_path, site, 5, None) == 0

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    asyncio.run(exercise())
    assert drawing.read_bytes() == original
    assert len(calls) == 1
    message, part = calls[0]["messages"][0]["content"]
    assert message == text and part["image_url"]["detail"] == "high"
    prefix, encoded = part["image_url"]["url"].split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as jpeg:
        assert jpeg.format == "JPEG" and jpeg.size == (960, 480)
        assert jpeg.getpixel((10, 10)) == (0, 0, 0)
        assert jpeg.getpixel((950, 10)) == (255, 255, 255)
