import json

import httpx
import pytest

from conftest import ScriptedServer, chat_response, reply, screen_image
from sidglide import __version__, cli
from sidglide.llm import ChatClient

KEY = "nvapi-clitestkey0123456789abcdefgh"


@pytest.fixture
def env(monkeypatch):
    for name in ("NVIDIA_API_KEY", "SIDGLIDE_LOCAL_BASE_URL", "SIDGLIDE_PROVIDER", "SIDGLIDE_MODEL",
                 "SIDGLIDE_LOCAL_MODEL", "SIDGLIDE_SPEED", "SIDGLIDE_MAX_STEPS", "GEMINI_API_KEY", "GOOGLE_API_KEY",
                 "SIDGLIDE_GEMINI_MODEL", "SIDGLIDE_GEMINI_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def server(env):
    srv = ScriptedServer()

    def factory(endpoints, **kw):
        kw.pop("transport", None)
        return ChatClient(endpoints, transport=srv.transport(), **kw)

    env.setattr(cli, "ChatClient", factory)
    return srv


class StaticScreen:
    def grab(self):
        return screen_image(0, (1280, 720))


def test_help_and_version(capsys):
    assert cli.main([]) == 0
    assert "run" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert __version__ in capsys.readouterr().out


def test_missing_key_is_a_setup_error(env, capsys):
    assert cli.main(["check"]) == cli.EXIT_CONFIG
    err = capsys.readouterr().err
    assert "NVIDIA_API_KEY" in err and "build.nvidia.com" in err


def test_check_reports_without_showing_key(server, env, capsys):
    env.setenv("NVIDIA_API_KEY", KEY)
    server.script.append("ready")
    assert cli.main(["check"]) == 0
    out = capsys.readouterr().out
    assert "key set" in out and "ready" in out and KEY not in out


def test_check_failure(server, env, capsys):
    env.setenv("NVIDIA_API_KEY", KEY)
    server.default = lambda r: httpx.Response(401, json={"detail": "Unauthorized"})
    assert cli.main(["check"]) == cli.EXIT_FAIL
    assert "FAILED" in capsys.readouterr().out


def test_models_filters_to_nemotron_and_vision(server, env, capsys):
    env.setenv("NVIDIA_API_KEY", KEY)
    server.script.append(httpx.Response(200, json={"data": [
        {"id": "nvidia/nemotron-nano-12b-v2-vl"}, {"id": "meta/llama-3.1-8b-instruct"},
        {"id": "x/some-vision-model"}]}))
    assert cli.main(["models"]) == 0
    out = capsys.readouterr().out
    assert "nemotron-nano-12b-v2-vl" in out and "some-vision-model" in out and "llama-3.1-8b" not in out


def test_model_flag_overrides(server, env, capsys, monkeypatch):
    env.setenv("NVIDIA_API_KEY", KEY)
    monkeypatch.setattr("sidglide.screen.PILScreenSource", StaticScreen)
    server.script.append(reply({"type": "done", "text": "ok"}))
    assert cli.main(["run", "--dry-run", "--start-delay", "0", "--model", "nvidia/custom-vl", "say hi"]) == 0
    assert server.bodies()[0]["model"] == "nvidia/custom-vl"


def test_gemini_provider_and_model_flag(server, env, capsys, monkeypatch):
    env.setenv("GEMINI_API_KEY", "AIzaSyclitestkey0123456789abcdefghijk")
    monkeypatch.setattr("sidglide.screen.PILScreenSource", StaticScreen)
    server.script.append(reply({"type": "done", "text": "ok"}))
    assert cli.main(["run", "--provider", "gemini", "--dry-run", "--start-delay", "0",
                     "--model", "gemini-custom", "say hi"]) == 0
    body = server.bodies()[0]
    assert body["model"] == "gemini-custom" and body["reasoning_effort"] == "low"
    assert "gemini (gemini-custom)" in capsys.readouterr().out


def test_check_with_gemini_provider(server, env, capsys):
    env.setenv("NVIDIA_API_KEY", KEY)
    env.setenv("GEMINI_API_KEY", "AIzaSyclitestkey0123456789abcdefghijk")
    server.script.append("OK")
    assert cli.main(["check", "--provider", "gemini"]) == 0
    out = capsys.readouterr().out
    assert "gemini" in out and "nvidia" not in out.lower().replace("nvidia_api_key", "")
    assert "AIzaSyclitestkey" not in out


def test_dry_run_records_but_sends_nothing(server, env, capsys, monkeypatch, tmp_path):
    env.setenv("NVIDIA_API_KEY", KEY)
    monkeypatch.setattr("sidglide.screen.PILScreenSource", StaticScreen)
    server.script.extend([
        reply({"type": "click", "x": 500, "y": 500}, thought="Click the middle"),
        reply({"type": "done", "text": "Clicked it"}),
    ])
    log = tmp_path / "run.jsonl"
    code = cli.main(["run", "--dry-run", "--start-delay", "0", "--speed", "fast", "--log", str(log),
                     "click", "the", "middle"])
    out = capsys.readouterr().out
    assert code == 0
    assert "DRY RUN" in out and "1 input events were recorded" in out
    assert "would click at (500, 500)" in out
    assert "PLANNED: Dry run: the first step would be: click at (500, 500). Nothing was clicked or typed." in out
    assert len(server.bodies()) == 1  # stopped after the first planned step
    events = [json.loads(line)["event"] for line in log.read_text("utf-8").splitlines()]
    assert events[0] == "start" and events[-1] == "end"
    assert server.bodies()[0]["messages"][1]["content"][0]["text"].startswith("Task: click the middle")


def test_run_failure_exit_code(server, env, capsys, monkeypatch):
    env.setenv("NVIDIA_API_KEY", KEY)
    monkeypatch.setattr("sidglide.screen.PILScreenSource", StaticScreen)
    server.default = lambda r: httpx.Response(200, json=chat_response("not json at all"))
    assert cli.main(["run", "--dry-run", "--start-delay", "0", "x"]) == cli.EXIT_FAIL
    assert "ERROR" in capsys.readouterr().out


def test_run_without_task_and_no_input(server, env, capsys, monkeypatch):
    env.setenv("NVIDIA_API_KEY", KEY)
    monkeypatch.setattr("sidglide.screen.PILScreenSource", StaticScreen)
    assert cli.main(["run", "--dry-run", "--start-delay", "0"]) == cli.EXIT_FAIL
    assert "No task given" in capsys.readouterr().out


def test_bad_flag_values(env, capsys):
    env.setenv("NVIDIA_API_KEY", KEY)
    with pytest.raises(SystemExit):
        cli.main(["run", "--speed", "warp", "x"])
    assert cli.main(["run", "--max-steps", "0", "--dry-run", "x"]) == cli.EXIT_CONFIG


def test_shot_saves_jpeg(env, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("sidglide.screen.PILScreenSource", StaticScreen)
    out = tmp_path / "shot.jpg"
    assert cli.main(["shot", str(out), "--grid"]) == 0
    assert out.read_bytes()[:2] == b"\xff\xd8"
    assert "1280x720" in capsys.readouterr().out
