from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from PIL import Image, ImageDraw

from sidglide.config import SPEEDS, Endpoint, Settings
from sidglide.inputs import AgentInputFlag, RecordingBackend
from sidglide.llm import ChatClient

NV = Endpoint("nvidia", "https://nv.test/v1", "nvidia/nemotron-test", "nvapi-TESTKEY0123456789abcdef")
LOCAL = Endpoint("local", "http://127.0.0.1:8080/v1", "local-model", None)
GEMINI = Endpoint("gemini", "https://gem.test/v1beta/openai", "gemini-test", "AIzaTESTKEY0123456789abcdefghijklmnopq",
                  reasoning_effort="low", min_tokens=4096)


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def sleep(self, dt: float) -> None:
        self.now += max(0.0, dt)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def screen_image(version: int, size=(1920, 1080)) -> Image.Image:
    """A distinct picture for each screen 'version' so change detection sees a difference."""
    img = Image.new("RGB", size, (240, 240, 240))
    d = ImageDraw.Draw(img)
    shade = (version * 53) % 200
    d.rectangle([100, 100, 100 + 300 + (version % 5) * 200, 600], fill=(shade, 255 - shade, 120))
    d.text((120, 120), f"screen {version}", fill=(0, 0, 0))
    return img


class FakeScreen:
    """Screen whose picture changes whenever `bump()` is called (wired to the backend's input events)."""

    def __init__(self, size=(1920, 1080), static: bool = False):
        self.size = size
        self.version = 0
        self.static = static
        self.grabs = 0

    def bump(self, *_):
        if not self.static:
            self.version += 1

    def grab(self) -> Image.Image:
        self.grabs += 1
        return screen_image(self.version, self.size)


@dataclass
class FakeUI:
    confirms: deque = field(default_factory=deque)  # answers to confirm(): True/False
    answers: deque = field(default_factory=deque)  # answers to ask()
    guidance: deque = field(default_factory=deque)  # list[str] batches returned per drain
    takeover_choice: str = "resume"
    log: list[str] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)

    def info(self, msg: str) -> None:
        self.log.append(msg)

    def confirm(self, prompt: str) -> bool:
        self.prompts.append(prompt)
        return self.confirms.popleft() if self.confirms else False

    def ask(self, question: str):
        self.prompts.append(question)
        return self.answers.popleft() if self.answers else None

    def drain_guidance(self) -> list[str]:
        return list(self.guidance.popleft()) if self.guidance else []

    def wait_after_takeover(self) -> str:
        self.prompts.append("takeover")
        return self.takeover_choice


def chat_response(content: str, model: str = "nvidia/nemotron-test") -> dict[str, Any]:
    return {
        "id": "x", "object": "chat.completion", "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def reply(*actions: dict, thought: str = "doing it") -> str:
    return json.dumps({"thought": thought, "actions": list(actions)})


class ScriptedServer:
    """httpx MockTransport that answers chat calls from a script and records every request."""

    def __init__(
        self, script: list[Any] | None = None, default: Callable[[httpx.Request], httpx.Response] | None = None
    ):
        self.script = deque(script or [])
        self.default = default
        self.requests: list[httpx.Request] = []

    def bodies(self) -> list[dict]:
        return [json.loads(r.content) for r in self.requests if r.url.path.endswith("/chat/completions")]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if not self.script:
            if self.default:
                return self.default(request)
            return httpx.Response(200, json=chat_response(reply({"type": "done", "text": "finished"})))
        item = self.script.popleft()
        if isinstance(item, Exception):
            raise item
        if isinstance(item, httpx.Response):
            return item
        if callable(item):
            return item(request)
        if isinstance(item, dict):
            return httpx.Response(200, json=item)
        return httpx.Response(200, json=chat_response(str(item)))

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


def make_client(server: ScriptedServer, endpoints=(NV,), clock: FakeClock | None = None, **kw) -> ChatClient:
    clock = clock or FakeClock()
    return ChatClient(list(endpoints), transport=server.transport(), sleep=clock.sleep, clock=clock, **kw)


def make_settings(**kw) -> Settings:
    base = Settings(endpoints=(NV,), speed=SPEEDS["fast"], max_steps=10)
    return base.with_overrides(**kw)


@pytest.fixture
def rig(clock):
    """A ready-made agent rig: fake screen wired to a recording backend, fake UI and clock."""
    from sidglide.agent import Agent
    from sidglide.control import ControlState

    class Rig:
        def __init__(self):
            self.clock = clock
            self.screen = FakeScreen()
            self.backend = RecordingBackend(size=self.screen.size, flag=AgentInputFlag(clock=clock),
                                            on_event=self.screen.bump)
            self.ui = FakeUI()
            self.state = ControlState()

        def agent(self, script, settings=None, endpoints=(NV,), **kw):
            self.server = script if isinstance(script, ScriptedServer) else ScriptedServer(script)
            self.client = make_client(self.server, endpoints=endpoints, clock=clock)
            return Agent(self.client, self.screen, self.backend, settings or make_settings(), self.ui,
                         state=self.state, sleep=clock.sleep, clock=clock, **kw)

    return Rig()
