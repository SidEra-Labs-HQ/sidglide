"""Optional tests against a real model. They are skipped unless a key or local server is configured.

    NVIDIA:  set NVIDIA_API_KEY (free at build.nvidia.com), then: pytest -m live
    Local:   set SIDGLIDE_LOCAL_BASE_URL (and SIDGLIDE_LOCAL_MODEL), then: pytest -m live

They never touch your real mouse or keyboard: the agent drives a fake screen.
"""

from __future__ import annotations

import os

import pytest
from PIL import Image, ImageDraw

from sidglide.actions import parse_reply
from sidglide.agent import Agent
from sidglide.config import SPEEDS, Settings, build_endpoints
from sidglide.control import ControlState
from sidglide.inputs import RecordingBackend
from sidglide.llm import ChatClient
from sidglide.prompts import system_prompt

pytestmark = pytest.mark.live


def _endpoints(provider: str):
    try:
        return build_endpoints(os.environ, provider)
    except Exception:
        return None


PROVIDERS = [
    pytest.param("nvidia", marks=pytest.mark.skipif(not os.environ.get("NVIDIA_API_KEY"),
                                                    reason="NVIDIA_API_KEY not set")),
    pytest.param("local", marks=pytest.mark.skipif(not os.environ.get("SIDGLIDE_LOCAL_BASE_URL"),
                                                   reason="SIDGLIDE_LOCAL_BASE_URL not set")),
]


class ButtonScreen:
    """A plain window with one big OK button on the right. Clicking it shows 'Saved'."""

    def __init__(self):
        self.clicked = False

    def grab(self):
        img = Image.new("RGB", (1280, 720), (245, 245, 245))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 1280, 40], fill=(40, 40, 60))
        d.text((12, 12), "Settings - Notes app", fill=(255, 255, 255))
        d.text((80, 120), "Do you want to save your changes?", fill=(0, 0, 0))
        d.rectangle([900, 500, 1180, 600], fill=(30, 110, 220), outline=(0, 0, 0), width=3)
        d.text((1020, 540), "OK", fill=(255, 255, 255))
        if self.clicked:
            d.text((80, 200), "Saved", fill=(0, 120, 0))
        return img


class FakeUI:
    def info(self, msg):
        print(msg)

    def confirm(self, prompt):
        return False

    def ask(self, q):
        return None

    def drain_guidance(self):
        return []

    def wait_after_takeover(self):
        return "stop"


@pytest.mark.parametrize("provider", PROVIDERS)
def test_live_text_reply_parses(provider):
    eps = _endpoints(provider)
    with ChatClient(eps, timeout=60, max_retries=2) as client:
        res = client.chat([
            {"role": "system", "content": system_prompt(3, False)},
            {"role": "user", "content": "Task: press Ctrl+S to save. There is no screenshot this time; "
                                        "reply with the key action."},
        ], max_tokens=300)
    reply = parse_reply(res.text)
    assert reply.actions, res.text


@pytest.mark.parametrize("provider", PROVIDERS)
def test_live_agent_clicks_the_button(provider):
    eps = _endpoints(provider)
    screen = ButtonScreen()
    backend = RecordingBackend(size=(1280, 720))

    def on_event(event):
        if event[0] == "click" and 900 <= event[1] <= 1180 and 500 <= event[2] <= 600:
            screen.clicked = True

    backend.on_event = on_event
    settings = Settings(endpoints=tuple(eps), speed=SPEEDS["default"], max_steps=4)
    with ChatClient(eps, timeout=90, max_retries=2) as client:
        result = Agent(client, screen, backend, settings, FakeUI(), state=ControlState()).run(
            "Click the blue OK button, then finish."
        )
    if result.status == "error" and "can't read images" in result.summary:
        pytest.skip("this endpoint's model has no image input (for llama.cpp, add --mmproj)")
    clicks = [e for e in backend.events if e[0] == "click"]
    assert clicks, f"no click made; status={result.status} summary={result.summary}"
    assert screen.clicked, f"clicked {clicks}, not the OK button (900-1180, 500-600)"
