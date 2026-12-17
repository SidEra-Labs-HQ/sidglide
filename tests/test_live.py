"""Optional tests against a real model. They are skipped unless a key or local server is configured.

    NVIDIA:  set NVIDIA_API_KEY (free at build.nvidia.com), then: pytest -m live
    Gemini:  set GEMINI_API_KEY (free at aistudio.google.com), then: pytest -m live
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
    pytest.param("gemini", marks=pytest.mark.skipif(
        not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")), reason="GEMINI_API_KEY not set")),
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


class ScenarioScreen:
    """A small fake app window drawn from a list of labelled boxes. Clicks inside a box are remembered."""

    def __init__(self, title: str, boxes: dict[str, tuple[int, int, int, int]], note: str = ""):
        self.title, self.boxes, self.note = title, boxes, note
        self.hits: list[str] = []

    def grab(self):
        img = Image.new("RGB", (1280, 720), (250, 250, 250))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 1280, 40], fill=(40, 40, 60))
        d.text((12, 12), self.title, fill=(255, 255, 255))
        if self.note:
            d.text((80, 90), self.note, fill=(0, 0, 0))
        for label, (x1, y1, x2, y2) in self.boxes.items():
            d.rectangle([x1, y1, x2, y2], fill=(255, 255, 255), outline=(60, 60, 60), width=3)
            d.text((x1 + 10, (y1 + y2) // 2 - 5), label, fill=(0, 0, 0))
        return img

    def click(self, x, y):
        for label, (x1, y1, x2, y2) in self.boxes.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.hits.append(label)


SCENARIOS = {
    "search-and-enter": (
        ScenarioScreen("Browser", {"Search the web": (300, 300, 980, 360)}),
        "Search for weather: click the search box, type weather and press Enter, then finish.",
        {"click": "Search the web", "type": "weather", "enter": True},
    ),
    "tick-checkbox": (
        ScenarioScreen("Sign up", {"[ ]  I agree to the rules": (100, 400, 520, 450), "Cancel": (900, 600, 1060, 660)},
                       note="Please read the rules."),
        "Tick the 'I agree to the rules' checkbox, then finish. Don't press Cancel.",
        {"click": "[ ]  I agree to the rules"},
    ),
    "open-file-menu": (
        ScenarioScreen("Editor", {"File": (10, 50, 90, 90), "Edit": (100, 50, 180, 90), "View": (190, 50, 270, 90)}),
        "Open the File menu, then finish.",
        {"click": "File"},
    ),
    "save-shortcut": (
        ScenarioScreen("Notes - unsaved", {}, note="Shopping list: milk, eggs"),
        "Save this note with the keyboard shortcut, then finish.",
        {"keys": {"ctrl", "s"}},
    ),
}


@pytest.mark.parametrize("scenario", list(SCENARIOS))
@pytest.mark.parametrize("provider", PROVIDERS)
def test_live_scenarios(provider, scenario):
    """Several different prompts against fake screens, to check the model reacts sensibly to each."""
    screen, task, want = SCENARIOS[scenario]
    screen.hits = []
    eps = _endpoints(provider)
    backend = RecordingBackend(size=(1280, 720))
    backend.on_event = lambda e: screen.click(e[1], e[2]) if e[0] == "click" else None
    settings = Settings(endpoints=tuple(eps), speed=SPEEDS["fast"], max_steps=4)
    with ChatClient(eps, timeout=120, max_retries=2) as client:
        result = Agent(client, screen, backend, settings, FakeUI(), state=ControlState()).run(task)
    if result.status == "error" and "can't read images" in result.summary:
        pytest.skip("this endpoint's model has no image input (for llama.cpp, add --mmproj)")
    events = backend.events
    detail = f"status={result.status} summary={result.summary} events={events}"
    if "click" in want:
        assert want["click"] in screen.hits, detail
    typed = "".join(e[1] for e in events if e[0] == "type")
    keys = [{k.lower() for k in e[1]} for e in events if e[0] == "key"]
    if "type" in want:
        assert want["type"] in typed.lower(), detail
    if want.get("enter"):
        assert typed.endswith("\n") or any(k & {"enter", "return"} for k in keys), detail
    if "keys" in want:
        assert any(want["keys"] <= k for k in keys), detail
