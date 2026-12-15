"""Parse and validate what the model asks to do.

The model replies with one JSON object: {"thought": "...", "actions": [{"type": "click", "x": 500, "y": 300}, ...]}.
Coordinates are on a 0-1000 grid over the image the model saw. Models often wrap JSON in code fences, add
<think> blocks or leave trailing commas, so parsing is forgiving; validation is strict.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

POINTER_TYPES = {"click", "double_click", "right_click", "middle_click", "move", "drag", "scroll"}
ACTION_TYPES = POINTER_TYPES | {"type", "key", "wait", "zoom", "reset_zoom", "ask", "done"}
# Actions that end the batch: the next step needs a fresh look at the screen, or the run is over.
TERMINAL_TYPES = {"zoom", "reset_zoom", "ask", "done"}

MODIFIER_KEYS = {"ctrl", "alt", "shift", "win"}
NAMED_KEYS = MODIFIER_KEYS | {
    "enter", "tab", "esc", "backspace", "delete", "space", "up", "down", "left", "right", "home", "end",
    "pageup", "pagedown", "insert", "capslock", "printscreen", "menu",
} | {f"f{i}" for i in range(1, 13)}
KEY_ALIASES = {
    "control": "ctrl", "ctl": "ctrl", "cmd": "win", "command": "win", "super": "win", "meta": "win",
    "windows": "win", "option": "alt", "return": "enter", "escape": "esc", "del": "delete", "bksp": "backspace",
    "spacebar": "space", "pgup": "pageup", "pgdn": "pagedown", "page_up": "pageup", "page_down": "pagedown",
    "arrowup": "up", "arrowdown": "down", "arrowleft": "left", "arrowright": "right", "ins": "insert",
}
MAX_TEXT = 2000


class ParseError(ValueError):
    """The model's reply could not be turned into valid actions."""


@dataclass
class Action:
    type: str
    x: float | None = None
    y: float | None = None
    x2: float | None = None
    y2: float | None = None
    text: str | None = None
    keys: list[str] = field(default_factory=list)
    direction: str | None = None
    amount: int = 3
    seconds: float = 0.5
    sensitive: bool = False

    @property
    def is_pointer(self) -> bool:
        return self.type in POINTER_TYPES

    def describe(self) -> str:
        if self.type in ("click", "double_click", "right_click", "middle_click", "move"):
            return f"{self.type} at ({self.x:.0f}, {self.y:.0f})"
        if self.type == "drag":
            return f"drag ({self.x:.0f}, {self.y:.0f}) -> ({self.x2:.0f}, {self.y2:.0f})"
        if self.type == "scroll":
            return f"scroll {self.direction} x{self.amount} at ({self.x:.0f}, {self.y:.0f})"
        if self.type == "type":
            shown = self.text if len(self.text or "") <= 60 else (self.text or "")[:57] + "..."
            return f"type {shown!r}"
        if self.type == "key":
            return "press " + "+".join(self.keys)
        if self.type == "wait":
            return f"wait {self.seconds:g}s"
        if self.type == "zoom":
            return f"zoom into ({self.x:.0f}, {self.y:.0f})-({self.x2:.0f}, {self.y2:.0f})"
        if self.type in ("ask", "done"):
            return f"{self.type}: {self.text}"
        return self.type


@dataclass
class Reply:
    thought: str
    actions: list[Action]


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _balanced_objects(text: str):
    """Yield every top-level {...} span, respecting strings."""
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                yield text[start : i + 1]


def _loads(candidate: str) -> Any:
    try:
        return json.loads(candidate)
    except ValueError:
        return json.loads(_TRAILING_COMMA_RE.sub(r"\1", candidate))


def extract_json(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ParseError("empty reply")
    cleaned = _THINK_RE.sub("", text)
    # An unclosed <think> means the model ran out of tokens or never closed it. Its final answer, if any, comes last.
    unclosed = "<think>" in cleaned.lower()
    candidates = [m.group(1) for m in _FENCE_RE.finditer(cleaned)] + [cleaned]
    objects: list[dict[str, Any]] = []
    for chunk in candidates:
        for obj_text in _balanced_objects(chunk):
            try:
                obj = _loads(obj_text)
            except ValueError:
                continue
            if isinstance(obj, dict):
                objects.append(obj)
    if unclosed:
        objects.reverse()
    for wanted in (("actions",), ("type", "action")):
        for obj in objects:
            if any(k in obj for k in wanted):
                return obj
    raise ParseError("no JSON object with actions found in the reply")


def _num(obj: dict, key: str, required: bool = True) -> float | None:
    val = obj.get(key)
    if val is None:
        if required:
            raise ParseError(f"'{key}' is required")
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        raise ParseError(f"'{key}' must be a number")
    try:
        num = float(val)
    except ValueError as exc:
        raise ParseError(f"'{key}' must be a number") from exc
    if num != num or not -5 <= num <= 1005:  # NaN or off the 0-1000 grid
        raise ParseError(f"'{key}' must be between 0 and 1000, got {val}")
    return min(1000.0, max(0.0, num))


def normalize_key(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ParseError("empty key name")
    raw = name.strip()
    low = raw.lower().replace(" ", "")
    low = KEY_ALIASES.get(low, low)
    if low in NAMED_KEYS:
        return low
    if len(raw) == 1:
        return raw.lower() if raw.isalpha() else raw
    raise ParseError(f"unknown key {name!r}")


def _keys(obj: dict) -> list[str]:
    raw = obj.get("keys", obj.get("key"))
    if isinstance(raw, str):
        raw = [p for p in re.split(r"\s*\+\s*", raw) if p] if len(raw) > 1 else [raw]
    if not isinstance(raw, list) or not raw:
        raise ParseError("'keys' must be a non-empty list such as [\"ctrl\", \"s\"]")
    keys = [normalize_key(k) for k in raw]
    if len(keys) > 4:
        raise ParseError("at most 4 keys can be pressed together")
    non_mod = [k for k in keys if k not in MODIFIER_KEYS]
    if len(non_mod) > 1:
        raise ParseError("press one non-modifier key at a time, e.g. [\"ctrl\", \"shift\", \"t\"]")
    return keys


def validate_action(obj: Any) -> Action:
    if not isinstance(obj, dict):
        raise ParseError("each action must be a JSON object")
    kind = obj.get("type", obj.get("action"))
    if not isinstance(kind, str):
        raise ParseError("each action needs a 'type'")
    kind = kind.strip().lower().replace("-", "_").replace(" ", "_")
    kind = {"left_click": "click", "doubleclick": "double_click", "rightclick": "right_click",
            "keypress": "key", "hotkey": "key", "press": "key", "type_text": "type", "write": "type",
            "finish": "done", "finished": "done", "answer": "done", "sleep": "wait",
            "mouse_move": "move"}.get(kind, kind)
    if kind not in ACTION_TYPES:
        raise ParseError(f"unknown action type {kind!r}")
    sensitive = obj.get("sensitive") is True or str(obj.get("sensitive")).lower() == "true"
    act = Action(type=kind, sensitive=sensitive)

    if kind in ("click", "double_click", "right_click", "middle_click", "move"):
        act.x, act.y = _num(obj, "x"), _num(obj, "y")
    elif kind in ("drag", "zoom"):
        act.x, act.y, act.x2, act.y2 = _num(obj, "x"), _num(obj, "y"), _num(obj, "x2"), _num(obj, "y2")
        if kind == "zoom":
            if abs(act.x2 - act.x) < 20 or abs(act.y2 - act.y) < 20:
                raise ParseError("zoom area is too small; it must be at least 20 units each way")
            act.x, act.x2 = sorted((act.x, act.x2))
            act.y, act.y2 = sorted((act.y, act.y2))
    elif kind == "scroll":
        act.x = _num(obj, "x", required=False)
        act.y = _num(obj, "y", required=False)
        act.x = 500.0 if act.x is None else act.x
        act.y = 500.0 if act.y is None else act.y
        direction = str(obj.get("direction", "down")).lower()
        if direction not in ("up", "down", "left", "right"):
            raise ParseError("scroll direction must be up, down, left or right")
        act.direction = direction
        try:
            act.amount = int(obj.get("amount", 3))
        except (TypeError, ValueError) as exc:
            raise ParseError("scroll amount must be a whole number") from exc
        act.amount = max(1, min(25, act.amount))
    elif kind == "type":
        text = obj.get("text")
        if not isinstance(text, str) or text == "":
            raise ParseError("'type' needs non-empty 'text'")
        if len(text) > MAX_TEXT:
            raise ParseError(f"text is too long (max {MAX_TEXT} characters per action)")
        act.text = text
    elif kind == "key":
        act.keys = _keys(obj)
    elif kind == "wait":
        try:
            act.seconds = float(obj.get("seconds", 0.5))
        except (TypeError, ValueError) as exc:
            raise ParseError("wait seconds must be a number") from exc
        act.seconds = max(0.0, min(10.0, act.seconds))
    elif kind in ("ask", "done"):
        text = obj.get("text", obj.get("message", obj.get("summary", "")))
        act.text = str(text).strip() if text is not None else ""
        if kind == "ask" and not act.text:
            raise ParseError("'ask' needs a question in 'text'")
    return act


def parse_reply(text: str, max_actions: int = 5) -> Reply:
    obj = extract_json(text)
    if "actions" in obj:
        raw_actions = obj["actions"]
    else:  # a single action object
        raw_actions = [obj]
    if isinstance(raw_actions, dict):
        raw_actions = [raw_actions]
    if not isinstance(raw_actions, list) or not raw_actions:
        raise ParseError("'actions' must be a non-empty list")
    actions = [validate_action(a) for a in raw_actions[:max_actions]]
    # Nothing after a terminal action runs.
    for i, a in enumerate(actions):
        if a.type in TERMINAL_TYPES:
            actions = actions[: i + 1]
            break
    thought = obj.get("thought") or obj.get("reasoning") or ""
    return Reply(thought=str(thought).strip()[:500], actions=actions)
