"""Mouse and keyboard control.

- WindowsBackend uses built-in Windows calls through ctypes: nothing extra to install.
- PyAutoGUIBackend is the fallback for macOS and Linux (pip install "sidglide[desktop]").
- RecordingBackend only records what it would do. Used for --dry-run and tests.

Every backend tells the shared AgentInputFlag when it is acting, so the stop/takeover monitor can tell the agent's
own mouse moves and key presses apart from yours.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol


class AgentInputFlag:
    """Set while the agent is sending input (plus a short grace period), so the monitor ignores it."""

    def __init__(self, grace: float = 0.15, clock: Callable[[], float] = time.monotonic):
        self._lock = threading.Lock()
        self._depth = 0
        self._until = 0.0
        self.grace = grace
        self._clock = clock
        self.expected_pos: tuple[int, int] | None = None

    def __enter__(self):
        with self._lock:
            self._depth += 1
        return self

    def __exit__(self, *exc):
        with self._lock:
            self._depth -= 1
            self._until = self._clock() + self.grace

    def active(self) -> bool:
        with self._lock:
            return self._depth > 0 or self._clock() < self._until


class InputBackend(Protocol):
    flag: AgentInputFlag

    def screen_size(self) -> tuple[int, int]: ...
    def cursor_pos(self) -> tuple[int, int]: ...
    def move(self, x: int, y: int, duration: float = 0.0) -> None: ...
    def click(self, x: int, y: int, button: str = "left", count: int = 1) -> None: ...
    def drag(self, x1: int, y1: int, x2: int, y2: int, duration: float = 0.2) -> None: ...
    def scroll(self, x: int, y: int, direction: str, amount: int) -> None: ...
    def type_text(self, text: str, interval: float = 0.0) -> None: ...
    def hotkey(self, keys: list[str]) -> None: ...


# --------------------------------------------------------------------------------------------------------------------
# Recording (dry run / tests)


@dataclass
class RecordingBackend:
    size: tuple[int, int] = (1920, 1080)
    events: list[tuple] = field(default_factory=list)
    flag: AgentInputFlag = field(default_factory=AgentInputFlag)
    pos: tuple[int, int] = (0, 0)
    on_event: Callable[[tuple], None] | None = None

    def _rec(self, *event) -> None:
        with self.flag:
            self.events.append(event)
            if self.on_event:
                self.on_event(event)

    def screen_size(self) -> tuple[int, int]:
        return self.size

    def cursor_pos(self) -> tuple[int, int]:
        return self.pos

    def move(self, x, y, duration=0.0):
        self.pos = (x, y)
        self.flag.expected_pos = self.pos
        self._rec("move", x, y)

    def click(self, x, y, button="left", count=1):
        self.pos = (x, y)
        self.flag.expected_pos = self.pos
        self._rec("click", x, y, button, count)

    def drag(self, x1, y1, x2, y2, duration=0.2):
        self.pos = (x2, y2)
        self.flag.expected_pos = self.pos
        self._rec("drag", x1, y1, x2, y2)

    def scroll(self, x, y, direction, amount):
        self.pos = (x, y)
        self.flag.expected_pos = self.pos
        self._rec("scroll", x, y, direction, amount)

    def type_text(self, text, interval=0.0):
        self._rec("type", text)

    def hotkey(self, keys):
        self._rec("key", tuple(keys))


# --------------------------------------------------------------------------------------------------------------------
# Windows

VK = {
    "backspace": 0x08, "tab": 0x09, "enter": 0x0D, "shift": 0x10, "ctrl": 0x11, "alt": 0x12, "capslock": 0x14,
    "esc": 0x1B, "space": 0x20, "pageup": 0x21, "pagedown": 0x22, "end": 0x23, "home": 0x24, "left": 0x25,
    "up": 0x26, "right": 0x27, "down": 0x28, "printscreen": 0x2C, "insert": 0x2D, "delete": 0x2E, "win": 0x5B,
    "menu": 0x5D, **{f"f{i}": 0x6F + i for i in range(1, 13)},
}
EXTENDED = {"pageup", "pagedown", "end", "home", "left", "up", "right", "down", "insert", "delete", "win", "menu"}


def vk_for(key: str, vk_key_scan: Callable[[str], int] | None = None) -> tuple[int, bool]:
    """Virtual-key code for a normalised key name, and whether Shift is needed (for symbols like '?')."""
    if key in VK:
        return VK[key], False
    if len(key) == 1:
        ch = key
        if ch.isalpha() and ch.isascii():
            return ord(ch.upper()), False
        if ch.isdigit():
            return ord(ch), False
        if vk_key_scan is not None:
            res = vk_key_scan(ch)
            if res != -1 and res != 0xFFFF:
                return res & 0xFF, bool(res & 0x100)
    raise ValueError(f"no key code for {key!r}")


class WindowsBackend:
    MOUSE = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010), "middle": (0x0020, 0x0040)}

    def __init__(self, flag: AgentInputFlag | None = None, sleep: Callable[[float], None] = time.sleep):
        import ctypes
        from ctypes import wintypes

        self.flag = flag or AgentInputFlag()
        self._sleep = sleep
        self._ct = ctypes
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        make_dpi_aware()

        ulong_ptr = ctypes.c_size_t

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ulong_ptr)]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD), ("dwExtraInfo", ulong_ptr)]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

        class _U(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

        class INPUT(ctypes.Structure):
            _anonymous_ = ("u",)
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        self._INPUT = INPUT
        self.user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
        self.user32.SendInput.restype = wintypes.UINT
        self.user32.VkKeyScanW.argtypes = (wintypes.WCHAR,)
        self.user32.VkKeyScanW.restype = ctypes.c_short
        self.user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
        self.user32.GetAsyncKeyState.restype = ctypes.c_short

    # -- low level ---------------------------------------------------------------------------------------------------

    def _send(self, inputs: list) -> None:
        if not inputs:
            return
        arr = (self._INPUT * len(inputs))(*inputs)
        sent = self.user32.SendInput(len(inputs), arr, self._ct.sizeof(self._INPUT))
        if sent != len(inputs):
            raise OSError(f"SendInput sent {sent} of {len(inputs)} events (another app may be blocking input)")

    def _key_input(self, vk: int = 0, scan: int = 0, flags: int = 0):
        inp = self._INPUT()
        inp.type = 1  # INPUT_KEYBOARD
        inp.ki.wVk, inp.ki.wScan, inp.ki.dwFlags = vk, scan, flags
        return inp

    def _mouse_input(self, flags: int, data: int = 0):
        inp = self._INPUT()
        inp.type = 0  # INPUT_MOUSE
        inp.mi.dwFlags, inp.mi.mouseData = flags, data & 0xFFFFFFFF
        return inp

    # -- InputBackend ------------------------------------------------------------------------------------------------

    def screen_size(self) -> tuple[int, int]:
        return self.user32.GetSystemMetrics(0), self.user32.GetSystemMetrics(1)

    def cursor_pos(self) -> tuple[int, int]:
        from ctypes import wintypes

        pt = wintypes.POINT()
        self.user32.GetCursorPos(self._ct.byref(pt))
        return pt.x, pt.y

    def key_down(self, vk: int) -> bool:
        return bool(self.user32.GetAsyncKeyState(vk) & 0x8000)

    def move(self, x, y, duration=0.0):
        with self.flag:
            self.flag.expected_pos = (x, y)
            if duration > 0:
                sx, sy = self.cursor_pos()
                steps = max(2, int(duration / 0.01))
                for i in range(1, steps):
                    t = i / steps
                    t = t * t * (3 - 2 * t)  # ease in/out
                    self.user32.SetCursorPos(round(sx + (x - sx) * t), round(sy + (y - sy) * t))
                    self._sleep(duration / steps)
            self.user32.SetCursorPos(x, y)

    def click(self, x, y, button="left", count=1):
        down, up = self.MOUSE[button]
        with self.flag:
            self.move(x, y)
            for i in range(count):
                self._send([self._mouse_input(down), self._mouse_input(up)])
                if i < count - 1:
                    self._sleep(0.05)

    def drag(self, x1, y1, x2, y2, duration=0.2):
        down, up = self.MOUSE["left"]
        with self.flag:
            self.move(x1, y1)
            self._send([self._mouse_input(down)])
            try:
                self._sleep(0.05)
                self.move(x2, y2, duration=max(0.1, duration))
                self._sleep(0.05)
            finally:
                self._send([self._mouse_input(up)])

    def scroll(self, x, y, direction, amount):
        with self.flag:
            self.move(x, y)
            if direction in ("up", "down"):
                delta = 120 * amount * (1 if direction == "up" else -1)
                self._send([self._mouse_input(0x0800, delta)])  # MOUSEEVENTF_WHEEL
            else:
                delta = 120 * amount * (1 if direction == "right" else -1)
                self._send([self._mouse_input(0x01000, delta)])  # MOUSEEVENTF_HWHEEL

    def type_text(self, text, interval=0.0):
        with self.flag:
            for ch in text.replace("\r\n", "\n"):
                if ch == "\n":
                    self.hotkey(["enter"])
                elif ch == "\t":
                    self.hotkey(["tab"])
                else:
                    units = ch.encode("utf-16-le")
                    events = []
                    for i in range(0, len(units), 2):
                        code = int.from_bytes(units[i : i + 2], "little")
                        events.append(self._key_input(scan=code, flags=0x0004))  # KEYEVENTF_UNICODE
                        events.append(self._key_input(scan=code, flags=0x0004 | 0x0002))
                    self._send(events)
                if interval:
                    self._sleep(interval)

    def hotkey(self, keys):
        codes = []
        for k in keys:
            vk, needs_shift = vk_for(k, self.user32.VkKeyScanW)
            if needs_shift and "shift" not in keys:
                codes.append((VK["shift"], False))
            codes.append((vk, k in EXTENDED))
        down = [self._key_input(vk=vk, flags=0x0001 if ext else 0) for vk, ext in codes]
        up = [self._key_input(vk=vk, flags=(0x0001 if ext else 0) | 0x0002) for vk, ext in reversed(codes)]
        with self.flag:
            self._send(down + up)


def make_dpi_aware() -> None:
    """Make screenshots and mouse coordinates agree on high-DPI screens."""
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


# --------------------------------------------------------------------------------------------------------------------
# macOS / Linux fallback

PYAUTOGUI_KEYS = {"ctrl": "ctrl", "alt": "alt", "shift": "shift", "win": "win", "esc": "esc", "enter": "enter",
                  "pageup": "pageup", "pagedown": "pagedown", "printscreen": "printscreen", "menu": "apps"}


class PyAutoGUIBackend:
    def __init__(self, flag: AgentInputFlag | None = None):
        import pyautogui  # type: ignore[import-not-found]

        self.flag = flag or AgentInputFlag()
        self.g = pyautogui
        pyautogui.FAILSAFE = True  # slam the mouse into a corner to abort
        pyautogui.PAUSE = 0
        if sys.platform == "darwin":
            PYAUTOGUI_KEYS["win"] = "command"

    def screen_size(self):
        s = self.g.size()
        return int(s[0]), int(s[1])

    def cursor_pos(self):
        p = self.g.position()
        return int(p[0]), int(p[1])

    def move(self, x, y, duration=0.0):
        with self.flag:
            self.flag.expected_pos = (x, y)
            self.g.moveTo(x, y, duration=duration)

    def click(self, x, y, button="left", count=1):
        with self.flag:
            self.flag.expected_pos = (x, y)
            self.g.click(x, y, clicks=count, button=button, interval=0.05)

    def drag(self, x1, y1, x2, y2, duration=0.2):
        with self.flag:
            self.g.moveTo(x1, y1)
            self.flag.expected_pos = (x2, y2)
            self.g.dragTo(x2, y2, duration=max(0.1, duration), button="left")

    def scroll(self, x, y, direction, amount):
        with self.flag:
            self.flag.expected_pos = (x, y)
            self.g.moveTo(x, y)
            if direction in ("up", "down"):
                self.g.scroll(amount * (1 if direction == "up" else -1) * 3)
            else:
                self.g.hscroll(amount * (1 if direction == "right" else -1) * 3)

    def type_text(self, text, interval=0.0):
        with self.flag:
            self.g.write(text, interval=interval)

    def hotkey(self, keys):
        with self.flag:
            self.g.hotkey(*[PYAUTOGUI_KEYS.get(k, k) for k in keys])


def default_backend(flag: AgentInputFlag | None = None) -> InputBackend:
    if sys.platform == "win32":
        return WindowsBackend(flag)
    try:
        return PyAutoGUIBackend(flag)
    except ImportError as exc:
        raise RuntimeError('On macOS and Linux, install the desktop extra: pip install "sidglide[desktop]"') from exc
