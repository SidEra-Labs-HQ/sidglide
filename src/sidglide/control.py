"""You stay in charge: stop, take over, redirect, approve.

- InterruptMonitor watches in the background: pressing Escape twice stops the run from any window, and moving the
  mouse yourself pauses the agent.
- ConsoleIO reads the terminal on one background thread. Lines you type while the agent works become guidance for
  its next step; when the agent needs an answer (confirm a risky step, answer a question), the next line goes there.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from collections.abc import Callable
from typing import Protocol, TextIO

from sidglide.inputs import AgentInputFlag


class ControlState:
    def __init__(self):
        self.stop = threading.Event()
        self.takeover = threading.Event()
        self.stop_reason = ""

    def request_stop(self, reason: str) -> None:
        if not self.stop.is_set():
            self.stop_reason = reason
            self.stop.set()


class InterruptMonitor:
    """Polls the Escape key and the cursor position on a background thread.

    Probes are injected so the logic can be tested without a real keyboard or mouse.
    """

    def __init__(
        self,
        state: ControlState,
        flag: AgentInputFlag,
        esc_down: Callable[[], bool] | None,
        cursor_pos: Callable[[], tuple[int, int]] | None,
        double_press_window: float = 0.6,
        move_tolerance: int = 12,
        interval: float = 0.02,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.state = state
        self.flag = flag
        self.esc_down = esc_down
        self.cursor_pos = cursor_pos
        self.window = double_press_window
        self.tolerance = move_tolerance
        self.interval = interval
        self.clock = clock
        self._last_esc_press = -1e9
        self._esc_was_down = False
        self._thread: threading.Thread | None = None
        self._halt = threading.Event()

    def poll_once(self) -> None:
        if self.flag.active():
            # The agent itself is typing or moving; don't mistake that for you.
            self._esc_was_down = bool(self.esc_down and self.esc_down())
            return
        if self.esc_down is not None:
            down = self.esc_down()
            if down and not self._esc_was_down:
                now = self.clock()
                if now - self._last_esc_press <= self.window:
                    self.state.request_stop("you pressed Escape twice")
                self._last_esc_press = now
            self._esc_was_down = down
        if self.cursor_pos is not None and self.flag.expected_pos is not None and not self.state.takeover.is_set():
            x, y = self.cursor_pos()
            ex, ey = self.flag.expected_pos
            if abs(x - ex) > self.tolerance or abs(y - ey) > self.tolerance:
                self.state.takeover.set()

    def start(self) -> InterruptMonitor:
        def loop():
            while not self._halt.is_set():
                try:
                    self.poll_once()
                except Exception:  # never let the monitor crash the run
                    pass
                self._halt.wait(self.interval)

        self._thread = threading.Thread(target=loop, name="sidglide-monitor", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._halt.set()
        if self._thread:
            self._thread.join(timeout=1)


class UI(Protocol):
    def info(self, msg: str) -> None: ...
    def confirm(self, prompt: str) -> bool: ...
    def ask(self, question: str) -> str | None: ...
    def drain_guidance(self) -> list[str]: ...
    def wait_after_takeover(self) -> str: ...  # returns "resume" or "stop"


class ConsoleIO:
    """Terminal UI with a single reader thread, so guidance and prompts never fight over stdin."""

    def __init__(self, stdin: TextIO | None = None, stdout: TextIO | None = None, answer_timeout: float | None = None):
        self.stdin = stdin or sys.stdin
        self.stdout = stdout or sys.stdout
        self.answer_timeout = answer_timeout
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._waiting = threading.Event()
        self._guidance: queue.Queue[str] = queue.Queue()
        self._answers: queue.Queue[str | None] = queue.Queue()
        self._lock = threading.Lock()
        self._eof = threading.Event()
        self._thread = threading.Thread(target=self._read, name="sidglide-stdin", daemon=True)
        self._thread.start()

    def _read(self) -> None:
        while True:
            try:
                line = self.stdin.readline()
            except Exception:
                line = ""
            if line == "":  # EOF: no more answers will ever come
                self._eof.set()
                self._answers.put(None)
                return
            line = line.rstrip("\r\n")
            with self._lock:
                if self._waiting.is_set():
                    self._answers.put(line)
                elif line.strip():
                    self._guidance.put(line.strip())

    def info(self, msg: str) -> None:
        print(msg, file=self.stdout, flush=True)

    def _prompt(self, text: str) -> str | None:
        with self._lock:
            # Anything typed as guidance just before the prompt is kept as guidance.
            self._waiting.set()
        print(text, end="", file=self.stdout, flush=True)
        try:
            if self._eof.is_set() and self._answers.empty():
                return None
            return self._answers.get(timeout=self.answer_timeout)
        except queue.Empty:
            return None
        finally:
            self._waiting.clear()

    def confirm(self, prompt: str) -> bool:
        answer = self._prompt(f"{prompt}\n  Allow this step? Type y and Enter to allow, anything else to skip: ")
        return answer is not None and answer.strip().lower() in ("y", "yes")

    def ask(self, question: str) -> str | None:
        answer = self._prompt(f"SidGlide asks: {question}\n  Your answer (Enter to skip): ")
        return answer.strip() if answer and answer.strip() else None

    def drain_guidance(self) -> list[str]:
        out = []
        while True:
            try:
                out.append(self._guidance.get_nowait())
            except queue.Empty:
                return out

    def wait_after_takeover(self) -> str:
        answer = self._prompt(
            "Paused: you moved the mouse. Press Enter to let SidGlide carry on, type guidance and Enter to "
            "carry on with it, or type stop: "
        )
        if answer is None or answer.strip().lower() in ("stop", "s", "q", "quit"):
            return "stop"
        if answer.strip():
            self._guidance.put(answer.strip())
        return "resume"
