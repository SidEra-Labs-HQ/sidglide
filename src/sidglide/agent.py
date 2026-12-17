"""The observe -> decide -> act loop.

Each step: take a screenshot, send it (only the latest one, shrunk) with a short text history to the model, check
each returned action against the safety rules, run it, then wait for the screen to settle. Several actions can run
in one step when the model batches them, which cuts round trips. If the screen changes under a batch, the rest of
the batch is dropped and the agent looks again.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sidglide.actions import Action, ParseError, parse_reply
from sidglide.config import Settings
from sidglide.control import UI, ControlState
from sidglide.inputs import InputBackend
from sidglide.llm import ChatClient, LLMError, redact
from sidglide.prompts import step_text, system_prompt
from sidglide.safety import BLOCK, CONFIRM, assess
from sidglide.screen import ScreenSource, Viewport, difference, draw_grid, encode_jpeg, signature, wait_for_settle

BATCH_CHANGE_THRESHOLD = 2.0
KEY_REACTION = 0.6  # seconds to wait for a key press or search to show a visible change before moving on
MAX_PARSE_FAILURES = 3
MAX_NOTES = 8


@dataclass
class StepRecord:
    step: int
    thought: str
    actions: list[str]
    changed: bool
    model_seconds: float
    endpoint: str


@dataclass
class RunResult:
    status: str  # done | planned (dry run) | stopped | max_steps | error | stuck
    summary: str
    steps: list[StepRecord] = field(default_factory=list)
    elapsed: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status in ("done", "planned")


class JsonlLog:
    """Text-only run log. Screenshots are never written here."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        line = redact(json.dumps(record, ensure_ascii=False))
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


class Agent:
    def __init__(
        self,
        client: ChatClient,
        screen: ScreenSource,
        backend: InputBackend,
        settings: Settings,
        ui: UI,
        state: ControlState | None = None,
        log: JsonlLog | None = None,
        frame_dir: str | Path | None = None,
        dry_run: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.client = client
        self.screen = screen
        self.backend = backend
        self.s = settings
        self.ui = ui
        self.state = state or ControlState()
        self.log = log
        self.frame_dir = Path(frame_dir) if frame_dir else None
        # In a dry run nothing is clicked, so the screen never changes and the model would plan the same step
        # forever. Stop after the first step that would act, and report it.
        self.dry_run = dry_run
        self.sleep = sleep
        self.clock = clock

    # ---- helpers -----------------------------------------------------------------------------------------------

    def _wait(self, seconds: float) -> None:
        """Sleep that wakes up early if you stop or take over."""
        end = self.clock() + seconds
        while not self._interrupted():
            left = end - self.clock()
            if left <= 0:
                return
            self.sleep(min(0.05, left))

    def _interrupted(self) -> bool:
        return self.state.stop.is_set() or self.state.takeover.is_set()

    def _to_backend(self, vp: Viewport, gx: float, gy: float, frame_size: tuple[int, int]) -> tuple[int, int]:
        """Grid -> screenshot pixel -> input coordinate (they differ on e.g. Retina displays)."""
        px, py = vp.to_screen(gx, gy)
        bw, bh = self.backend.screen_size()
        fw, fh = frame_size
        if (bw, bh) == (fw, fh) or not bw or not bh:
            return px, py
        return round(px * bw / fw), round(py * bh / fh)

    def _execute(self, a: Action, vp: Viewport, frame_size: tuple[int, int]) -> None:
        sp = self.s.speed
        if a.type in ("click", "double_click", "right_click", "middle_click"):
            x, y = self._to_backend(vp, a.x, a.y, frame_size)
            if sp.glide_seconds:
                self.backend.move(x, y, duration=sp.glide_seconds)
            button = {"right_click": "right", "middle_click": "middle"}.get(a.type, "left")
            self.backend.click(x, y, button=button, count=2 if a.type == "double_click" else 1)
        elif a.type == "move":
            x, y = self._to_backend(vp, a.x, a.y, frame_size)
            self.backend.move(x, y, duration=sp.glide_seconds)
        elif a.type == "drag":
            x1, y1 = self._to_backend(vp, a.x, a.y, frame_size)
            x2, y2 = self._to_backend(vp, a.x2, a.y2, frame_size)
            self.backend.drag(x1, y1, x2, y2, duration=max(0.15, sp.glide_seconds * 3))
        elif a.type == "scroll":
            x, y = self._to_backend(vp, a.x, a.y, frame_size)
            self.backend.scroll(x, y, a.direction, a.amount)
        elif a.type == "type":
            text = a.text
            if text.endswith("\n") and "\n" not in text[:-1].rstrip("\r") and len(text) > 1 and not self.dry_run:
                # "search term\n": let results appear before pressing Enter, or Enter may pick the wrong one.
                before = self.screen.grab()
                self.backend.type_text(text[:-1].rstrip("\r"), interval=sp.type_interval)
                self._settle(before, KEY_REACTION)
                if not self._interrupted():
                    self.backend.hotkey(["enter"])
            else:
                self.backend.type_text(text, interval=sp.type_interval)
        elif a.type == "key":
            self.backend.hotkey(a.keys)
        elif a.type == "wait":
            self._wait(a.seconds)
        else:  # pragma: no cover - guarded by the caller
            raise ValueError(f"cannot execute {a.type}")

    def _settle(self, before, reaction_window: float = 0.35):
        return wait_for_settle(
            self.screen, before, self.s.speed.settle_timeout, self.s.speed.settle_interval,
            reaction_window=reaction_window, sleep=self.sleep, clock=self.clock, should_abort=self._interrupted,
        )

    def _messages(self, task, step, history, notes, zoomed, feedback, b64) -> list[dict[str, Any]]:
        text = step_text(task, step, self.s.max_steps, history[-self.s.history_steps :], notes, zoomed, feedback)
        return [
            {"role": "system", "content": system_prompt(self.s.max_actions_per_step, self.s.reasoning)},
            {"role": "user", "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]},
        ]

    def _handle_takeover(self) -> bool:
        """Returns True to carry on, False to stop."""
        self.ui.info("You moved the mouse, so SidGlide has paused.")
        choice = self.ui.wait_after_takeover()
        if choice != "resume":
            self.state.request_stop("you took over")
            return False
        try:
            self.backend.flag.expected_pos = self.backend.cursor_pos()
        except Exception:
            self.backend.flag.expected_pos = None
        self.state.takeover.clear()
        return True

    # ---- main loop ---------------------------------------------------------------------------------------------

    def run(self, task: str) -> RunResult:
        task = (task or "").strip()
        if not task:
            raise ValueError("task is empty")
        start = self.clock()
        records: list[StepRecord] = []
        history: list[str] = []
        notes: list[str] = []
        feedback: str | None = None
        parse_failures = 0
        repeat = 0
        last_key: tuple[str, ...] | None = None
        viewport: Viewport | None = None
        frame = self.screen.grab()

        def finish(status: str, summary: str) -> RunResult:
            result = RunResult(status, summary, records, self.clock() - start)
            if self.log:
                self.log.write({"event": "end", "status": status, "summary": summary,
                                "steps": len(records), "seconds": round(result.elapsed, 2)})
            return result

        if self.log:
            self.log.write({"event": "start", "task": task, "time": time.strftime("%Y-%m-%dT%H:%M:%S")})

        for step in range(1, self.s.max_steps + 1):
            if self.state.stop.is_set():
                return finish("stopped", self.state.stop_reason or "stopped")
            if self.state.takeover.is_set():
                if not self._handle_takeover():
                    return finish("stopped", self.state.stop_reason)
                frame = self.screen.grab()

            for g in self.ui.drain_guidance():
                notes.append(g)
                self.ui.info(f"  Got it: {g}")
            notes = notes[-MAX_NOTES:]

            # Observe
            vp = viewport or Viewport.full(frame.size)
            view = vp.crop(frame)
            if self.s.grid:
                view = draw_grid(view)
            b64, _ = encode_jpeg(view, self.s.speed.max_image_side, self.s.max_image_bytes, self.s.speed.jpeg_quality)
            if self.frame_dir:
                import base64

                self.frame_dir.mkdir(parents=True, exist_ok=True)
                (self.frame_dir / f"step-{step:03d}.jpg").write_bytes(base64.b64decode(b64))
            zoomed = None if viewport is None else (
                f"the area x {vp.left}-{vp.left + vp.width}, y {vp.top}-{vp.top + vp.height} (screen pixels)")

            # Decide
            try:
                result = self.client.chat(
                    self._messages(task, step, history, notes, zoomed, feedback, b64),
                    max_tokens=self.s.speed.max_tokens * (4 if self.s.reasoning else 1),
                    temperature=self.s.temperature,
                    reasoning=self.s.reasoning,
                )
            except LLMError as exc:
                msg = str(exc)
                if "image" in msg.lower() and ("support" in msg.lower() or "mmproj" in msg.lower()):
                    msg += (" | This model can't read images. SidGlide needs a vision model: use a Nemotron VL "
                            "or Gemini model, or start llama-server with the model's --mmproj file.")
                return finish("error", msg)
            try:
                reply = parse_reply(result.text, self.s.max_actions_per_step)
            except ParseError as exc:
                parse_failures += 1
                if parse_failures >= MAX_PARSE_FAILURES:
                    return finish("error", f"The model gave {parse_failures} unusable replies in a row ({exc}).")
                feedback = f"Your last reply could not be used ({exc}). Reply with only the JSON object."
                history.append(f"{step}. (unusable reply, nothing done)")
                records.append(StepRecord(step, "", [], False, result.latency, result.endpoint))
                continue
            parse_failures = 0
            feedback = None
            if reply.thought:
                self.ui.info(f"[{step}] {reply.thought}")

            # Act
            done_text: str | None = None
            executed: list[str] = []
            acted = False
            intent_ok = False
            before = frame
            before_sig = signature(before)
            last_input_frame = frame
            for i, action in enumerate(reply.actions):
                desc = action.describe()
                # "done" sends no input, so moving the mouse while the model was thinking doesn't stop it from being
                # reported. Escape twice does. If you took over during input earlier in this reply, that input may not
                # have finished, so "done" isn't claimed and the takeover check below pauses as usual.
                took_over_mid_reply = acted and self.state.takeover.is_set()
                if action.type == "done" and not self.state.stop.is_set() and not took_over_mid_reply:
                    done_text = action.text or "Finished."
                    executed.append(desc)
                    break
                if self._interrupted():
                    break
                if action.type == "ask":
                    answer = self.ui.ask(action.text)
                    notes.append(f"Q: {action.text} A: {answer}" if answer else f"Q: {action.text} (no answer)")
                    executed.append(desc)
                    break
                if action.type == "zoom":
                    viewport = vp.sub(action.x, action.y, action.x2, action.y2, frame.size)
                    executed.append(desc)
                    break
                if action.type == "reset_zoom":
                    viewport = None
                    executed.append(desc)
                    break

                verdict = assess(action, reply.thought)
                if verdict.level == BLOCK:
                    # Never echo the blocked text: it may be the very secret we refused to type.
                    shown = "typing (text withheld)" if action.type == "type" else desc
                    self.ui.info(f"  Blocked: {shown}. {verdict.reason}")
                    executed.append(f"BLOCKED {shown}")
                    feedback = verdict.reason
                    break
                review_note = ""
                if verdict.level == CONFIRM and self.dry_run:
                    review_note = f" (would ask you first: {verdict.reason})"
                elif verdict.level == CONFIRM:
                    from_intent = not action.sensitive and verdict.reason.startswith("the step mentions")
                    if not (from_intent and intent_ok):
                        if not self.ui.confirm(f"  Review: {desc} ({verdict.reason}).\n  Why: {reply.thought}"):
                            executed.append(f"user declined: {desc}")
                            feedback = ("The user declined the last step. Don't try it again; find another way "
                                        "or use ask.")
                            break
                        intent_ok = intent_ok or from_intent

                if i > 0 and acted and not self.dry_run:
                    # Let the previous action land (a menu opening, a page loading) before the next one, so typed
                    # text doesn't go to whatever window was in front a moment ago.
                    # Key presses often open something (Start menu, dialogs), so give them a little longer.
                    previous = reply.actions[i - 1].type
                    current = self._settle(last_input_frame, KEY_REACTION if previous == "key" else 0.35).image
                    if self._interrupted():
                        break
                    if action.is_pointer and difference(before_sig, signature(current)) > BATCH_CHANGE_THRESHOLD:
                        executed.append("(rest of the batch skipped: the screen changed)")
                        break

                if not self.dry_run and len(reply.actions) > 1 and i < len(reply.actions) - 1:
                    last_input_frame = self.screen.grab()

                try:
                    self._execute(action, vp, frame.size)
                except Exception as exc:  # e.g. Windows refused the input (secure desktop, UAC prompt)
                    executed.append(f"FAILED {desc}: {exc}")
                    feedback = f"The last action failed: {exc}"
                    break
                acted = True
                executed.append(desc + review_note)
                self.ui.info(f"  {'would ' if self.dry_run else ''}{desc}{review_note}")

            if done_text is not None:
                records.append(StepRecord(step, reply.thought, executed, False, result.latency, result.endpoint))
                if self.log:
                    self.log.write({"event": "step", "step": step, "thought": reply.thought, "actions": executed,
                                    "model_seconds": round(result.latency, 2), "endpoint": result.endpoint})
                return finish("done", done_text)

            if self.dry_run and acted:
                records.append(StepRecord(step, reply.thought, executed, False, result.latency, result.endpoint))
                if self.log:
                    self.log.write({"event": "step", "step": step, "thought": reply.thought, "actions": executed,
                                    "model_seconds": round(result.latency, 2), "endpoint": result.endpoint})
                return finish("planned", "Dry run: the first step would be: " + "; ".join(executed)
                              + ". Nothing was clicked or typed.")

            # Let the screen settle before looking again.
            if acted:
                settled = wait_for_settle(
                    self.screen, before, self.s.speed.settle_timeout, self.s.speed.settle_interval,
                    sleep=self.sleep, clock=self.clock, should_abort=self._interrupted,
                )
                frame, changed = settled.image, settled.changed
            else:
                frame, changed = self.screen.grab(), False

            outcome = "screen changed" if changed else ("no visible change" if acted else "nothing done")
            history.append(f"{step}. {reply.thought or '-'} -> {'; '.join(executed) or 'nothing'} [{outcome}]")
            history = history[-max(self.s.history_steps * 2, 16) :]
            records.append(StepRecord(step, reply.thought, executed, changed, result.latency, result.endpoint))
            if self.log:
                self.log.write({"event": "step", "step": step, "thought": reply.thought, "actions": executed,
                                "changed": changed, "model_seconds": round(result.latency, 2),
                                "endpoint": result.endpoint})

            # Notice when it is stuck doing the same thing to no effect.
            key = tuple(executed)
            if acted and not changed and key == last_key:
                repeat += 1
            else:
                repeat = 0
            last_key = key
            if repeat >= 4:
                return finish("stuck", "The same action kept having no effect, so SidGlide stopped.")
            if repeat >= 2 and feedback is None:
                feedback = (f"You repeated the same action {repeat + 1} times and nothing changed. "
                            "Try a different approach, zoom in, or ask the user.")

        return finish("max_steps", f"Stopped after {self.s.max_steps} steps without finishing.")
