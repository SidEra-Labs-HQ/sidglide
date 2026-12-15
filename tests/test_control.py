import io
import os
import threading
import time

from conftest import FakeClock
from sidglide.control import ConsoleIO, ControlState, InterruptMonitor
from sidglide.inputs import AgentInputFlag


class Probe:
    def __init__(self):
        self.esc = False
        self.pos = (100, 100)


def monitor(clock=None, **kw):
    clock = clock or FakeClock()
    state = ControlState()
    flag = AgentInputFlag(grace=0.1, clock=clock)
    probe = Probe()
    m = InterruptMonitor(state, flag, lambda: probe.esc, lambda: probe.pos, clock=clock, **kw)
    return m, state, flag, probe, clock


def press(m, probe, clock, gap=0.1):
    probe.esc = True
    m.poll_once()
    clock.sleep(0.02)
    probe.esc = False
    m.poll_once()
    clock.sleep(gap)


def test_double_escape_stops():
    m, state, flag, probe, clock = monitor()
    press(m, probe, clock)
    assert not state.stop.is_set()
    press(m, probe, clock)
    assert state.stop.is_set() and "Escape" in state.stop_reason


def test_slow_escapes_do_not_stop():
    m, state, flag, probe, clock = monitor()
    press(m, probe, clock, gap=1.0)
    press(m, probe, clock, gap=1.0)
    assert not state.stop.is_set()


def test_held_escape_counts_once():
    m, state, flag, probe, clock = monitor()
    probe.esc = True
    for _ in range(10):
        m.poll_once()
        clock.sleep(0.02)
    assert not state.stop.is_set()


def test_agent_pressing_escape_is_ignored():
    m, state, flag, probe, clock = monitor()
    with flag:
        press(m, probe, clock, gap=0.01)
        press(m, probe, clock, gap=0.01)
    assert not state.stop.is_set()


def test_mouse_move_triggers_takeover():
    m, state, flag, probe, clock = monitor()
    flag.expected_pos = (100, 100)
    probe.pos = (105, 104)  # jitter within tolerance
    m.poll_once()
    assert not state.takeover.is_set()
    probe.pos = (300, 100)
    m.poll_once()
    assert state.takeover.is_set()


def test_no_takeover_while_agent_moves_or_without_expected_pos():
    m, state, flag, probe, clock = monitor()
    probe.pos = (900, 900)
    m.poll_once()  # expected_pos unknown
    assert not state.takeover.is_set()
    flag.expected_pos = (100, 100)
    with flag:
        m.poll_once()
    assert not state.takeover.is_set()


def test_monitor_thread_runs_and_survives_probe_errors():
    state = ControlState()
    flag = AgentInputFlag()
    calls = {"n": 0}

    def esc():
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("flaky")
        return False

    m = InterruptMonitor(state, flag, esc, None, interval=0.005).start()
    time.sleep(0.1)
    m.close()
    assert calls["n"] > 2


def test_request_stop_keeps_first_reason():
    s = ControlState()
    s.request_stop("first")
    s.request_stop("second")
    assert s.stop_reason == "first"


# ---- ConsoleIO -------------------------------------------------------------------------------------------------------


class Pipe:
    """A real OS pipe wrapped as text, so readline blocks like a terminal."""

    def __init__(self):
        r, w = os.pipe()
        self.r = os.fdopen(r, "r", encoding="utf-8")
        self.w = os.fdopen(w, "w", encoding="utf-8")

    def send(self, line: str):
        self.w.write(line + "\n")
        self.w.flush()

    def close(self):
        self.w.close()


def wait_until(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_lines_become_guidance_when_not_prompting():
    pipe, out = Pipe(), io.StringIO()
    ui = ConsoleIO(pipe.r, out)
    pipe.send("use Firefox instead")
    pipe.send("   ")
    collected = []
    assert wait_until(lambda: collected.extend(ui.drain_guidance()) or collected)
    assert collected == ["use Firefox instead"]
    pipe.close()


def _answer_soon(pipe, text, delay=0.05):
    threading.Timer(delay, pipe.send, args=(text,)).start()


def test_confirm_yes_and_no():
    pipe, out = Pipe(), io.StringIO()
    ui = ConsoleIO(pipe.r, out, answer_timeout=2)
    _answer_soon(pipe, "y")
    assert ui.confirm("Send it?") is True
    _answer_soon(pipe, "nah")
    assert ui.confirm("Send it?") is False
    assert "Allow this step?" in out.getvalue()
    assert ui.drain_guidance() == []  # answers did not leak into guidance
    pipe.close()


def test_confirm_times_out_as_no():
    pipe = Pipe()
    ui = ConsoleIO(pipe.r, io.StringIO(), answer_timeout=0.05)
    assert ui.confirm("x") is False
    pipe.close()


def test_eof_means_no():
    ui = ConsoleIO(io.StringIO(""), io.StringIO(), answer_timeout=1)
    assert ui.confirm("x") is False
    assert ui.ask("q") is None


def test_ask_and_takeover_choices():
    pipe = Pipe()
    ui = ConsoleIO(pipe.r, io.StringIO(), answer_timeout=2)
    _answer_soon(pipe, "  blue  ")
    assert ui.ask("Which colour?") == "blue"
    _answer_soon(pipe, "")
    assert ui.ask("Anything?") is None
    _answer_soon(pipe, "")
    assert ui.wait_after_takeover() == "resume"
    _answer_soon(pipe, "click the second link")
    assert ui.wait_after_takeover() == "resume"
    assert ui.drain_guidance() == ["click the second link"]
    _answer_soon(pipe, "stop")
    assert ui.wait_after_takeover() == "stop"
    pipe.close()
