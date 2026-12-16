import base64
import io
import json

import httpx
import pytest
from PIL import Image

from conftest import LOCAL, NV, ScriptedServer, chat_response, make_settings, reply
from sidglide.agent import JsonlLog

CLICK = {"type": "click", "x": 500, "y": 500}
DONE = {"type": "done", "text": "All done"}


def test_simple_task_clicks_then_finishes(rig):
    agent = rig.agent([reply(CLICK, thought="Click the middle"), reply(DONE)])
    res = agent.run("click the middle")
    assert res.status == "done" and res.ok and res.summary == "All done"
    assert rig.backend.events == [("click", 960, 540, "left", 1)]
    assert len(res.steps) == 2 and res.steps[0].changed


def test_request_payload_shape(rig):
    agent = rig.agent([reply(DONE)])
    agent.run("do a thing")
    body = rig.server.bodies()[0]
    system, user = body["messages"]
    assert system["role"] == "system" and system["content"].startswith("/no_think")
    text, image = user["content"]
    assert "Task: do a thing" in text["text"]
    url = image["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert max(img.size) <= make_settings().speed.max_image_side
    assert len(url) < make_settings().max_image_bytes + 100


def test_reasoning_mode_switch_and_token_budget(rig):
    agent = rig.agent([reply(DONE)], settings=make_settings(reasoning=True))
    agent.run("x")
    body = rig.server.bodies()[0]
    assert body["messages"][0]["content"].startswith("/think")
    assert body["max_tokens"] == make_settings().speed.max_tokens * 4


def test_only_latest_screenshot_sent_and_history_grows(rig):
    agent = rig.agent([reply(CLICK, thought="first"), reply(CLICK | {"x": 100}, thought="second"), reply(DONE)])
    agent.run("x")
    bodies = rig.server.bodies()
    for b in bodies:
        images = [p for p in b["messages"][1]["content"] if p["type"] == "image_url"]
        assert len(images) == 1
    third = bodies[2]["messages"][1]["content"][0]["text"]
    assert "1. first" in third and "2. second" in third and "screen changed" in third


def test_batch_runs_several_actions_in_one_step(rig):
    rig.screen.static = True  # typing into a box doesn't move the other targets
    agent = rig.agent([
        reply(CLICK, {"type": "type", "text": "cats\n"}, {"type": "key", "keys": ["ctrl", "a"]}),
        reply(DONE),
    ])
    res = agent.run("search cats")
    # "cats\n" is typed, then Enter is pressed once the screen has settled
    assert rig.backend.events == [("click", 960, 540, "left", 1), ("type", "cats"), ("key", ("enter",)),
                                  ("key", ("ctrl", "a"))]
    assert len(rig.server.bodies()) == 2 and res.ok


def test_batch_stops_when_screen_changes_under_it(rig):
    agent = rig.agent([reply(CLICK, {"type": "click", "x": 100, "y": 100}), reply(DONE)])
    agent.run("x")
    assert [e[0] for e in rig.backend.events] == ["click"]  # second click dropped: screen moved
    text = rig.server.bodies()[1]["messages"][1]["content"][0]["text"]
    assert "rest of the batch skipped" in text


def test_all_action_types_execute(rig):
    rig.screen.static = True
    actions = [
        {"type": "double_click", "x": 0, "y": 0}, {"type": "right_click", "x": 1000, "y": 1000},
        {"type": "move", "x": 250, "y": 250}, {"type": "drag", "x": 0, "y": 0, "x2": 500, "y2": 500},
        {"type": "scroll", "x": 500, "y": 500, "direction": "up", "amount": 2},
    ]
    agent = rig.agent([reply(*actions), reply({"type": "wait", "seconds": 1}), reply(DONE)],
                      settings=make_settings(max_actions_per_step=10))
    agent.run("x")
    kinds = [e[0] for e in rig.backend.events]
    assert kinds == ["click", "click", "move", "drag", "scroll"]
    assert rig.backend.events[0] == ("click", 0, 0, "left", 2)
    assert rig.backend.events[1] == ("click", 1919, 1079, "right", 1)


def test_coordinates_scaled_for_hidpi_backend(rig):
    rig.backend.size = (960, 540)  # e.g. Retina: screenshot is 2x the input coordinate space
    agent = rig.agent([reply(CLICK), reply(DONE)])
    agent.run("x")
    assert rig.backend.events[0][:3] == ("click", 480, 270)


def test_zoom_then_click_maps_into_zoomed_area(rig):
    agent = rig.agent([
        reply({"type": "zoom", "x": 500, "y": 500, "x2": 1000, "y2": 1000}),
        reply({"type": "click", "x": 0, "y": 0}),
        reply({"type": "reset_zoom"}),
        reply(DONE),
    ])
    agent.run("x")
    assert rig.backend.events[0][:3] == ("click", 960, 540)
    bodies = rig.server.bodies()
    assert "zoomed in" in bodies[1]["messages"][1]["content"][0]["text"]
    assert "zoomed in" not in bodies[3]["messages"][1]["content"][0]["text"]


def test_sensitive_action_needs_confirmation_and_declining_skips_it(rig):
    rig.ui.confirms.append(False)
    agent = rig.agent([reply(CLICK | {"sensitive": True}, thought="Click Send"), reply(DONE)])
    res = agent.run("email Sam")
    assert rig.backend.events == [] and res.ok
    assert "Review" in rig.ui.prompts[0]
    text = rig.server.bodies()[1]["messages"][1]["content"][0]["text"]
    assert "declined" in text


def test_sensitive_action_runs_when_approved(rig):
    rig.ui.confirms.append(True)
    agent = rig.agent([reply(CLICK | {"sensitive": True}), reply(DONE)])
    agent.run("x")
    assert len(rig.backend.events) == 1


def test_intent_confirmation_asked_once_per_step(rig):
    rig.screen.static = True
    rig.ui.confirms.extend([True])
    agent = rig.agent([
        reply({"type": "click", "x": 1, "y": 1}, {"type": "key", "keys": ["enter"]}, thought="Submit the form"),
        reply(DONE),
    ])
    agent.run("x")
    assert len(rig.ui.prompts) == 1 and len(rig.backend.events) == 2


def test_secret_typing_blocked_and_model_told(rig):
    agent = rig.agent([reply({"type": "type", "text": "nvapi-" + "k" * 40}), reply(DONE)])
    agent.run("log in")
    assert rig.backend.events == []
    text = rig.server.bodies()[1]["messages"][1]["content"][0]["text"]
    assert "never types" in text and "nvapi-" not in text
    assert all("kkkkk" not in line for line in rig.ui.log)


def test_ask_answer_goes_into_notes(rig):
    rig.ui.answers.append("the blue one")
    agent = rig.agent([reply({"type": "ask", "text": "Which file?"}), reply(DONE)])
    agent.run("open the file")
    text = rig.server.bodies()[1]["messages"][1]["content"][0]["text"]
    assert "Q: Which file? A: the blue one" in text


def test_guidance_typed_mid_run_reaches_model(rig):
    rig.ui.guidance.extend([[], ["use the second tab"]])
    agent = rig.agent([reply(CLICK), reply(DONE)])
    agent.run("x")
    text = rig.server.bodies()[1]["messages"][1]["content"][0]["text"]
    assert "Guidance from the user" in text and "use the second tab" in text


def test_stop_before_start(rig):
    rig.state.request_stop("you pressed Escape twice")
    agent = rig.agent([reply(CLICK)])
    res = agent.run("x")
    assert res.status == "stopped" and "Escape" in res.summary and rig.server.requests == []


def test_stop_mid_batch(rig):
    rig.screen.static = True
    rig.backend.on_event = lambda e: rig.state.request_stop("you pressed Escape twice")
    agent = rig.agent([reply(CLICK, {"type": "type", "text": "x"}), reply(DONE)])
    res = agent.run("x")
    assert res.status == "stopped" and len(rig.backend.events) == 1


def test_takeover_resume_and_stop(rig):
    rig.state.takeover.set()
    agent = rig.agent([reply(DONE)])
    assert agent.run("x").ok and "takeover" in rig.ui.prompts
    assert not rig.state.takeover.is_set()

    rig.state.takeover.set()
    rig.ui.takeover_choice = "stop"
    res = rig.agent([reply(DONE)]).run("x")
    assert res.status == "stopped" and "took over" in res.summary


def test_invalid_reply_is_retried_with_feedback(rig):
    agent = rig.agent(["I think you should click", reply(DONE)])
    res = agent.run("x")
    assert res.ok
    text = rig.server.bodies()[1]["messages"][1]["content"][0]["text"]
    assert "could not be used" in text


def test_too_many_invalid_replies_errors(rig):
    agent = rig.agent(["nope", "still nope", "nope again"])
    res = agent.run("x")
    assert res.status == "error" and "unusable" in res.summary


def test_endpoint_failure_reports_error(rig):
    server = ScriptedServer(default=lambda r: httpx.Response(401, json={"detail": "bad key"}))
    res = rig.agent(server).run("x")
    assert res.status == "error" and "401" in res.summary and NV.api_key not in res.summary


def test_falls_back_to_local_model_mid_run(rig):
    calls = {"nv": 0}

    def handler(request):
        if request.url.host == "nv.test":
            calls["nv"] += 1
            if calls["nv"] > 1:
                return httpx.Response(503)
            return httpx.Response(200, json=chat_response(reply(CLICK)))
        return httpx.Response(200, json=chat_response(reply(DONE)))

    res = rig.agent(ScriptedServer(default=handler), endpoints=(NV, LOCAL)).run("x")
    assert res.ok and [s.endpoint for s in res.steps] == ["nvidia", "local"]


def test_stuck_detection(rig):
    rig.screen.static = True
    server = ScriptedServer(default=lambda r: httpx.Response(200, json=chat_response(reply(CLICK))))
    res = rig.agent(server, settings=make_settings(max_steps=20)).run("x")
    assert res.status == "stuck" and len(res.steps) == 5
    later = rig.server.bodies()[3]["messages"][1]["content"][0]["text"]
    assert "Try a different approach" in later


def test_max_steps(rig):
    n = {"i": 0}

    def handler(request):
        n["i"] += 1
        return httpx.Response(200, json=chat_response(reply({"type": "click", "x": n["i"] * 10, "y": 5})))

    res = rig.agent(ScriptedServer(default=handler), settings=make_settings(max_steps=3)).run("x")
    assert res.status == "max_steps" and len(res.steps) == 3


def test_execution_failure_is_reported_to_model(rig):
    def boom(event):
        raise OSError("input blocked by UAC prompt")

    rig.backend.on_event = boom
    res = rig.agent([reply(CLICK), reply(DONE)]).run("x")
    assert res.ok
    assert "UAC" in rig.server.bodies()[1]["messages"][1]["content"][0]["text"]


def test_empty_task_rejected(rig):
    with pytest.raises(ValueError):
        rig.agent([]).run("   ")


def test_grid_option_changes_image(rig):
    rig.agent([reply(DONE)]).run("x")
    plain = rig.server.bodies()[0]["messages"][1]["content"][1]["image_url"]["url"]
    rig.agent([reply(DONE)], settings=make_settings(grid=True)).run("x")
    gridded = rig.server.bodies()[0]["messages"][1]["content"][1]["image_url"]["url"]
    assert plain != gridded


def test_log_is_text_only_and_redacted(rig, tmp_path):
    log = JsonlLog(tmp_path / "logs" / "run.jsonl")
    rig.agent([reply(CLICK, thought="key nvapi-abcdefghijklmnopqrstu here"), reply(DONE)], log=log).run("x")
    lines = [json.loads(line) for line in (tmp_path / "logs" / "run.jsonl").read_text("utf-8").splitlines()]
    assert [r["event"] for r in lines] == ["start", "step", "step", "end"]
    raw = (tmp_path / "logs" / "run.jsonl").read_text("utf-8")
    assert "nvapi-abc" not in raw and "base64" not in raw


def test_frames_saved_only_when_asked(rig, tmp_path):
    rig.agent([reply(CLICK), reply(DONE)], frame_dir=tmp_path / "frames").run("x")
    saved = sorted(p.name for p in (tmp_path / "frames").iterdir())
    assert saved == ["step-001.jpg", "step-002.jpg"]


def test_wait_action_is_interruptible(rig):
    rig.screen.static = True
    agent = rig.agent([reply({"type": "wait", "seconds": 10}), reply(DONE)])
    orig_sleep = rig.clock.sleep

    def sleep(dt):
        orig_sleep(dt)
        if rig.clock.now - 1000 > 0.5:
            rig.state.request_stop("you pressed Escape twice")

    agent.sleep = sleep
    res = agent.run("x")
    assert res.status == "stopped" and rig.clock.now - 1000 < 2


def test_text_only_model_gets_a_clear_hint(rig):
    server = ScriptedServer(default=lambda r: httpx.Response(
        500, json={"error": {"message": "image input is not supported - hint: you may need to provide the mmproj"}}))
    res = rig.agent(server).run("x")
    assert res.status == "error" and "needs a vision model" in res.summary


def test_dry_run_stops_after_first_planned_step(rig):
    rig.screen.static = True
    agent = rig.agent([reply(CLICK, {"type": "type", "text": "hi"}, thought="Open it"), reply(DONE)], dry_run=True)
    res = agent.run("x")
    assert res.status == "planned" and res.ok
    assert res.summary == ("Dry run: the first step would be: click at (500, 500); type 'hi'. "
                           "Nothing was clicked or typed.")
    assert len(rig.server.bodies()) == 1 and len(res.steps) == 1
    assert "  would click at (500, 500)" in rig.ui.log


def test_dry_run_notes_reviews_instead_of_asking(rig):
    agent = rig.agent([reply(CLICK | {"sensitive": True}, thought="Click Send")], dry_run=True)
    res = agent.run("x")
    assert rig.ui.prompts == []
    assert "(would ask you first: the model marked this step as sensitive)" in res.summary


def test_dry_run_still_blocks_secrets(rig):
    agent = rig.agent([reply({"type": "type", "text": "nvapi-" + "k" * 40}), reply(CLICK)], dry_run=True)
    res = agent.run("x")
    assert res.status == "planned" and len(rig.server.bodies()) == 2
    assert "kkkkk" not in res.summary


def test_dry_run_keeps_going_through_zoom_and_ask(rig):
    rig.ui.answers.append("the left one")
    agent = rig.agent([
        reply({"type": "zoom", "x": 0, "y": 0, "x2": 500, "y2": 500}),
        reply({"type": "ask", "text": "Which?"}),
        reply(CLICK),
    ], dry_run=True)
    res = agent.run("x")
    assert res.status == "planned" and len(res.steps) == 3
    assert rig.backend.events[0][:3] == ("click", 480, 270)  # mapped inside the zoomed area


def test_dry_run_that_finishes_without_acting_is_done(rig):
    res = rig.agent([reply(DONE)], dry_run=True).run("what is on screen?")
    assert res.status == "done" and res.summary == "All done"


class SlowUI:
    """Wires a fake screen that only reacts `delay` seconds after a key press, and timestamps every input event."""

    def __init__(self, rig, delay):
        self.rig, self.delay, self.times, self.pending = rig, delay, [], []
        screen, clock = rig.screen, rig.clock
        original_grab = screen.grab

        def grab():
            while self.pending and self.pending[0] <= clock.now:
                self.pending.pop(0)
                screen.version += 1
            return original_grab()

        screen.grab = grab

        def on_event(event):
            self.times.append((event, clock.now))
            if event[0] == "key":
                self.pending.append(clock.now + delay)

        rig.backend.on_event = on_event


def test_typing_waits_for_a_key_press_to_open_its_window(rig):
    ui = SlowUI(rig, delay=0.4)  # e.g. the Start menu opening after Win
    agent = rig.agent([reply({"type": "key", "keys": ["win"]}, {"type": "type", "text": "notepad"}), reply(DONE)])
    agent.run("open notepad")
    (key, t_key), (typed, t_type) = ui.times
    assert key == ("key", ("win",)) and typed == ("type", "notepad")
    assert t_type - t_key >= 0.4


def test_enter_after_search_text_waits_for_results(rig):
    rig.screen.static = True
    times = []
    rig.backend.on_event = lambda e: times.append((e, rig.clock.now))
    agent = rig.agent([reply({"type": "type", "text": "notepad\n"}), reply(DONE)])
    agent.run("x")
    assert [e for e, _ in times] == [("type", "notepad"), ("key", ("enter",))]
    assert times[1][1] - times[0][1] >= 0.5  # waited for results that never came, but not for long
    assert times[1][1] - times[0][1] < 1.0


def test_multiline_text_typed_in_one_go(rig):
    rig.screen.static = True
    agent = rig.agent([reply({"type": "type", "text": "line one\nline two\n"}), reply(DONE)])
    agent.run("x")
    assert rig.backend.events == [("type", "line one\nline two\n")]


def test_no_wait_when_screen_settles_fast(rig):
    times = []
    rig.backend.on_event = lambda e: (times.append(rig.clock.now), rig.screen.bump())
    agent = rig.agent([reply({"type": "type", "text": "a"}, {"type": "type", "text": "b"}), reply(DONE)])
    agent.run("x")
    assert times[1] - times[0] <= 0.15  # screen reacted at once, so the next action followed quickly


def test_click_after_key_that_changed_screen_is_dropped(rig):
    SlowUI(rig, delay=0.2)
    agent = rig.agent([reply({"type": "key", "keys": ["win"]}, CLICK), reply(DONE)])
    agent.run("x")
    assert [e[0] for e in rig.backend.events] == ["key"]
    assert "rest of the batch skipped" in rig.server.bodies()[1]["messages"][1]["content"][0]["text"]


def _then(effect, content):
    """A scripted model reply that also does something while the model is 'thinking'."""
    def handler(request):
        effect()
        return httpx.Response(200, json=chat_response(content))
    return handler


def test_done_still_reported_if_mouse_moves_while_model_thinks(rig):
    agent = rig.agent([_then(rig.state.takeover.set, reply(DONE))])
    res = agent.run("x")
    assert res.status == "done" and res.summary == "All done"
    assert "takeover" not in rig.ui.prompts


def test_takeover_still_blocks_input_before_done(rig):
    agent = rig.agent([_then(rig.state.takeover.set, reply(CLICK, DONE))])
    res = agent.run("x")
    assert rig.backend.events == []  # nothing clicked after you took over
    assert res.steps[0].actions == []  # and the planned "done" wasn't claimed for unfinished work
    assert rig.ui.prompts == ["takeover"]  # it paused and asked before going on


def test_escape_twice_beats_done(rig):
    agent = rig.agent([_then(lambda: rig.state.request_stop("you pressed Escape twice"), reply(DONE))])
    res = agent.run("x")
    assert res.status == "stopped" and "Escape" in res.summary


def test_done_not_claimed_if_you_take_over_during_earlier_input(rig):
    # Typing "query" then Enter: you move the mouse while it waits before Enter, so Enter is skipped.
    rig.backend.on_event = lambda e: rig.state.takeover.set() if e[0] == "type" else None
    agent = rig.agent([reply({"type": "type", "text": "query\n"}, DONE)])
    res = agent.run("x")
    assert [e[0] for e in rig.backend.events] == ["type"]  # Enter was never pressed
    assert rig.ui.prompts[0] == "takeover"  # it paused instead of reporting done
    assert not (res.steps and res.steps[0].actions and res.steps[0].actions[-1].startswith("done"))
