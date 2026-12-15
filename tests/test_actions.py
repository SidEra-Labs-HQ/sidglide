import pytest

from sidglide.actions import ParseError, extract_json, normalize_key, parse_reply, validate_action


def test_plain_json():
    r = parse_reply('{"thought": "open it", "actions": [{"type": "click", "x": 500, "y": 250}]}')
    assert r.thought == "open it"
    (a,) = r.actions
    assert (a.type, a.x, a.y) == ("click", 500.0, 250.0)


def test_fenced_with_think_and_chatter():
    text = (
        "<think>The button is top-right {not json}</think>\nSure! Here you go:\n```json\n"
        '{"thought": "t", "actions": [{"type": "key", "keys": ["ctrl", "l"]},]}\n```\nAnything else?'
    )
    r = parse_reply(text)
    assert r.actions[0].keys == ["ctrl", "l"]


def test_unclosed_think_is_dropped():
    text = '<think>still thinking... {"type": "click"} \n{"actions": [{"type": "done", "text": "ok"}]}'
    assert parse_reply(text).actions[0].type == "done"


def test_braces_inside_strings():
    text = '{"thought": "type {braces}", "actions": [{"type": "type", "text": "a } b { c"}]}'
    assert parse_reply(text).actions[0].text == "a } b { c"


def test_single_action_object_accepted():
    assert parse_reply('{"type": "scroll", "direction": "up"}').actions[0].direction == "up"


def test_action_key_synonym_and_aliases():
    a = validate_action({"action": "Left Click", "x": 1, "y": 2})
    assert a.type == "click"
    assert validate_action({"type": "hotkey", "keys": "Ctrl+Shift+T"}).keys == ["ctrl", "shift", "t"]
    assert validate_action({"type": "finish", "summary": "all set"}).text == "all set"


@pytest.mark.parametrize("bad", [
    "",
    "no json here",
    '{"thought": "x"}',
    '{"actions": []}',
    '{"actions": "click"}',
    '{"actions": [{"type": "teleport"}]}',
    '{"actions": [{"type": "click", "x": 500}]}',
    '{"actions": [{"type": "click", "x": 5000, "y": 1}]}',
    '{"actions": [{"type": "click", "x": "left", "y": 1}]}',
    '{"actions": [{"type": "click", "x": true, "y": 1}]}',
    '{"actions": [{"type": "type", "text": ""}]}',
    '{"actions": [{"type": "key", "keys": []}]}',
    '{"actions": [{"type": "key", "keys": ["ctrl", "a", "b"]}]}',
    '{"actions": [{"type": "key", "keys": ["hyper"]}]}',
    '{"actions": [{"type": "scroll", "direction": "sideways"}]}',
    '{"actions": [{"type": "ask"}]}',
    '{"actions": [{"type": "zoom", "x": 10, "y": 10, "x2": 15, "y2": 500}]}',
    '{"actions": ["click"]}',
])
def test_rejects_bad_replies(bad):
    with pytest.raises(ParseError):
        parse_reply(bad)


def test_slightly_off_grid_is_clamped():
    a = validate_action({"type": "click", "x": 1002, "y": -3})
    assert (a.x, a.y) == (1000.0, 0.0)


def test_numeric_strings_ok():
    a = validate_action({"type": "click", "x": "250", "y": "750.5"})
    assert (a.x, a.y) == (250.0, 750.5)


def test_batch_cut_at_max_and_after_terminal():
    many = '{"actions": [' + ",".join(['{"type": "wait", "seconds": 0}'] * 9) + "]}"
    assert len(parse_reply(many, max_actions=3).actions) == 3
    r = parse_reply('{"actions": [{"type": "type", "text": "x"}, {"type": "done"}, {"type": "click", "x": 1, "y": 1}]}')
    assert [a.type for a in r.actions] == ["type", "done"]


def test_zoom_box_normalised():
    a = validate_action({"type": "zoom", "x": 800, "y": 900, "x2": 100, "y2": 200})
    assert (a.x, a.y, a.x2, a.y2) == (100, 200, 800, 900)


def test_scroll_defaults_and_limits():
    a = validate_action({"type": "scroll"})
    assert (a.x, a.y, a.direction, a.amount) == (500, 500, "down", 3)
    assert validate_action({"type": "scroll", "amount": 999}).amount == 25
    assert validate_action({"type": "scroll", "amount": -4}).amount == 1


def test_wait_clamped():
    assert validate_action({"type": "wait", "seconds": 99}).seconds == 10
    assert validate_action({"type": "wait", "seconds": -1}).seconds == 0


def test_sensitive_flag():
    assert validate_action({"type": "click", "x": 1, "y": 1, "sensitive": True}).sensitive
    assert validate_action({"type": "click", "x": 1, "y": 1, "sensitive": "true"}).sensitive
    assert not validate_action({"type": "click", "x": 1, "y": 1, "sensitive": "no"}).sensitive


def test_text_length_limit():
    with pytest.raises(ParseError, match="too long"):
        validate_action({"type": "type", "text": "a" * 5000})


@pytest.mark.parametrize("raw,expected", [
    ("Control", "ctrl"), ("CMD", "win"), ("Return", "enter"), ("escape", "esc"), ("F5", "f5"),
    ("A", "a"), ("?", "?"), ("Page Down", "pagedown"), ("ArrowUp", "up"),
])
def test_normalize_key(raw, expected):
    assert normalize_key(raw) == expected


def test_describe_everything():
    samples = [
        {"type": "click", "x": 1, "y": 2}, {"type": "drag", "x": 1, "y": 2, "x2": 3, "y2": 4},
        {"type": "scroll"}, {"type": "type", "text": "x" * 100}, {"type": "key", "keys": ["ctrl", "s"]},
        {"type": "wait"}, {"type": "zoom", "x": 0, "y": 0, "x2": 500, "y2": 500}, {"type": "done", "text": "ok"},
        {"type": "reset_zoom"},
    ]
    for s in samples:
        assert validate_action(s).describe()
    assert validate_action({"type": "type", "text": "x" * 100}).describe().endswith("...'")


def test_extract_json_prefers_fenced_block():
    text = 'Plan {"type": "click", "x": 1, "y": 1}\n```json\n{"actions": [{"type": "done"}]}\n```'
    assert "actions" in extract_json(text)
