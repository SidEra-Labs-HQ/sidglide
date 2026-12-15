import sys

import pytest

from conftest import FakeClock
from sidglide.inputs import VK, AgentInputFlag, RecordingBackend, vk_for


def test_vk_named_letters_digits():
    assert vk_for("enter") == (0x0D, False)
    assert vk_for("f12") == (0x7B, False)
    assert vk_for("a") == (ord("A"), False)
    assert vk_for("7") == (ord("7"), False)


def test_vk_symbol_via_keyscan():
    # VkKeyScan result: low byte = vk, bit 0x100 = shift needed
    assert vk_for("?", lambda ch: 0x1BF) == (0xBF, True)
    with pytest.raises(ValueError):
        vk_for("€", lambda ch: -1)
    with pytest.raises(ValueError):
        vk_for("nope")


def test_every_named_key_has_a_code():
    from sidglide.actions import NAMED_KEYS

    assert NAMED_KEYS <= set(VK)


def test_flag_active_during_and_shortly_after():
    clock = FakeClock()
    flag = AgentInputFlag(grace=0.2, clock=clock)
    assert not flag.active()
    with flag:
        with flag:  # nested use
            assert flag.active()
        assert flag.active()
    assert flag.active()  # grace period
    clock.sleep(0.21)
    assert not flag.active()


def test_recording_backend_tracks_position():
    b = RecordingBackend()
    b.click(10, 20, "right", 2)
    b.type_text("hi")
    b.hotkey(["ctrl", "s"])
    b.drag(1, 2, 3, 4)
    b.scroll(5, 6, "down", 3)
    assert b.events == [("click", 10, 20, "right", 2), ("type", "hi"), ("key", ("ctrl", "s")),
                        ("drag", 1, 2, 3, 4), ("scroll", 5, 6, "down", 3)]
    assert b.cursor_pos() == (5, 6) and b.flag.expected_pos == (5, 6)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_windows_backend_structures_without_sending_input():
    """Builds the real ctypes structures and reads the cursor, but sends no input."""
    import ctypes

    from sidglide.inputs import WindowsBackend

    b = WindowsBackend()
    assert ctypes.sizeof(b._INPUT) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)
    x, y = b.cursor_pos()
    assert isinstance(x, int) and isinstance(y, int)
    w, h = b.screen_size()
    assert w > 0 and h > 0
    assert isinstance(b.key_down(0x1B), bool)
    ki = b._key_input(scan=ord("x"), flags=0x0004)
    assert ki.type == 1 and ki.ki.wScan == ord("x")
    mi = b._mouse_input(0x0800, -240)
    assert mi.type == 0 and mi.mi.mouseData == (-240 & 0xFFFFFFFF)
    vk, shift = vk_for("?", b.user32.VkKeyScanW)
    assert vk > 0 and isinstance(shift, bool)
