import base64
import io

import pytest
from PIL import Image

from conftest import FakeClock, FakeScreen, screen_image
from sidglide.screen import Viewport, difference, draw_grid, encode_jpeg, signature, wait_for_settle


def test_viewport_full_maps_corners():
    vp = Viewport.full((1920, 1080))
    assert vp.to_screen(0, 0) == (0, 0)
    assert vp.to_screen(500, 500) == (960, 540)
    assert vp.to_screen(1000, 1000) == (1919, 1079)  # clamped on screen


def test_zoom_viewport_maps_into_area():
    full = Viewport.full((2000, 1000))
    z = full.sub(500, 500, 750, 1000, (2000, 1000))
    assert (z.left, z.top, z.width, z.height) == (1000, 500, 500, 499)
    assert z.to_screen(0, 0) == (1000, 500)
    assert z.to_screen(500, 500) == (1250, 750)


def test_zoom_viewport_kept_on_screen_and_min_size():
    full = Viewport.full((800, 600))
    z = full.sub(999, 999, 1000, 1000, (800, 600))
    assert z.width >= 32 and z.height >= 32
    assert z.left + z.width <= 800 and z.top + z.height <= 600


def test_nested_zoom():
    z1 = Viewport.full((1000, 1000)).sub(0, 0, 500, 500, (1000, 1000))
    z2 = z1.sub(500, 500, 1000, 1000, (1000, 1000))
    assert z2.to_screen(0, 0) == (250, 250)


def test_crop():
    img = screen_image(1, (400, 300))
    assert Viewport.full(img.size).crop(img) is img
    assert Viewport(10, 20, 100, 50).crop(img).size == (100, 50)


def test_encode_respects_side_and_budget():
    img = screen_image(3, (3840, 2160))
    b64, size = encode_jpeg(img, max_side=1280, max_bytes=170_000)
    assert max(size) <= 1280 and len(b64) <= 170_000
    decoded = Image.open(io.BytesIO(base64.b64decode(b64)))
    assert decoded.format == "JPEG" and decoded.size == size


def test_encode_shrinks_noisy_image_to_fit():
    noisy = Image.effect_noise((1600, 900), 100).convert("RGB")
    b64, size = encode_jpeg(noisy, max_side=1600, max_bytes=30_000)
    assert len(b64) <= 30_000 and max(size) < 1600


def test_encode_impossible_budget():
    with pytest.raises(ValueError):
        encode_jpeg(Image.effect_noise((800, 800), 100).convert("RGB"), 800, max_bytes=10)


def test_encode_does_not_upscale():
    _, size = encode_jpeg(screen_image(0, (640, 360)), max_side=1280, max_bytes=170_000)
    assert size == (640, 360)


def test_grid_draws_without_changing_size():
    img = screen_image(0, (500, 300))
    out = draw_grid(img)
    assert out.size == img.size and out is not img
    assert difference(signature(img), signature(out)) > 0


def test_difference():
    a, b = signature(screen_image(0)), signature(screen_image(1))
    assert difference(a, a) == 0
    assert difference(a, b) > 1
    assert difference(a, signature(screen_image(0, (100, 100)))) >= 0
    assert difference(a, a.resize((10, 10))) == 255.0


def test_settle_returns_quickly_when_screen_changed():
    clock = FakeClock()
    screen = FakeScreen()
    before = screen.grab()
    screen.bump()
    res = wait_for_settle(screen, before, timeout=2.0, interval=0.05, sleep=clock.sleep, clock=clock)
    assert res.changed and res.waited <= 0.1


def test_settle_gives_up_early_when_nothing_happens():
    clock = FakeClock()
    screen = FakeScreen(static=True)
    before = screen.grab()
    res = wait_for_settle(screen, before, timeout=5.0, interval=0.05, reaction_window=0.3,
                          sleep=clock.sleep, clock=clock)
    assert not res.changed and 0.3 <= res.waited < 0.5


def test_settle_waits_for_animation_to_stop():
    clock = FakeClock()

    class Animated(FakeScreen):
        def grab(self):
            if clock.now - 1000.0 < 0.5:  # keeps changing for half a second
                self.version += 1
            return super().grab()

    screen = Animated()
    before = screen_image(999)
    res = wait_for_settle(screen, before, timeout=3.0, interval=0.05, sleep=clock.sleep, clock=clock)
    assert res.changed and 0.5 <= res.waited < 0.7


def test_settle_times_out_and_aborts():
    clock = FakeClock()

    class Forever(FakeScreen):
        def grab(self):
            self.version += 1
            return super().grab()

    res = wait_for_settle(Forever(), None, timeout=1.0, interval=0.1, sleep=clock.sleep, clock=clock)
    assert res.waited >= 1.0
    clock2 = FakeClock()
    res = wait_for_settle(Forever(), None, timeout=10, interval=0.1, sleep=clock2.sleep, clock=clock2,
                          should_abort=lambda: True)
    assert res.waited == 0
