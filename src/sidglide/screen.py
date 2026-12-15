"""Screenshots: capture, shrink to a byte budget, map model coordinates back to real pixels, detect change."""

from __future__ import annotations

import base64
import io
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from PIL import Image, ImageChops, ImageDraw, ImageStat

GRID = 1000  # the model's coordinate grid runs 0..1000 on both axes


class ScreenSource(Protocol):
    def grab(self) -> Image.Image: ...


class PILScreenSource:
    """Primary screen via Pillow (Windows and macOS; Linux needs X11)."""

    def grab(self) -> Image.Image:
        from PIL import ImageGrab

        return ImageGrab.grab().convert("RGB")


@dataclass(frozen=True)
class Viewport:
    """The part of the screen the model is looking at, in real screen pixels."""

    left: int
    top: int
    width: int
    height: int

    @classmethod
    def full(cls, size: tuple[int, int]) -> Viewport:
        return cls(0, 0, size[0], size[1])

    def to_screen(self, gx: float, gy: float) -> tuple[int, int]:
        """Grid (0-1000) -> screen pixel, clamped inside the viewport."""
        x = self.left + gx / GRID * self.width
        y = self.top + gy / GRID * self.height
        x = min(self.left + self.width - 1, max(self.left, round(x)))
        y = min(self.top + self.height - 1, max(self.top, round(y)))
        return int(x), int(y)

    def sub(self, gx1: float, gy1: float, gx2: float, gy2: float, screen: tuple[int, int]) -> Viewport:
        """A zoomed-in viewport for a grid box inside this one, padded and kept on screen."""
        x1, y1 = self.to_screen(gx1, gy1)
        x2, y2 = self.to_screen(gx2, gy2)
        w, h = max(32, x2 - x1), max(32, y2 - y1)
        left = max(0, min(screen[0] - w, x1))
        top = max(0, min(screen[1] - h, y1))
        return Viewport(left, top, min(w, screen[0]), min(h, screen[1]))

    def crop(self, img: Image.Image) -> Image.Image:
        if (self.left, self.top, self.width, self.height) == (0, 0, img.width, img.height):
            return img
        return img.crop((self.left, self.top, self.left + self.width, self.top + self.height))


def draw_grid(img: Image.Image, step: int = 100) -> Image.Image:
    """Light grid with 0-1000 labels, to help the model aim."""
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out, "RGBA")
    w, h = out.size
    for g in range(step, GRID, step):
        x = round(g / GRID * w)
        y = round(g / GRID * h)
        draw.line([(x, 0), (x, h)], fill=(255, 0, 140, 70), width=1)
        draw.line([(0, y), (w, y)], fill=(255, 0, 140, 70), width=1)
        draw.text((x + 2, 2), str(g), fill=(255, 0, 140, 200))
        draw.text((2, y + 2), str(g), fill=(255, 0, 140, 200))
    return out


def encode_jpeg(img: Image.Image, max_side: int, max_bytes: int, quality: int = 60) -> tuple[str, tuple[int, int]]:
    """Shrink and compress until the base64 JPEG fits `max_bytes`. Returns (base64, (width, height))."""
    img = img.convert("RGB")
    scale = min(1.0, max_side / max(img.size))
    q = quality
    for _ in range(12):
        size = (max(16, round(img.width * scale)), max(16, round(img.height * scale)))
        work = img if size == img.size else img.resize(size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        work.save(buf, format="JPEG", quality=q, optimize=True)
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        if len(data) <= max_bytes:
            return data, size
        if q > 40:
            q -= 10
        else:
            scale *= 0.8
    raise ValueError(f"could not fit the screenshot under {max_bytes} bytes")


def signature(img: Image.Image) -> Image.Image:
    """A tiny greyscale thumbnail used to tell whether the screen changed."""
    return img.convert("L").resize((96, 54), Image.Resampling.BILINEAR)


def difference(a: Image.Image, b: Image.Image) -> float:
    """Mean absolute pixel difference between two signatures, 0-255."""
    if a.size != b.size:
        return 255.0
    return float(ImageStat.Stat(ImageChops.difference(a, b)).mean[0])


@dataclass
class SettleResult:
    image: Image.Image
    changed: bool
    waited: float


def wait_for_settle(
    source: ScreenSource,
    before: Image.Image | None,
    timeout: float,
    interval: float,
    change_threshold: float = 0.6,
    still_threshold: float = 0.3,
    reaction_window: float = 0.35,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    should_abort: Callable[[], bool] = lambda: False,
) -> SettleResult:
    """Wait until the screen stops changing (two matching frames in a row) or `timeout` passes.

    Returns the last frame and whether it differs from `before`. Polls instead of sleeping a fixed time, so fast
    apps cost almost nothing and slow ones get the time they need. If nothing at all has changed after
    `reaction_window` seconds, it stops early: the action most likely had no visible effect.
    """
    start = clock()
    img = source.grab()
    prev = signature(img)
    before_sig = signature(before) if before is not None else None
    while clock() - start < timeout and not should_abort():
        sleep(interval)
        img = source.grab()
        cur = signature(img)
        moved_from_before = before_sig is None or difference(before_sig, cur) > change_threshold
        still = difference(prev, cur) <= still_threshold
        if still and (moved_from_before or clock() - start >= reaction_window):
            break
        prev = cur
    changed = before_sig is None or difference(before_sig, signature(img)) > change_threshold
    return SettleResult(img, changed, clock() - start)
