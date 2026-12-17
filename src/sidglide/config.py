"""Settings, read from environment variables and command-line flags.

API keys are only ever read from the environment. They are never written to disk and never shown in output.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
# Nemotron Nano 2 VL: a Nemotron vision-language model on NVIDIA's API catalogue (build.nvidia.com).
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-nano-12b-v2-vl"
DEFAULT_LOCAL_MODEL = "local"
# Google's OpenAI-compatible Gemini endpoint. "gemini-flash-latest" is Google's alias for its newest Flash model,
# which has a free tier in Google AI Studio and reads images.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"
GEMINI_EFFORTS = ("minimal", "low", "medium", "high")

PROVIDERS = ("auto", "nvidia", "gemini", "local")


class ConfigError(ValueError):
    """Settings are missing or invalid."""


@dataclass(frozen=True)
class Endpoint:
    """One OpenAI-compatible chat endpoint."""

    name: str
    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    # Sent as reasoning_effort when thinking is off (Gemini). None means the endpoint doesn't take it.
    reasoning_effort: str | None = None
    # Smallest max_tokens to send. Gemini counts its thinking tokens against max_tokens, so a small cap can leave
    # no room for the answer; only tokens actually used are billed or waited for.
    min_tokens: int = 0

    @property
    def has_key(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True)
class SpeedProfile:
    name: str
    max_image_side: int  # longest side of the screenshot sent to the model, in pixels
    jpeg_quality: int
    max_tokens: int
    settle_timeout: float  # seconds to wait for the screen to stop changing after acting
    settle_interval: float
    glide_seconds: float  # how long a visible mouse glide takes; 0 jumps straight there
    type_interval: float  # pause between typed characters


SPEEDS: dict[str, SpeedProfile] = {
    "default": SpeedProfile("default", 1280, 60, 400, 1.5, 0.08, 0.06, 0.0),
    "fast": SpeedProfile("fast", 1024, 50, 300, 0.8, 0.05, 0.0, 0.0),
    "careful": SpeedProfile("careful", 1600, 70, 600, 3.0, 0.15, 0.25, 0.01),
}


@dataclass(frozen=True)
class Settings:
    endpoints: tuple[Endpoint, ...]
    speed: SpeedProfile = SPEEDS["default"]
    max_steps: int = 40
    max_actions_per_step: int = 5
    max_image_bytes: int = 170_000  # NVIDIA's API rejects large inline images; stay under its limit
    request_timeout: float = 60.0
    max_retries: int = 3
    reasoning: bool = False  # Nemotron "thinking" mode: slower, sometimes more accurate
    grid: bool = False  # draw a light coordinate grid on screenshots to help the model aim
    history_steps: int = 8
    temperature: float = 0.1

    def with_overrides(self, **kwargs) -> Settings:
        clean = {k: v for k, v in kwargs.items() if v is not None}
        return replace(self, **clean)


def _int(env: Mapping[str, str], name: str, default: int, lo: int, hi: int) -> int:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}") from exc
    if not lo <= value <= hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}, got {value}")
    return value


def _bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} must be true or false, got {raw!r}")


def _url(raw: str, name: str) -> str:
    url = raw.strip().rstrip("/")
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ConfigError(f"{name} must start with http:// or https://")
    return url


def build_endpoints(env: Mapping[str, str], provider: str = "auto") -> tuple[Endpoint, ...]:
    """Work out which endpoints to use, in the order they should be tried."""
    if provider not in PROVIDERS:
        raise ConfigError(f"provider must be one of {', '.join(PROVIDERS)}, got {provider!r}")

    nvidia: Endpoint | None = None
    key = (env.get("NVIDIA_API_KEY") or "").strip()
    if key:
        nvidia = Endpoint(
            name="nvidia",
            base_url=_url(env.get("SIDGLIDE_NVIDIA_BASE_URL") or NVIDIA_BASE_URL, "SIDGLIDE_NVIDIA_BASE_URL"),
            model=(env.get("SIDGLIDE_MODEL") or DEFAULT_NVIDIA_MODEL).strip(),
            api_key=key,
        )

    gemini: Endpoint | None = None
    gkey = (env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY") or "").strip()
    if gkey:
        effort = (env.get("SIDGLIDE_GEMINI_EFFORT") or "low").strip().lower()
        if effort not in GEMINI_EFFORTS:
            raise ConfigError(f"SIDGLIDE_GEMINI_EFFORT must be one of {', '.join(GEMINI_EFFORTS)}, got {effort!r}")
        gemini = Endpoint(
            name="gemini",
            base_url=_url(env.get("SIDGLIDE_GEMINI_BASE_URL") or GEMINI_BASE_URL, "SIDGLIDE_GEMINI_BASE_URL"),
            model=(env.get("SIDGLIDE_GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip(),
            api_key=gkey,
            reasoning_effort=effort,
            min_tokens=4096,
        )

    local: Endpoint | None = None
    local_url = (env.get("SIDGLIDE_LOCAL_BASE_URL") or "").strip()
    if local_url:
        local = Endpoint(
            name="local",
            base_url=_url(local_url, "SIDGLIDE_LOCAL_BASE_URL"),
            model=(env.get("SIDGLIDE_LOCAL_MODEL") or DEFAULT_LOCAL_MODEL).strip(),
            api_key=(env.get("SIDGLIDE_LOCAL_API_KEY") or "").strip() or None,
        )

    if provider == "nvidia":
        if nvidia is None:
            raise ConfigError("NVIDIA_API_KEY is not set. Set it as an environment variable (see README).")
        return (nvidia,)
    if provider == "gemini":
        if gemini is None:
            raise ConfigError("GEMINI_API_KEY is not set. Get a free key at aistudio.google.com (see README).")
        return (gemini,)
    if provider == "local":
        if local is None:
            raise ConfigError("SIDGLIDE_LOCAL_BASE_URL is not set, e.g. http://127.0.0.1:8080/v1")
        return (local,)

    endpoints = tuple(e for e in (nvidia, gemini, local) if e is not None)
    if not endpoints:
        raise ConfigError(
            "No model is configured. Set NVIDIA_API_KEY (free at build.nvidia.com), GEMINI_API_KEY (free at "
            "aistudio.google.com) or SIDGLIDE_LOCAL_BASE_URL for a local OpenAI-compatible server. See README."
        )
    return endpoints


def load_settings(
    env: Mapping[str, str] | None = None, provider: str | None = None, speed: str | None = None
) -> Settings:
    env = os.environ if env is None else env
    provider = provider or (env.get("SIDGLIDE_PROVIDER") or "auto").strip().lower()
    speed_name = speed or (env.get("SIDGLIDE_SPEED") or "default").strip().lower()
    if speed_name not in SPEEDS:
        raise ConfigError(f"speed must be one of {', '.join(SPEEDS)}, got {speed_name!r}")
    return Settings(
        endpoints=build_endpoints(env, provider),
        speed=SPEEDS[speed_name],
        max_steps=_int(env, "SIDGLIDE_MAX_STEPS", 40, 1, 500),
        max_image_bytes=_int(env, "SIDGLIDE_MAX_IMAGE_BYTES", 170_000, 20_000, 20_000_000),
        request_timeout=float(_int(env, "SIDGLIDE_TIMEOUT", 60, 1, 600)),
        reasoning=_bool(env, "SIDGLIDE_REASONING", False),
        grid=_bool(env, "SIDGLIDE_GRID", False),
    )
