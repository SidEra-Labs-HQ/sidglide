import pytest

from sidglide.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_NVIDIA_MODEL,
    GEMINI_BASE_URL,
    NVIDIA_BASE_URL,
    SPEEDS,
    ConfigError,
    build_endpoints,
    load_settings,
)

KEY = "nvapi-abcdefghijklmnopqrstuvwxyz0123456789"


def test_nvidia_defaults():
    (ep,) = build_endpoints({"NVIDIA_API_KEY": KEY})
    assert ep.name == "nvidia"
    assert ep.base_url == NVIDIA_BASE_URL
    assert ep.model == DEFAULT_NVIDIA_MODEL
    assert ep.has_key


def test_key_never_in_repr():
    (ep,) = build_endpoints({"NVIDIA_API_KEY": KEY})
    assert KEY not in repr(ep)
    s = load_settings({"NVIDIA_API_KEY": KEY})
    assert KEY not in repr(s)


def test_auto_orders_nvidia_then_local():
    eps = build_endpoints({"NVIDIA_API_KEY": KEY, "SIDGLIDE_LOCAL_BASE_URL": "http://127.0.0.1:8080/v1/"})
    assert [e.name for e in eps] == ["nvidia", "local"]
    assert eps[1].base_url == "http://127.0.0.1:8080/v1"  # trailing slash trimmed
    assert eps[1].api_key is None


def test_local_only():
    eps = build_endpoints({"SIDGLIDE_LOCAL_BASE_URL": "http://localhost:11434/v1", "SIDGLIDE_LOCAL_MODEL": "qwen"})
    assert [(e.name, e.model) for e in eps] == [("local", "qwen")]


def test_custom_model_and_base_url():
    (ep,) = build_endpoints({"NVIDIA_API_KEY": KEY, "SIDGLIDE_MODEL": "nvidia/other-vl",
                             "SIDGLIDE_NVIDIA_BASE_URL": "https://proxy.example/v1"})
    assert ep.model == "nvidia/other-vl" and ep.base_url == "https://proxy.example/v1"


def test_nothing_configured_explains_what_to_do():
    with pytest.raises(ConfigError, match="NVIDIA_API_KEY"):
        build_endpoints({})


def test_blank_key_counts_as_missing():
    with pytest.raises(ConfigError):
        build_endpoints({"NVIDIA_API_KEY": "   "})


def test_forced_provider_errors():
    with pytest.raises(ConfigError, match="NVIDIA_API_KEY"):
        build_endpoints({"SIDGLIDE_LOCAL_BASE_URL": "http://x/v1"}, "nvidia")
    with pytest.raises(ConfigError, match="SIDGLIDE_LOCAL_BASE_URL"):
        build_endpoints({"NVIDIA_API_KEY": KEY}, "local")
    with pytest.raises(ConfigError, match="provider"):
        build_endpoints({"NVIDIA_API_KEY": KEY}, "openai")


def test_forced_provider_picks_one():
    env = {"NVIDIA_API_KEY": KEY, "SIDGLIDE_LOCAL_BASE_URL": "http://x/v1"}
    assert [e.name for e in build_endpoints(env, "local")] == ["local"]
    assert [e.name for e in build_endpoints(env, "nvidia")] == ["nvidia"]


def test_bad_url_rejected():
    with pytest.raises(ConfigError, match="http"):
        build_endpoints({"SIDGLIDE_LOCAL_BASE_URL": "localhost:8080"})


def test_settings_from_env():
    s = load_settings({"NVIDIA_API_KEY": KEY, "SIDGLIDE_SPEED": "fast", "SIDGLIDE_MAX_STEPS": "12",
                       "SIDGLIDE_REASONING": "yes", "SIDGLIDE_GRID": "1", "SIDGLIDE_PROVIDER": "nvidia"})
    assert s.speed is SPEEDS["fast"] and s.max_steps == 12 and s.reasoning and s.grid


@pytest.mark.parametrize("env,match", [
    ({"SIDGLIDE_MAX_STEPS": "lots"}, "whole number"),
    ({"SIDGLIDE_MAX_STEPS": "0"}, "between"),
    ({"SIDGLIDE_REASONING": "maybe"}, "true or false"),
    ({"SIDGLIDE_SPEED": "ludicrous"}, "speed"),
])
def test_settings_validation(env, match):
    with pytest.raises(ConfigError, match=match):
        load_settings({"NVIDIA_API_KEY": KEY, **env})


def test_overrides_ignore_none():
    s = load_settings({"NVIDIA_API_KEY": KEY})
    s2 = s.with_overrides(max_steps=None, grid=True)
    assert s2.max_steps == s.max_steps and s2.grid


def test_speed_profiles_are_sane():
    for p in SPEEDS.values():
        assert 256 <= p.max_image_side <= 4096
        assert 1 <= p.jpeg_quality <= 95
        assert p.settle_timeout > p.settle_interval > 0
    assert SPEEDS["fast"].max_image_side <= SPEEDS["default"].max_image_side <= SPEEDS["careful"].max_image_side


GKEY = "AIzaSyTESTKEY-abcdefghijklmnopqrstuvwx"


def test_gemini_defaults():
    (ep,) = build_endpoints({"GEMINI_API_KEY": GKEY})
    assert ep.name == "gemini" and ep.base_url == GEMINI_BASE_URL and ep.model == DEFAULT_GEMINI_MODEL
    assert ep.reasoning_effort == "low" and ep.min_tokens >= 1024
    assert GKEY not in repr(ep)


def test_google_api_key_also_works():
    (ep,) = build_endpoints({"GOOGLE_API_KEY": GKEY})
    assert ep.name == "gemini"


def test_gemini_overrides():
    (ep,) = build_endpoints({"GEMINI_API_KEY": GKEY, "SIDGLIDE_GEMINI_MODEL": "gemini-other",
                             "SIDGLIDE_GEMINI_BASE_URL": "https://proxy.test/v1/", "SIDGLIDE_GEMINI_EFFORT": "Minimal"})
    assert ep.model == "gemini-other" and ep.base_url == "https://proxy.test/v1" and ep.reasoning_effort == "minimal"


def test_gemini_bad_effort():
    with pytest.raises(ConfigError, match="SIDGLIDE_GEMINI_EFFORT"):
        build_endpoints({"GEMINI_API_KEY": GKEY, "SIDGLIDE_GEMINI_EFFORT": "max"})


def test_auto_orders_all_three():
    eps = build_endpoints({"NVIDIA_API_KEY": KEY, "GEMINI_API_KEY": GKEY,
                           "SIDGLIDE_LOCAL_BASE_URL": "http://127.0.0.1:8080/v1"})
    assert [e.name for e in eps] == ["nvidia", "gemini", "local"]


def test_gemini_provider_requires_key():
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        build_endpoints({"NVIDIA_API_KEY": KEY}, "gemini")
    (ep,) = build_endpoints({"NVIDIA_API_KEY": KEY, "GEMINI_API_KEY": GKEY}, "gemini")
    assert ep.name == "gemini"


def test_no_model_message_mentions_gemini():
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        build_endpoints({})
