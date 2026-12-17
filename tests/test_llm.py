import json

import httpx
import pytest

from conftest import GEMINI, LOCAL, NV, FakeClock, ScriptedServer, chat_response, make_client
from sidglide.llm import ChatClient, LLMError, redact

MSG = [{"role": "user", "content": "hi"}]


def test_success_sends_openai_shape_and_auth():
    server = ScriptedServer(["hello"])
    client = make_client(server)
    res = client.chat(MSG, max_tokens=50, temperature=0.2)
    assert res.text == "hello" and res.endpoint == "nvidia"
    req = server.requests[0]
    assert req.url == httpx.URL("https://nv.test/v1/chat/completions")
    assert req.headers["authorization"] == f"Bearer {NV.api_key}"
    body = json.loads(req.content)
    assert body["model"] == NV.model and body["max_tokens"] == 50 and body["temperature"] == 0.2
    assert body["messages"] == MSG and body["stream"] is False


def test_local_endpoint_sends_no_auth_header():
    server = ScriptedServer(["ok"])
    make_client(server, endpoints=(LOCAL,)).chat(MSG)
    assert "authorization" not in server.requests[0].headers


def test_retries_429_then_succeeds_honouring_retry_after():
    clock = FakeClock()
    server = ScriptedServer([httpx.Response(429, headers={"retry-after": "2"}, json={"error": "slow down"}),
                             httpx.Response(503), "fine"])
    res = make_client(server, clock=clock).chat(MSG)
    assert res.text == "fine" and len(server.requests) == 3
    assert clock.now - 1000.0 >= 2.0  # waited at least Retry-After


def test_retries_network_errors():
    server = ScriptedServer([httpx.ConnectError("boom"), httpx.ReadTimeout("slow"), "ok"])
    assert make_client(server).chat(MSG).text == "ok"


def test_backoff_is_capped():
    client = ChatClient([NV], max_backoff=3.0, backoff=1.0)
    assert [client._delay(a, None) for a in range(4)] == [1.0, 2.0, 3.0, 3.0]
    assert client._delay(0, "100") == 3.0
    assert client._delay(0, "not-a-number") == 1.0


def test_gives_up_after_max_retries():
    server = ScriptedServer(default=lambda r: httpx.Response(500, json={"error": {"message": "down"}}))
    with pytest.raises(LLMError, match="HTTP 500: down"):
        make_client(server, max_retries=2).chat(MSG)
    assert len(server.requests) == 3


def test_auth_error_not_retried():
    server = ScriptedServer([httpx.Response(401, json={"detail": "Unauthorized"})])
    with pytest.raises(LLMError, match="401"):
        make_client(server).chat(MSG)
    assert len(server.requests) == 1


def test_falls_back_to_local_and_then_prefers_it():
    def handler(request):
        if request.url.host == "nv.test":
            return httpx.Response(401, json={"detail": "bad key"})
        return httpx.Response(200, json=chat_response("from local"))

    server = ScriptedServer(default=handler)
    client = make_client(server, endpoints=(NV, LOCAL))
    assert client.chat(MSG).endpoint == "local"
    assert client.chat(MSG).endpoint == "local"
    hosts = [r.url.host for r in server.requests]
    assert hosts == ["nv.test", "127.0.0.1", "127.0.0.1"]  # nvidia skipped while cooling down


def test_failed_endpoint_retried_after_cooldown():
    clock = FakeClock()
    calls = {"n": 0}

    def handler(request):
        if request.url.host == "nv.test":
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(400, json={"detail": "nope"})
            return httpx.Response(200, json=chat_response("nv back"))
        return httpx.Response(400, json={"detail": "local also broken"})

    client = make_client(ScriptedServer(default=handler), endpoints=(NV, LOCAL), clock=clock, cooldown=10)
    with pytest.raises(LLMError):
        client.chat(MSG)
    clock.sleep(11)
    assert client.chat(MSG).text == "nv back"


def test_error_messages_never_contain_key():
    leaky = httpx.Response(400, json={"error": {"message": f"bad header Bearer {NV.api_key}"}})
    with pytest.raises(LLMError) as info:
        make_client(ScriptedServer([leaky])).chat(MSG)
    assert NV.api_key not in str(info.value)
    assert NV.api_key not in repr(make_client(ScriptedServer()))


def test_redact():
    assert redact("key nvapi-abcdefghijklmnop end") == "key [redacted] end"
    assert redact("Authorization: Bearer abc.def.ghi123") == "Authorization: [redacted]"
    assert redact("nothing here") == "nothing here"


@pytest.mark.parametrize("payload", [
    {"choices": []},
    {"nope": 1},
    {"choices": [{"message": {"content": ""}}]},
    {"choices": [{"message": None}]},
])
def test_bad_response_shapes(payload):
    with pytest.raises(LLMError):
        make_client(ScriptedServer([payload])).chat(MSG)


def test_non_json_body():
    with pytest.raises(LLMError, match="unexpected response"):
        make_client(ScriptedServer([httpx.Response(200, text="<html>oops</html>")])).chat(MSG)


def test_content_parts_and_reasoning_content():
    parts = {"choices": [{"message": {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}}]}
    assert make_client(ScriptedServer([parts])).chat(MSG).text == "ab"
    rc = {"choices": [{"message": {"content": None, "reasoning_content": '{"actions": []}'}}]}
    assert make_client(ScriptedServer([rc])).chat(MSG).text == '{"actions": []}'


def test_extra_body_fields_passed_through():
    server = ScriptedServer(["x"])
    make_client(server).chat(MSG, extra={"top_p": 0.5})
    assert server.bodies()[0]["top_p"] == 0.5


def test_list_models():
    data = {"data": [{"id": "b/model"}, {"id": "a/model"}, {"bad": 1}]}
    server = ScriptedServer([httpx.Response(200, json=data)])
    assert make_client(server).list_models() == ["a/model", "b/model"]
    assert server.requests[0].url.path == "/v1/models"


def test_list_models_error():
    with pytest.raises(LLMError, match="403"):
        make_client(ScriptedServer([httpx.Response(403, text="forbidden")])).list_models()


def test_requires_endpoint():
    with pytest.raises(ValueError):
        ChatClient([])


def test_context_manager_closes():
    with make_client(ScriptedServer(["x"])) as c:
        c.chat(MSG)
    assert all(cl.is_closed for cl in c._clients.values())


def test_reasoning_switch_only_sent_to_local_servers():
    server = ScriptedServer(["a", "b"])
    make_client(server, endpoints=(LOCAL,)).chat(MSG, reasoning=False)
    make_client(server, endpoints=(NV,)).chat(MSG, reasoning=False)
    local_body, nv_body = server.bodies()
    assert local_body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in nv_body


def test_no_reasoning_switch_by_default():
    server = ScriptedServer(["a"])
    make_client(server, endpoints=(LOCAL,)).chat(MSG)
    assert "chat_template_kwargs" not in server.bodies()[0]


def test_gemini_gets_reasoning_effort_and_token_floor():
    server = ScriptedServer(["a", "b", "c"])
    client = make_client(server, endpoints=(GEMINI,))
    client.chat(MSG, max_tokens=300, reasoning=False)
    client.chat(MSG, max_tokens=300, reasoning=True)
    client.chat(MSG, max_tokens=300)
    off, on, default = server.bodies()
    assert off["reasoning_effort"] == "low" and on["reasoning_effort"] == "high"
    assert "reasoning_effort" not in default
    assert off["max_tokens"] == 4096  # Gemini counts thinking against max_tokens
    assert "chat_template_kwargs" not in off
    req = server.requests[0]
    assert req.url == httpx.URL("https://gem.test/v1beta/openai/chat/completions")
    assert req.headers["authorization"] == f"Bearer {GEMINI.api_key}"


def test_other_endpoints_get_no_reasoning_effort():
    server = ScriptedServer(["a", "b"])
    make_client(server, endpoints=(NV,)).chat(MSG, max_tokens=300, reasoning=False)
    make_client(server, endpoints=(LOCAL,)).chat(MSG, max_tokens=300, reasoning=False)
    for body in server.bodies():
        assert "reasoning_effort" not in body and body["max_tokens"] == 300


def test_gemini_falls_back_to_local():
    server = ScriptedServer([httpx.Response(400, json={"error": "bad"}), "local ok"])
    res = make_client(server, endpoints=(GEMINI, LOCAL)).chat(MSG)
    assert res.text == "local ok" and res.endpoint == "local"


def test_redacts_google_keys():
    assert GEMINI.api_key not in redact(f"failed with key {GEMINI.api_key}")
