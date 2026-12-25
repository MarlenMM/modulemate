"""Real HTTP serialization through a mock transport; never use a real account key."""

import json
import time
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest

from modulemate import providers
from modulemate.providers import (
    ANTHROPIC,
    CUSTOM_PROVIDER,
    AIBackend,
    ProviderConfig,
    ProviderError,
    ProviderRateLimit,
)
from modulemate.settings import load_settings

TEST_KEY = "example-session-credential"


def completion(text='{"ok":true}', reason="stop", **extra):
    return {
        "choices": [{"finish_reason": reason, "message": {"content": text}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        **extra,
    }


@pytest.fixture
def connection(monkeypatch):
    original = httpx.Client
    clients, requests = [], []
    replies = []

    def handler(request):
        requests.append(request)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            return reply(request)
        return httpx.Response(200, json=reply)

    def factory(**kwargs):
        assert kwargs["follow_redirects"] is False
        assert kwargs["trust_env"] is False
        assert kwargs["timeout"].connect == 10
        client = original(transport=httpx.MockTransport(handler), **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(providers.httpx, "Client", factory)
    yield requests, replies, clients
    for client in clients:
        client.close()


@pytest.mark.parametrize(
    "provider,host",
    [
        ("OpenAI", "api.openai.com"),
        ("Google Gemini", "generativelanguage.googleapis.com"),
        (CUSTOM_PROVIDER, "example.test"),
    ],
)
def test_explicit_key_and_model_only_bounded_payload_and_connection_reuse(
    connection, monkeypatch, provider, host
):
    requests, replies, clients = connection
    monkeypatch.setenv("OPENAI_API_KEY", "must-never-be-used")
    monkeypatch.setenv("MODULEMATE_AI_API_KEY", "must-never-be-used")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unselected.test")
    backend = AIBackend(
        ProviderConfig(provider, "study-model", TEST_KEY, "https://example.test/v1")
    )
    replies.extend([completion(), completion()])
    assert (
        backend.complete(
            "JSON only",
            {"question": "Check", "_max_tokens": 128, "_response_schema": {"private": True}},
        )
        == '{"ok":true}'
    )
    backend.check_connection()
    assert len(clients) == 1
    request = requests[0]
    assert request.url.host == host
    assert request.url.path.endswith("/chat/completions")
    assert request.headers["authorization"] == "Bearer " + TEST_KEY
    body = json.loads(request.content)
    assert body["model"] == "study-model"
    assert json.loads(body["messages"][1]["content"]) == {"question": "Check"}
    assert body["response_format"] == {"type": "json_object"}
    assert "temperature" not in body
    assert body.get("max_tokens", body.get("max_completion_tokens")) == 128
    assert "study" not in json.loads(requests[1].content)["messages"][1]["content"].replace(
        "study content", ""
    )
    assert backend.last_stats == {
        "finish_reason": "stop",
        "prompt_tokens": 20,
        "completion_tokens": 5,
    }
    assert TEST_KEY not in repr(backend.config)
    backend.close()
    assert clients[0].is_closed
    assert backend.config is None
    with pytest.raises(ProviderError, match="closed"):
        backend.complete("JSON", {})
    assert len(requests) == 2


def test_anthropic_native_protocol_and_text_blocks(connection):
    requests, replies, _ = connection
    backend = AIBackend(
        ProviderConfig(ANTHROPIC, "claude-test", TEST_KEY, workspace_id="wrkspc_test")
    )
    replies.append(
        {
            "stop_reason": "end_turn",
            "content": [
                {"type": "thinking", "thinking": "private"},
                {"type": "text", "text": '{"ok":true}'},
            ],
            "usage": {"input_tokens": 12, "output_tokens": 6},
        }
    )
    backend.check_connection()
    request = requests[0]
    body = json.loads(request.content)
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == TEST_KEY
    assert request.headers["anthropic-version"] == "2026-10-21"
    assert request.headers["anthropic-workspace-id"] == "wrkspc_test"
    assert "authorization" not in request.headers
    assert "system" in body
    assert body["messages"][0]["role"] == "user"
    assert "response_format" not in body
    assert backend.last_stats["prompt_tokens"] == 12


@pytest.mark.parametrize(
    "url",
    [
        "http://remote.test/v1",
        "ftp://example.test/v1",
        "https://user:password@example.test/v1",
        "https://example.test/v1?api_key=private",
        "https://example.test/v1#private",
        "https://example.test/v1/chat/completions",
        "https://example.test/v1/messages",
        "https://example.test:bad/v1",
        "https://example.test:0/v1",
        "https://[invalid/v1",
        "https://exa mple.test/v1",
        "https://example.test\\@other.test/v1",
        "",
    ],
)
def test_invalid_base_urls_fail_before_a_request(url):
    with pytest.raises(ValueError):
        ProviderConfig(CUSTOM_PROVIDER, "model", TEST_KEY, url)


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:11434/v1/", "http://localhost:8080/v1", "http://[::1]:8080/v1"]
)
def test_loopback_server_without_key_and_plain_text(connection, url):
    requests, replies, _ = connection
    backend = AIBackend(ProviderConfig(CUSTOM_PROVIDER, "local-model", base_url=url))
    replies.append(completion("A short answer."))
    assert backend.local and backend.supports_plain_text
    assert backend.complete("Write text", {"_plain_text": True}) == "A short answer."
    assert "authorization" not in requests[0].headers
    assert "response_format" not in json.loads(requests[0].content)


@pytest.mark.parametrize(
    "fields",
    [
        {"api_key": ""},
        {"api_key": "invalid\nkey"},
        {"model": ""},
        {"model": "model with spaces"},
        {"model": TEST_KEY},
        {"max_output_tokens": True},
        {"max_output_tokens": 100_000},
        {"provider": "Unknown"},
        {"reasoning_effort": "invalid"},
        {"workspace_id": "other-provider"},
    ],
)
def test_configuration_validates_without_showing_key(fields):
    with pytest.raises(ValueError) as exc:
        ProviderConfig(**({"provider": "OpenAI", "model": "model", "api_key": TEST_KEY} | fields))
    assert TEST_KEY not in str(exc.value)


def test_saved_environment_is_ignored_even_if_invalid(tmp_path, monkeypatch):
    monkeypatch.setenv("MODULEMATE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MODULEMATE_AI_BASE_URL", "invalid://old-provider")
    monkeypatch.setenv("MODULEMATE_AI_MODEL", "old-model")
    monkeypatch.setenv("MODULEMATE_AI_API_KEY", TEST_KEY)
    assert vars(load_settings()) == {"data_dir": tmp_path}


def test_only_explicit_parameter_errors_retry_and_adapt_for_later_calls(connection):
    requests, replies, _ = connection
    backend = AIBackend(
        ProviderConfig(CUSTOM_PROVIDER, "model", TEST_KEY, "https://example.test/v1")
    )
    replies.extend(
        [
            lambda r: httpx.Response(
                400,
                json={
                    "error": {
                        "message": "response_format is not supported",
                        "param": "response_format",
                    }
                },
            ),
            lambda r: httpx.Response(
                400,
                json={
                    "error": {
                        "message": "max_tokens is unsupported; use max_completion_tokens",
                        "param": "max_tokens",
                    }
                },
            ),
            completion(),
            completion(),
        ]
    )
    backend.check_connection()
    backend.check_connection()
    bodies = [json.loads(r.content) for r in requests]
    assert "response_format" in bodies[0]
    assert "response_format" not in bodies[-1]
    assert "max_tokens" not in bodies[-1]
    assert bodies[-1]["max_completion_tokens"] == 512
    assert len(requests) == 4


@pytest.mark.parametrize(
    "status,message",
    [
        (401, "rejected this API key"),
        (403, "permissions"),
        (404, "not found"),
        (429, "quota"),
        (503, "temporarily unavailable"),
        (400, "rejected the request"),
        (413, "context limit"),
        (307, "redirected"),
    ],
)
def test_errors_are_actionable_sanitized_and_never_retry_or_follow_redirects(
    connection, status, message
):
    requests, replies, _ = connection
    backend = AIBackend(ProviderConfig("OpenAI", "model", TEST_KEY))
    replies.append(
        lambda r: httpx.Response(
            status,
            json={"error": {"message": TEST_KEY, "code": TEST_KEY}},
            headers={"retry-after": "60", "location": "https://unselected.test"},
        )
    )
    with pytest.raises(ProviderError, match=message) as exc:
        backend.check_connection()
    assert TEST_KEY not in str(exc.value)
    assert TEST_KEY not in json.dumps(backend.last_stats)
    assert TEST_KEY not in backend.last_error
    assert len(requests) == 1
    if status in {401, 403, 404, 429, 503}:
        with pytest.raises(ProviderError):
            backend.check_connection()
        assert len(requests) == 1
    if status == 429:
        assert isinstance(exc.value, ProviderRateLimit)
        assert time.monotonic() + 50 < backend.cooldown_until


@pytest.mark.parametrize("error", [httpx.ReadTimeout(TEST_KEY), httpx.ConnectError(TEST_KEY)])
def test_network_errors_do_not_expose_exception_or_retry(connection, error):
    requests, replies, _ = connection
    backend = AIBackend(ProviderConfig("OpenAI", "model", TEST_KEY))
    replies.append(error)
    with pytest.raises(ProviderError) as exc:
        backend.check_connection()
    assert TEST_KEY not in str(exc.value)
    assert exc.value.__suppress_context__
    assert len(requests) == 1


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"choices": []},
        completion(""),
        completion("[]"),
        completion("not JSON"),
        completion('{"ok":true}', "length"),
        completion('{"ok":true}', "content_filter"),
        completion('{"ok":true}', {"unexpected": TEST_KEY}),
        completion("x" * 40_001),
        {"choices": [{"finish_reason": "stop", "message": {"refusal": TEST_KEY, "content": None}}]},
    ],
)
def test_invalid_refused_truncated_and_oversized_answers_are_rejected(connection, data):
    requests, replies, _ = connection
    backend = AIBackend(ProviderConfig("OpenAI", "model", TEST_KEY))
    replies.append(data)
    with pytest.raises(ProviderError) as exc:
        backend.check_connection()
    assert TEST_KEY not in str(exc.value)
    assert len(requests) == 1


def test_single_json_fence_is_normalized_but_wrong_connection_answer_fails(connection):
    _, replies, _ = connection
    backend = AIBackend(ProviderConfig("OpenAI", "model", TEST_KEY))
    replies.extend([completion('```json\n{"ok":true}\n```'), completion('{"ok":"true"}')])
    backend.check_connection()
    with pytest.raises(ProviderError, match="connection check"):
        backend.check_connection()


def test_request_and_response_resource_limits(connection):
    requests, replies, _ = connection
    backend = AIBackend(ProviderConfig("OpenAI", "model", TEST_KEY))
    with pytest.raises(ProviderError, match="too large"):
        backend.complete("JSON", {"question": "x" * providers.MAX_REQUEST_BYTES})
    assert requests == []
    replies.append(lambda r: httpx.Response(200, content=b"x" * (providers.MAX_RESPONSE_BYTES + 1)))
    with pytest.raises(ProviderError, match="too large"):
        backend.check_connection()


def test_retry_header_handles_dates_and_untrusted_numbers():
    assert providers._retry_delay("invalid") == 30
    assert providers._retry_delay("NaN") == 30
    assert providers._retry_delay("Infinity") == 30
    assert providers._retry_delay("-9") == 1
    assert providers._retry_delay("999999999999") == 3600
    later = format_datetime(datetime.now(UTC) + timedelta(seconds=90), usegmt=True)
    assert 85 < providers._retry_delay(later) <= 90


def test_explicit_reasoning_and_output_cap(connection):
    requests, replies, _ = connection
    backend = AIBackend(
        ProviderConfig("OpenAI", "model", TEST_KEY, max_output_tokens=1024, reasoning_effort="low")
    )
    replies.append(completion())
    backend.complete("JSON", {"_max_tokens": 9000})
    body = json.loads(requests[0].content)
    assert body["max_completion_tokens"] == 1024
    assert body["reasoning_effort"] == "low"


def test_arbitrary_backend_error_messages_remain_private():
    assert TEST_KEY not in ProviderError(TEST_KEY).public_message


def test_disconnect_during_request_discards_answer_and_prevents_another_call(connection):
    requests, replies, _ = connection
    backend = AIBackend(ProviderConfig("OpenAI", "model", TEST_KEY))

    def disconnect(request):
        backend.close()
        return httpx.Response(200, json=completion())

    replies.append(disconnect)
    with pytest.raises(ProviderError, match="disconnected"):
        backend.check_connection()
    assert backend.config is None
    with pytest.raises(ProviderError, match="closed"):
        backend.check_connection()
    assert len(requests) == 1


def test_successful_response_cannot_leak_the_session_key(connection):
    _, replies, _ = connection
    backend = AIBackend(ProviderConfig("OpenAI", "model", TEST_KEY))
    replies.append(completion(json.dumps({"answer": TEST_KEY})))
    with pytest.raises(ProviderError, match="credential") as exc:
        backend.complete("JSON", {})
    assert TEST_KEY not in str(exc.value)


def test_short_local_server_dummy_key_does_not_reject_ordinary_prose(connection):
    requests, replies, _ = connection
    backend = AIBackend(
        ProviderConfig(CUSTOM_PROVIDER, "model", "local", "http://127.0.0.1:8587/v1")
    )
    replies.append(completion("The local model explains the selected notes."))
    assert (
        backend.complete("Write prose", {"_plain_text": True})
        == "The local model explains the selected notes."
    )
    assert requests[0].headers["authorization"] == "Bearer local"


@pytest.mark.parametrize("error", [None, [], {"code": [], "param": {}, "message": None}])
def test_malformed_error_envelopes_are_safe(connection, error):
    requests, replies, _ = connection
    backend = AIBackend(ProviderConfig("OpenAI", "model", TEST_KEY))
    replies.append(lambda r: httpx.Response(400, json={"error": error}))
    with pytest.raises(ProviderError):
        backend.check_connection()
    assert len(requests) == 1


def test_deeply_nested_json_is_rejected_without_crashing(connection):
    _, replies, _ = connection
    backend = AIBackend(ProviderConfig("OpenAI", "model", TEST_KEY))
    replies.append(lambda r: httpx.Response(200, content=b"[" * 2000 + b"]" * 2000))
    with pytest.raises(ProviderError, match="invalid response"):
        backend.check_connection()
    replies.append(completion('{"nested":' + "[" * 2000 + "]" * 2000 + "}"))
    with pytest.raises(ProviderError, match="JSON"):
        backend.check_connection()


def test_probe_requires_boolean_true(connection):
    _, replies, _ = connection
    replies.append(completion('{"ok": 1}'))
    backend = AIBackend(ProviderConfig("OpenAI", "model", TEST_KEY))
    with pytest.raises(ProviderError, match="JSON connection check"):
        backend.check_connection()


def test_evaluator_prompts_for_a_session_key_and_closes(monkeypatch, connection):
    import sys

    from scripts import evaluate_conversations, provider_args

    requests, replies, _ = connection
    replies.append(completion('{"ok": true}'))
    monkeypatch.setattr(
        sys, "argv", ["evaluate_conversations.py", "--provider", "OpenAI", "--model", "study-model"]
    )
    monkeypatch.setattr(provider_args.getpass, "getpass", lambda _: TEST_KEY)
    captured = []
    monkeypatch.setattr(
        evaluate_conversations, "evaluate", lambda args, backend: captured.append(backend.backend)
    )
    evaluate_conversations.main()
    assert len(requests) == 1 and requests[0].headers["authorization"] == "Bearer " + TEST_KEY
    assert captured[0].config is None
