"""Session-owned providers with bounded requests and no environment credentials.

Transport adapts API protocols only. The assistant, cards and planner continue to
own source selection, parsing, evidence validation and bounded factual review.
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
import threading
import time
import weakref
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import httpx

from modulemate.generation import GenerationError

PROVIDERS = {
    "OpenAI": "https://api.openai.com/v1",
    "Anthropic (Claude)": "https://api.anthropic.com/v1",
    "Google Gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "Other OpenAI-compatible API": "",
}
CUSTOM_PROVIDER = "Other OpenAI-compatible API"
ANTHROPIC = "Anthropic (Claude)"
MAX_REQUEST_BYTES = 160_000
MAX_RESPONSE_BYTES = 256_000
MAX_TEXT_CHARACTERS = 40_000
RATE_LIMIT_NOTICE = (
    "The provider's rate limit or quota was reached. Wait before retrying, check your API billing, "
    "or select the local model."
)


def is_loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_base_url(value):
    """Never allow keys in URLs, remote plaintext, or a completion URL as a base."""
    if not isinstance(value, str):
        raise ValueError("Enter the provider's API base URL.")
    value = value.strip().rstrip("/")
    try:
        parsed = urlsplit(value)
        port = parsed.port
        valid = (
            0 < len(value) <= 2048
            and not re.search(r"[\s\\\x00-\x1f\x7f]", value)
            and parsed.scheme in {"https", "http"}
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
            and not parsed.query
            and not parsed.fragment
            and "?" not in value
            and "#" not in value
            and (port is None or 0 < port <= 65535)
        )
    except ValueError:
        valid = False
    if valid:
        try:
            httpx.URL(value)
        except (httpx.InvalidURL, UnicodeError):
            valid = False
    if not valid:
        raise ValueError("Enter a valid API base URL without credentials, a query or a fragment.")
    if parsed.scheme == "http" and not is_loopback(parsed.hostname):
        raise ValueError("Remote AI providers must use HTTPS. HTTP is allowed only on loopback.")
    if parsed.path.lower().endswith(("/chat/completions", "/responses", "/messages")):
        raise ValueError(
            "Enter the API base URL, usually ending in /v1, without a completion path."
        )
    return value


@dataclass(frozen=True)
class ProviderConfig:
    provider: str
    model: str
    api_key: str = field(default="", repr=False)
    base_url: str = ""
    max_output_tokens: int = 4096
    reasoning_effort: str = ""
    workspace_id: str = ""

    def __post_init__(self):
        if self.provider not in PROVIDERS:
            raise ValueError("Choose a supported API provider.")
        model = self.model.strip()
        key = self.api_key.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/@+\-]{0,199}", model):
            raise ValueError(
                "Enter a model ID from your provider (up to 200 characters, no spaces)."
            )
        base = validate_base_url(PROVIDERS[self.provider] or self.base_url)
        if key and (len(key) > 4096 or re.search(r"[^\x21-\x7e]", key) or key == model):
            raise ValueError("Enter an API key without spaces or control characters.")
        if key and len(key) >= 8 and key in base:
            raise ValueError("Keep your API key out of the API base URL; use the password field.")
        if not key and not is_loopback(urlsplit(base).hostname):
            raise ValueError("Enter your own API key for this provider.")
        if type(self.max_output_tokens) is not int or not 512 <= self.max_output_tokens <= 8192:
            raise ValueError("The response token limit must be between 512 and 8192.")
        if self.reasoning_effort not in {"", "low", "medium", "high"}:
            raise ValueError("Choose a supported reasoning effort.")
        if self.provider == ANTHROPIC and self.reasoning_effort:
            raise ValueError("Use the provider default for Claude reasoning.")
        if self.workspace_id and (
            self.provider != ANTHROPIC
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", self.workspace_id)
        ):
            raise ValueError("Enter a valid Anthropic workspace ID, or leave it empty.")
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "api_key", key)
        object.__setattr__(self, "base_url", base)

    @property
    def local(self):
        return is_loopback(urlsplit(self.base_url).hostname)

    @property
    def host(self):
        return urlsplit(self.base_url).netloc


class ProviderError(GenerationError):
    """An arbitrary backend exception is private unless explicitly marked safe."""

    public_message = "The conversational model was unavailable or its answer failed validation."

    @classmethod
    def safe(cls, message):
        error = cls(message)
        error.public_message = message
        return error


class ProviderRateLimit(ProviderError):
    pass


def _count(value):
    return value if type(value) is int and 0 <= value <= 1_000_000_000 else None


def _retry_delay(value):
    try:
        delay = float(value)
    except (ValueError, TypeError):
        try:
            delay = (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            delay = 30
    return min(3600, max(1, delay)) if math.isfinite(delay) else 30


class AIBackend:
    """One connection pool and rate-limit state per browser session, never cached globally."""

    # Keep the existing hosted one-call answer/evidence path. It receives the same
    # typed envelopes and source checks as before; local servers may write prose first.
    def __init__(self, config: ProviderConfig):
        self.config = config
        self.label = f"{config.model} · {config.host}"
        self.local = config.local
        self.supports_plain_text = self.local
        self.last_stats = {}
        self.last_error = ""
        self.cooldown_until = 0.0
        self._blocked = False
        self._closed = False
        self._client = None
        self._finalizer = None
        self._lock = threading.Lock()
        self._json_mode = True
        self._token_parameter = (
            "max_completion_tokens" if config.provider == "OpenAI" else "max_tokens"
        )

    def close(self):
        self._closed = True
        if self._finalizer is not None:
            self._finalizer()
        self._client = None
        # Explicit disconnect also drops the key from any remaining backend reference.
        self.config = None

    def _http(self):
        if self._closed:
            raise ProviderError.safe(
                "This API connection is closed. Connect again with your own key."
            )
        if self._client is None:
            self._client = httpx.Client(
                timeout=httpx.Timeout(90, connect=10, write=15, pool=5),
                limits=httpx.Limits(max_connections=2, max_keepalive_connections=1),
                follow_redirects=False,
                trust_env=False,
            )
            self._finalizer = weakref.finalize(self, self._client.close)
        return self._client

    def _request(self, body, config):
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        if len(encoded) > MAX_REQUEST_BYTES:
            raise ProviderError.safe("The AI request is too large. Focus on fewer documents.")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if config.provider == ANTHROPIC:
            headers["x-api-key"] = config.api_key
            headers["anthropic-version"] = "2026-10-21"
            if config.workspace_id:
                headers["anthropic-workspace-id"] = config.workspace_id
            endpoint = "/messages"
        else:
            if config.api_key:
                headers["Authorization"] = "Bearer " + config.api_key
            endpoint = "/chat/completions"
        with self._http().stream(
            "POST", config.base_url + endpoint, headers=headers, content=encoded
        ) as response:
            raw = bytearray()
            for chunk in response.iter_bytes(chunk_size=16_384):
                raw.extend(chunk)
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise ProviderError.safe("The provider response was too large to use safely.")
            try:
                data = json.loads(raw)
            except (ValueError, UnicodeError, RecursionError):
                data = None
            return response.status_code, response.headers, data

    def _compatibility_retry(self, status, data, body):
        """Retry only explicit parameter rejections, never an ambiguous failure/charge."""
        if status not in {400, 422} or not isinstance(data, dict):
            return False
        error = data.get("error", data)
        if not isinstance(error, dict):
            return False
        message = str(error.get("message", "")).lower()
        code = error.get("code")
        code = code if isinstance(code, str) else ""
        param = error.get("param")
        if code not in {"unsupported_parameter", "unknown_parameter"} and not re.search(
            r"unsupported|not supported|not support|unknown|unrecognized|not permitted|not available",
            message,
        ):
            return False
        if "response_format" in body and (
            param == "response_format" or "response_format" in message
        ):
            self._json_mode = False
            body.pop("response_format")
            return True
        if self._token_parameter in body and (
            param == self._token_parameter or self._token_parameter in message
        ):
            alternate = (
                "max_tokens"
                if self._token_parameter == "max_completion_tokens"
                else "max_completion_tokens"
            )
            if alternate in message or code in {"unsupported_parameter", "unknown_parameter"}:
                body[alternate] = body.pop(self._token_parameter)
                self._token_parameter = alternate
                return True
        return False

    def _http_error(self, status, headers, data):
        self.last_stats = {"status": status}
        self._blocked = status in {401, 403, 404}
        if status == 429:
            self.cooldown_until = time.monotonic() + _retry_delay(headers.get("retry-after"))
            raise ProviderRateLimit.safe(RATE_LIMIT_NOTICE)
        if status >= 500:
            self.cooldown_until = time.monotonic() + 10
            raise ProviderError.safe(
                "The AI provider is temporarily unavailable. Retry shortly or select the local model."
            )
        if status == 401:
            raise ProviderError.safe(
                "The provider rejected this API key. Disconnect and enter a valid key."
            )
        if status == 403:
            raise ProviderError.safe(
                "This API key cannot access the model. Check its permissions, billing or workspace."
            )
        if status == 404:
            raise ProviderError.safe(
                "The model or API endpoint was not found. Check the model ID and API base URL."
            )
        if 300 <= status < 400:
            raise ProviderError.safe(
                "The API redirected the request. Check the API base URL; credentials were not forwarded."
            )
        if status == 413:
            raise ProviderError.safe(
                "The provider's context limit was exceeded. Focus on fewer documents."
            )
        error = data.get("error", {}) if isinstance(data, dict) else {}
        code = error.get("code") if isinstance(error, dict) else None
        code = code if isinstance(code, str) else ""
        if code in {"context_length_exceeded", "request_too_large", "too_many_tokens"}:
            raise ProviderError.safe(
                "The provider's context limit was exceeded. Focus on fewer documents."
            )
        raise ProviderError.safe(
            "The provider rejected the request. Check the model, endpoint and advanced API settings."
        )

    def _text(self, data, plain, config):
        if not isinstance(data, dict):
            raise ProviderError.safe(
                "The provider returned an invalid response. Check the API base URL."
            )
        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        if config.provider == ANTHROPIC:
            reason = data.get("stop_reason")
            blocks = data.get("content")
            if reason != "end_turn" or not isinstance(blocks, list):
                self._incomplete(reason)
            text = "".join(
                b["text"]
                for b in blocks
                if isinstance(b, dict)
                and b.get("type") == "text"
                and isinstance(b.get("text"), str)
            )
            prompt_tokens, completion_tokens = usage.get("input_tokens"), usage.get("output_tokens")
        else:
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ProviderError.safe(
                    "The provider returned no answer. Check the model and API base URL."
                )
            choice = choices[0]
            reason = choice.get("finish_reason")
            if reason != "stop":
                self._incomplete(reason)
            message = choice.get("message")
            text = message.get("content") if isinstance(message, dict) else None
            if isinstance(message, dict) and message.get("refusal"):
                raise ProviderError.safe(
                    "The AI provider declined this request. Try rephrasing it."
                )
            prompt_tokens, completion_tokens = (
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
            )
        self.last_stats = {
            "finish_reason": "stop",
            "prompt_tokens": _count(prompt_tokens),
            "completion_tokens": _count(completion_tokens),
        }
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_CHARACTERS:
            raise ProviderError.safe(
                "The provider returned empty or oversized answer text. Retry or use another model."
            )
        # Short dummy tokens on local servers (e.g. "local") also occur in
        # ordinary prose. Detect reflected credentials without rejecting that prose.
        if len(config.api_key) >= 8 and config.api_key in text:
            raise ProviderError.safe(
                "The provider response contained a credential and was discarded. Check the provider or choose another endpoint."
            )
        if not plain:
            fence = re.fullmatch(r"\s*```(?:json)?\s*\n([\s\S]*?)\n```\s*", text)
            text = fence[1] if fence else text
            try:
                parsed = json.loads(text)
                if not isinstance(parsed, dict):
                    raise ValueError
            except (ValueError, TypeError, RecursionError):
                raise ProviderError.safe(
                    "The model did not return the required JSON object. Retry or choose a model with structured output support."
                ) from None
        return text.strip()

    @staticmethod
    def _incomplete(reason):
        reason = reason if isinstance(reason, str) else ""
        if reason in {"length", "max_tokens", "model_context_window_exceeded"}:
            raise ProviderError.safe(
                "The model reached its response limit. Reduce reasoning effort, narrow the selection, or choose another model."
            )
        if reason in {"content_filter", "refusal"}:
            raise ProviderError.safe("The AI provider declined this request. Try rephrasing it.")
        raise ProviderError.safe(
            "The provider did not finish a complete text answer. Retry or choose another model."
        )

    def complete(self, system: str, payload: dict) -> str:
        if not self._lock.acquire(timeout=2):
            raise ProviderError.safe(
                "The API model is busy. Wait for the current request to finish."
            )
        try:
            config = self.config
            if self._closed or config is None:
                raise ProviderError.safe(
                    "This API connection is closed. Connect again with your own key."
                )
            if self._blocked:
                raise ProviderError.safe(self.last_error)
            if time.monotonic() < self.cooldown_until:
                if self.last_error == RATE_LIMIT_NOTICE:
                    raise ProviderRateLimit.safe(self.last_error)
                raise ProviderError.safe(self.last_error)
            self.last_stats = {}
            requested = payload.get("_max_tokens", config.max_output_tokens)
            if type(requested) is not int:
                raise ProviderError.safe("The AI request has an invalid response token budget.")
            limit = min(config.max_output_tokens, max(64, requested))
            plain = bool(payload.get("_plain_text"))
            user = json.dumps(
                {k: v for k, v in payload.items() if not k.startswith("_")}, ensure_ascii=False
            )
            if not plain:
                system += "\nReturn only one valid JSON object. Do not wrap it in Markdown fences."
            if config.provider == ANTHROPIC:
                body = {
                    "model": config.model,
                    "system": system,
                    "messages": [{"role": "user", "content": user}],
                    "max_tokens": limit,
                }
            else:
                body = {
                    "model": config.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    self._token_parameter: limit,
                }
                if not plain and self._json_mode:
                    body["response_format"] = {"type": "json_object"}
                if config.reasoning_effort:
                    body["reasoning_effort"] = config.reasoning_effort
            # At most two explicit compatibility adjustments. No retry of failed
            # generations, auth errors, rate limits, timeouts or server failures.
            for attempt in range(3):
                status, headers, data = self._request(body, config)
                if self._closed:
                    raise ProviderError.safe(
                        "This API connection was disconnected before the answer finished. Reconnect or select the local model."
                    )
                if not 200 <= status < 300:
                    if (
                        config.provider != ANTHROPIC
                        and attempt < 2
                        and self._compatibility_retry(status, data, body)
                    ):
                        continue
                    self._http_error(status, headers, data)
                result = self._text(data, plain, config)
                self.last_error = ""
                return result
            raise ProviderError.safe("The provider could not accept a compatible request.")
        except httpx.TimeoutException:
            self.last_error = "The AI request timed out. Retry or select the local model."
            self.cooldown_until = time.monotonic() + 5
            raise ProviderError.safe(self.last_error) from None
        except (httpx.HTTPError, httpx.InvalidURL):
            self.last_error = "Could not connect to the AI provider. Check the API base URL and network connection."
            self.cooldown_until = time.monotonic() + 5
            raise ProviderError.safe(self.last_error) from None
        except RuntimeError:
            self.last_error = (
                "The API connection was closed before the request finished. Connect again or select the local model."
                if self._closed
                else "The API request could not finish. Reconnect or select another model."
            )
            raise ProviderError.safe(self.last_error) from None
        except ProviderError as exc:
            self.last_error = exc.public_message
            raise
        finally:
            self._lock.release()

    def check_connection(self):
        result = self.complete(
            'Connection check. Return exactly {"ok":true}.',
            {
                "request": "Confirm this API connection without using any study content.",
                "_max_tokens": 512,
            },
        )
        reply = json.loads(result)
        if set(reply) != {"ok"} or reply["ok"] is not True:
            raise ProviderError.safe(
                "The model could not complete the JSON connection check. Check the model ID or choose another model."
            )
