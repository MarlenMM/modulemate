# Use your own AI API

In the sidebar, choose **Answer engine → Use my API**. Choose the API provider,
enter an exact **Model ID** available to your API account, and enter **Your API
key**. Allow selected study content to be sent, then select **Connect and use
API**. A small synthetic JSON request checks the key, model and basic response
format without sending your library or conversation. API charges may apply.

Once connected, the selected API handles Assistant answers, learning-card
generation/review, and planner extraction/review. The application still chooses
scoped source context, binds citations and dates, checks drafts, and requires
preview/save for cards and events. A successful connection check does not prove
answer quality; inspect the application's sources and previews.

| Provider choice | Protocol and base URL |
|---|---|
| OpenAI | Chat Completions at `https://api.openai.com/v1` |
| Anthropic (Claude) | Native Messages at `https://api.anthropic.com/v1` |
| Google Gemini | Chat Completions compatibility at `https://generativelanguage.googleapis.com/v1beta/openai` |
| Other OpenAI-compatible API | Your Chat Completions base URL; usually ends in `/v1` |

Provider choices do not guess a model or discover models using your key. Use a
text/instruction model that follows JSON instructions; models restricted to a
different API, Azure/Bedrock IAM configurations and arbitrary non-compatible
endpoints are outside this interface. Claude uses its native API and offers an
optional workspace ID for keys that require one.

For an installed Ollama or compatible local server, choose **Other
OpenAI-compatible API**, enter a base such as `http://127.0.0.1:11434/v1` and the
installed model's ID. Loopback permits an empty key. Other endpoints require HTTPS
and a key. Enter a base URL, without `/chat/completions`, embedded credentials,
query parameters or fragments. Requests never follow redirects or reuse a key
at a different provider automatically.

The key lives only in that browser session's server memory. It is excluded from
SQLite, exports, `.env` and shared caches. **Disconnect and forget key** closes
the connection and returns to an empty key form. Switching to **Local model** or
**Excerpts only** pauses API use and preserves the tested connection for returning
to it. A new browser session requires its own key; refresh/reconnect can also
start a new session. Disconnect explicitly to forget a key immediately. The local
workspace itself remains shared between browser sessions.

Legacy `MODULEMATE_AI_BASE_URL`, `MODULEMATE_AI_MODEL` and
`MODULEMATE_AI_API_KEY` environment entries are ignored by the app. Remove old
entries from your private `.env`; use the sidebar for any new connection. No
operator key, shared Grok/Groq option, SDK fallback credential or automatic hosted
fallback is available.

## Limits and recovery

**Maximum response tokens** caps each request between 512 and 8192 tokens; an
individual study/review task may request a smaller budget. Reasoning tokens count
against this limit on APIs that include them. **Reasoning effort** defaults to
the provider's own behavior; select `low` only for a model that supports it to
reduce latency and reasoning token use. Claude uses its provider default.

The transport reuses one connection pool per session, has explicit connect/read/
write limits, bounds request/response sizes, and never retries timeouts, rate
limits or server failures automatically. A compatible API that explicitly rejects
JSON mode or a token-limit parameter gets at most two compatibility adjustments.
Those settings are remembered for the connection. Prompted JSON remains subject
to the same strict application parsing and evidence checks.

| Notice | Action |
|---|---|
| Key rejected, permissions, or model/endpoint not found | Disconnect, check the key's billing/permissions, model ID, endpoint and any required workspace, then reconnect. Further calls are blocked until reconfiguration. |
| Rate limit or quota | Check API billing/quota, wait for the indicated provider cooldown, or select a local engine. No automatic retry incurs more calls. |
| Timeout or service unavailable | Retry after the short cooldown or select a local engine. A stalled call has a 90-second read timeout. |
| Context limit or request too large | Select fewer documents or a smaller topic. |
| Response truncated | Lower reasoning effort where supported, narrow the request, or choose another model. The app rejects partial responses. |
| Invalid JSON, refusal or incomplete answer | Retry, rephrase, or use a compatible text model. No raw provider response is shown or saved. |

The optional CLI smoke check prompts for a key without displaying or saving it:

```sh
uv run --locked python scripts/smoke_ai.py --allow-provider --provider OpenAI --model YOUR_MODEL_ID
```

This explicitly sends only the original fictional Learning Lab material and may
incur API charges. Ordinary tests use mock HTTP responses and never need a key.

Protocol references: [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
[Claude API](https://platform.claude.com/docs/en/api/overview),
[Claude stop reasons](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons),
[Gemini compatibility](https://ai.google.dev/gemini-api/docs/openai).

The conversation evaluator also defaults to local generation. To opt in to
an API for its fictional fixtures, supply `--provider OpenAI --model YOUR_MODEL_ID`
to `scripts/evaluate_conversations.py`. The terminal prompts for the key. A full
suite can send many billable requests.

## Verification

The [evaluation suite](EVALUATION.md) uses simulated HTTP responses for hosted
protocols. They exercise request formatting, explicit key and model selection,
session isolation, error handling, connection disposal and study workflows.
Actual model quality, billing and account permissions depend on the selected
provider. Always review generated answers, cards and events.
