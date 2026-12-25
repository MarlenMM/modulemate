"""Exercise session isolation and all API-enabled tools through Streamlit widgets."""

import json
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest
from test_planner_ui import PlannerBackend
from test_ui import CardBackend, click, page, widget

from modulemate.db import Database, Store
from modulemate.ingest import parse_upload
from modulemate.providers import CUSTOM_PROVIDER

APP = Path(__file__).resolve().parents[1] / "app.py"
TEST_KEY = "example-private-user-key"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    from modulemate import providers

    monkeypatch.setenv("MODULEMATE_DATA_DIR", str(tmp_path))
    # Even a fully configured operator key must never be offered or used.
    monkeypatch.setenv("MODULEMATE_AI_BASE_URL", "https://old-provider.test/v1")
    monkeypatch.setenv("MODULEMATE_AI_MODEL", "old-model")
    monkeypatch.setenv("MODULEMATE_AI_API_KEY", "old-owner-key")
    store = Store(Database(tmp_path / "modulemate.sqlite3"))
    course = store.create_course("API lab")
    docs = []
    for name, text in [
        ("Cedar.txt", "The Cedar sample is violet."),
        ("Dates.md", "Final exam on November 2, 2026."),
        ("Unselected.txt", "PRIVATE_UNSELECTED_MATERIAL"),
    ]:
        doc, _ = store.add_document(course, parse_upload(name, text.encode(), isolated=False))
        docs.append(doc)
    calls, clients, responses = [], [], []
    original = httpx.Client

    def handler(request):
        body = json.loads(request.content)
        payload = json.loads(body["messages"][-1]["content"])
        calls.append((request, payload))
        if responses:
            return responses.pop(0)
        if "request" in payload:
            result = {"ok": True}
        elif "source_evidence" in payload or "cards_to_review" in payload:
            result = json.loads(CardBackend().complete("", payload))
        elif "candidates" in payload or "events_to_review" in payload:
            result = json.loads(PlannerBackend().complete("", payload))
        elif "draft" in payload:
            result = {"approved": True, "issues": []}
        else:
            result = {
                "status": "answered",
                "basis": "materials",
                "answer": "The Cedar sample is violet. [1]",
                "citations": [{"source_id": 1, "quote": "The Cedar sample is violet."}],
                "followups": [],
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(result)}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            },
        )

    def client(**kwargs):
        result = original(transport=httpx.MockTransport(handler), **kwargs)
        clients.append(result)
        return result

    monkeypatch.setattr(providers.httpx, "Client", client)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    yield app, store, course, docs, calls, clients, responses
    for c in clients:
        c.close()


def select_api(app):
    widget(app.selectbox, "Answer engine").set_value("Use my API").run()
    assert not app.exception


def connect_api(app):
    select_api(app)
    widget(app.text_input, "Model ID").set_value("study-model")
    widget(app.text_input, "Your API key").set_value(TEST_KEY)
    widget(app.checkbox, "Send selected study content to this provider").check()
    click(app, "Connect and use API")


def test_option_always_available_and_old_owner_configuration_ignored(workspace):
    app, _, _, _, calls, _, _ = workspace
    assert widget(app.selectbox, "Answer engine").options == [
        "Local model",
        "Use my API",
        "Excerpts only",
    ]
    assert not any("old-model" in str(e.value) for e in app.caption)
    select_api(app)
    assert widget(app.text_input, "Your API key").value == ""
    field = widget(app.text_input, "Your API key").proto
    assert field.type == field.PASSWORD
    assert calls == []


def test_validation_and_consent_prevent_network_requests(workspace):
    app, _, _, _, calls, _, _ = workspace
    select_api(app)
    click(app, "Connect and use API")
    assert any("Enable sending" in w.value for w in app.warning)
    widget(app.checkbox, "Send selected study content to this provider").check()
    click(app, "Connect and use API")
    assert any("model ID" in w.value for w in app.warning)
    widget(app.text_input, "Model ID").set_value("study-model")
    click(app, "Connect and use API")
    assert any("own API key" in w.value for w in app.warning)
    assert calls == []


def test_provider_changes_forget_draft_credentials_and_consent(workspace):
    app, _, _, _, calls, _, _ = workspace
    select_api(app)
    widget(app.text_input, "Model ID").set_value("study-model")
    widget(app.text_input, "Your API key").set_value(TEST_KEY)
    # Submit once so the form state exists, but do not grant consent.
    click(app, "Connect and use API")
    widget(app.selectbox, "API provider").set_value("Google Gemini").run()
    assert not app.exception
    assert widget(app.text_input, "Your API key").value == ""
    assert widget(app.text_input, "Model ID").value == ""
    assert not widget(app.checkbox, "Send selected study content to this provider").value
    assert calls == []


def test_custom_url_validation_and_loopback_without_key(workspace):
    app, _, _, _, calls, _, _ = workspace
    select_api(app)
    widget(app.selectbox, "API provider").set_value(CUSTOM_PROVIDER).run()
    widget(app.text_input, "Model ID").set_value("local-model")
    widget(app.text_input, "API base URL").set_value("http://remote.test/v1")
    widget(app.checkbox, "Send selected study content to this provider").check()
    click(app, "Connect and use API")
    assert any("HTTPS" in w.value for w in app.warning)
    assert calls == []
    widget(app.text_input, "API base URL").set_value("http://127.0.0.1:11434/v1")
    click(app, "Connect and use API")
    assert len(calls) == 1
    assert "authorization" not in calls[0][0].headers
    assert not any(e.label == "Your API key" for e in app.text_input)


def test_connection_key_is_session_only_reruns_reuse_it_and_disconnect_forgets(workspace):
    app, store, _, _, calls, clients, _ = workspace
    connect_api(app)
    assert len(calls) == 1
    assert calls[0][0].headers["authorization"] == "Bearer " + TEST_KEY
    assert (
        not {"passages", "recent_conversation", "source_evidence", "candidates"}
        & calls[0][1].keys()
    )
    assert any("passed the JSON check" in s.value for s in app.success)
    api = app.session_state["_api_backend"]
    assert "_api_key" not in app.session_state
    for destination in ["Assistant", "Cards", "Planner", "Library"]:
        page(app, destination)
        assert app.session_state["_api_backend"] is api
    assert len(calls) == 1
    exported = json.dumps(store.export())
    assert TEST_KEY not in exported and "old-owner-key" not in exported
    second = AppTest.from_file(APP, default_timeout=30).run()
    select_api(second)
    assert widget(second.text_input, "Your API key").value == ""
    assert "_api_backend" not in second.session_state
    click(app, "Disconnect and forget key")
    assert api.config is None and clients[0].is_closed
    assert "_api_backend" not in app.session_state
    assert widget(app.text_input, "Your API key").value == ""
    assert not widget(app.checkbox, "Send selected study content to this provider").value


def test_api_selection_routes_chat_cards_and_planner_with_document_scope(workspace):
    app, store, course, docs, calls, clients, _ = workspace
    connect_api(app)
    page(app, "Assistant")
    widget(app.multiselect, "Focus on documents (leave empty for all)").set_value([docs[0]]).run()
    app.chat_input[0].set_value("What colour is the Cedar sample?").run()
    assert not app.exception
    assert store.messages(course)[-1]["metadata"]["kind"] == "generated"
    assert store.messages(course)[-1]["sources"][0]["document_id"] == docs[0]
    page(app, "Cards")
    widget(app.radio, "Study tools").set_value("Create cards").run()
    widget(app.multiselect, "Focus on documents (leave empty for all)").set_value([docs[0]]).run()
    click(app, "Generate learning cards")
    assert widget(app.text_area, "Answer · draft 1").value == "violet"
    click(app, "Save selected cards")
    assert store.cards(course)[0]["sources"][0]["document_id"] == docs[0]
    page(app, "Planner")
    widget(app.multiselect, "Focus on documents (leave empty for all)").set_value([docs[1]]).run()
    click(app, "Extract dates")
    assert widget(app.text_input, "Event title").value == "Final exam"
    click(app, "Save selected events")
    assert store.events(course)[0]["start_date"] == "2026-11-02"
    assert any("cards_to_review" in p for _, p in calls)
    assert any("events_to_review" in p for _, p in calls)
    assert all("PRIVATE_UNSELECTED_MATERIAL" not in json.dumps(p) for _, p in calls)
    assert len(clients) == 1
    assert TEST_KEY not in json.dumps(store.export())


def test_switching_to_excerpts_pauses_api_without_losing_tested_connection(workspace):
    app, _, _, docs, calls, _, _ = workspace
    connect_api(app)
    api = app.session_state["_api_backend"]
    widget(app.selectbox, "Answer engine").set_value("Excerpts only").run()
    page(app, "Assistant")
    widget(app.multiselect, "Focus on documents (leave empty for all)").set_value([docs[0]]).run()
    app.chat_input[0].set_value("What colour is the Cedar sample?").run()
    assert not app.exception
    assert len(calls) == 1
    select_api(app)
    assert app.session_state["_api_backend"] is api
    assert len(calls) == 1
    widget(app.selectbox, "Answer engine").set_value("Local model").run()
    assert any("needs setup" in w.value for w in app.info)
    assert len(calls) == 1


def test_failed_connection_never_activates_api_or_displays_provider_error_body(workspace):
    app, _, _, _, calls, clients, responses = workspace
    responses.append(httpx.Response(401, json={"error": {"message": "secret-from-provider"}}))
    connect_api(app)
    assert "_api_backend" not in app.session_state
    assert clients[0].is_closed
    assert any("rejected this API key" in w.value for w in app.warning)
    assert all("secret-from-provider" not in w.value for w in app.warning)
    assert len(calls) == 1


def test_sidebar_setup_names_configured_variant(tmp_path, monkeypatch):
    monkeypatch.setenv("MODULEMATE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MODULEMATE_CHAT_VARIANT", "4b")
    monkeypatch.setenv("MODULEMATE_CHAT_MODEL_DIR", str(tmp_path / "absent"))
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert any("Qwen3.5 4B" in item.value for item in app.markdown)
    assert any("uv run --locked" in item.value for item in app.code)
