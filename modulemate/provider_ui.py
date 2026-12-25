"""Choose a local engine or explicitly connect a user's session-owned API."""

from __future__ import annotations

import streamlit as st

from modulemate import generation
from modulemate.providers import (
    ANTHROPIC,
    CUSTOM_PROVIDER,
    PROVIDERS,
    AIBackend,
    ProviderConfig,
    ProviderError,
)

API_BACKEND_KEY = "_api_backend"
_DRAFT_KEYS = (
    "_api_key",
    "_api_model",
    "_api_url",
    "_api_consent",
    "_api_limit",
    "_api_reasoning",
    "_api_workspace",
)


def forget_api():
    """Widget callback: dispose the connection before Streamlit recreates inputs."""
    backend = st.session_state.pop(API_BACKEND_KEY, None)
    if backend is not None:
        backend.close()
    for key in _DRAFT_KEYS:
        st.session_state.pop(key, None)
    st.session_state.pop("_api_connected", None)


def _api_form():
    provider = st.selectbox(
        "API provider", list(PROVIDERS), key="_api_provider", on_change=forget_api
    )
    st.caption(
        "Your key stays in this browser session's server memory. It is not saved to your library or exports. "
        "Disconnect to forget it; a new session needs the key again."
    )
    with st.form("connect_own_api"):
        model = st.text_input(
            "Model ID",
            max_chars=200,
            key="_api_model",
            placeholder="Enter a text model ID from your provider",
        )
        if provider == CUSTOM_PROVIDER:
            base_url = st.text_input(
                "API base URL",
                key="_api_url",
                max_chars=2048,
                placeholder="https://your-provider.example/v1",
                help="Use an OpenAI-compatible Chat Completions endpoint. HTTP is allowed only for a loopback server, such as http://127.0.0.1:11434/v1.",
            )
        else:
            base_url = PROVIDERS[provider]
            st.caption("API endpoint: " + base_url)
        key = st.text_input(
            "Your API key",
            type="password",
            max_chars=4096,
            key="_api_key",
            help="Use a key for your own API account. A local loopback server may leave this empty.",
        )
        with st.expander("Advanced API settings"):
            limit = st.number_input(
                "Maximum response tokens",
                min_value=512,
                max_value=8192,
                value=4096,
                step=512,
                key="_api_limit",
                help="Caps each API response, including reasoning tokens where the provider counts them. Source checks may use additional bounded requests.",
            )
            if provider == ANTHROPIC:
                workspace = st.text_input(
                    "Anthropic workspace ID (optional)",
                    key="_api_workspace",
                    max_chars=200,
                    help="Only needed when your API key requires an explicit workspace.",
                )
                effort = ""
            else:
                effort = st.selectbox(
                    "Reasoning effort",
                    ["Provider default", "low", "medium", "high"],
                    key="_api_reasoning",
                    help="Leave the default unless your model supports this parameter. Low effort can reduce latency and token use for reasoning models.",
                )
                effort = "" if effort == "Provider default" else effort
                workspace = ""
        consent = st.checkbox(
            "Send selected study content to this provider",
            key="_api_consent",
            help="While Use my API is selected, this provider receives your questions, selected excerpts, relevant recent conversation, and draft/source reviews for chat, cards and planner extraction.",
        )
        st.caption(
            "Connecting sends one small test prompt with no study material. Your provider's API charges and limits apply."
        )
        connect = st.form_submit_button("Connect and use API", type="primary")
    if connect:
        if not consent:
            st.warning("Enable sending selected study content before connecting your API.")
            return None
        backend = None
        try:
            config = ProviderConfig(
                provider,
                model,
                key,
                base_url,
                max_output_tokens=int(limit),
                reasoning_effort=effort,
                workspace_id=workspace,
            )
            backend = AIBackend(config)
            with st.spinner("Checking your key and model without study content…"):
                backend.check_connection()
        except (ValueError, ProviderError) as exc:
            if backend is not None:
                backend.close()
            st.warning(exc.public_message if isinstance(exc, ProviderError) else str(exc))
        else:
            st.session_state[API_BACKEND_KEY] = backend
            st.session_state["_api_connected"] = True
            st.rerun()
    return None


def engine_panel():
    ready = generation.chat_status() == "ready"
    selected = st.selectbox(
        "Answer engine",
        ["Local model", "Use my API", "Excerpts only"],
        index=0 if ready else 2,
        key="answer_engine",
    )
    api = st.session_state.get(API_BACKEND_KEY)
    backend = None
    if selected == "Use my API":
        if api is not None:
            # Remove the password widget's draft as soon as the tested backend owns it.
            # Hidden widgets are not used to retain credentials between reruns.
            for key in _DRAFT_KEYS:
                st.session_state.pop(key, None)
            if st.session_state.pop("_api_connected", False):
                st.success("Your API connection passed the JSON check.")
            st.text(api.config.provider + " · " + api.config.model)
            st.caption("Requests go to " + api.config.host + " while Use my API is selected.")
            if api.last_error:
                st.warning(api.last_error)
            st.button("Disconnect and forget key", on_click=forget_api)
            backend = api
        else:
            _api_form()
            st.caption(
                "API is not connected. Excerpt mode is active until the connection check succeeds."
            )
    else:
        if selected == "Local model" and ready:
            backend = generation.local_backend()
            st.caption("Local generation · Your materials stay on this computer.")
        elif selected == "Local model":
            st.info("The local conversational model needs setup. Excerpt mode is active.")
        if api is not None:
            st.caption("Your API connection is paused while this engine is selected.")
            st.button("Disconnect and forget key", on_click=forget_api)
        else:
            # Leaving an unfinished form must not retain a hidden password draft.
            for key in _DRAFT_KEYS:
                st.session_state.pop(key, None)
    if not ready and selected != "Use my API":
        with st.expander("Set up a local conversational model"):
            st.write(
                f"On Apple Silicon, prepare {generation.chat_model_name()} once. It runs offline after setup."
            )
            st.code(
                "uv sync --locked --extra ml --extra local\nuv run --locked --extra ml --extra local python scripts/prepare_chat_model.py"
            )
            st.caption(
                "Local model: "
                + generation.chat_status()
                + ". Other computers can use a compatible local server through Use my API."
            )
    return backend
