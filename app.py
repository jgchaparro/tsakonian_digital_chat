import importlib
import logging
import os
import time
import uuid
from html import escape
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values, load_dotenv
from openai import (APITimeoutError, AuthenticationError, NotFoundError, OpenAI,
                    PermissionDeniedError, RateLimitError)

import micro
import pipeline as pipeline_module
import ui as ui_module


@st.cache_resource(show_spinner=False)
def load_helpers(pipeline_version, ui_version):
    # The Windows watcher can miss helper edits in this accented workspace path.
    # Reload changed helpers without restarting and losing conversation state.
    return importlib.reload(pipeline_module), importlib.reload(ui_module)


load_helpers(Path(pipeline_module.__file__).stat().st_mtime_ns,
             Path(ui_module.__file__).stat().st_mtime_ns)

from pipeline import (DEFAULT_NIM_MODEL, DEFAULT_OLLAMA_MODEL, GEMINI_TEXT_MODELS, KRIKRI_MODEL,
                      PROVIDERS, ask_ollama, ask_openai_compatible, list_gemini_models,
                      list_ollama_models, parse_model_list, provider_key, translate)
from activity_log import clip, log, setup_logging
from orthography import ORTHOGRAPHIES, to_kostakis, to_marneris
from ui import FAVICON, caps, load_texts, render_footer, render_header, render_welcome, translator

# The executable keeps .env and logs next to itself, not among its program files.
env_path = Path(os.environ.get("TSD_CHAT_HOME") or Path(__file__).parent) / ".env"
load_dotenv(env_path)

# Read the local model choice on every rerun. load_dotenv previously copied the
# old choice into os.environ, which otherwise kept it after editing .env.
local_settings = dotenv_values(env_path)
NIM_MODEL = local_settings.get("NIM_MODEL") or os.environ.get("NIM_MODEL", DEFAULT_NIM_MODEL)
NIM_MODELS = parse_model_list(local_settings.get("NIM_MODELS") or os.environ.get("NIM_MODELS"), NIM_MODEL)
# Default and extra models of the API providers; the first is the default.
API_DEFAULTS = {
    "nim": NIM_MODEL,
    **{name: local_settings.get(f"{name.upper()}_MODEL") or os.environ.get(f"{name.upper()}_MODEL")
       or PROVIDERS[name]["default_model"] for name in ("openai", "gemini")},
}
API_MODELS = {"nim": NIM_MODELS, **{
    name: parse_model_list(local_settings.get(PROVIDERS[name]["models_env"])
                           or os.environ.get(PROVIDERS[name]["models_env"]), API_DEFAULTS[name])
    for name in ("openai", "gemini")}}
OLLAMA_CHAT_MODEL = local_settings.get("OLLAMA_CHAT_MODEL") or os.environ.get("OLLAMA_CHAT_MODEL", DEFAULT_OLLAMA_MODEL)
OLLAMA_CHAT_KEEP_ALIVE = os.environ.get("OLLAMA_CHAT_KEEP_ALIVE", os.environ.get("KRIKRI_KEEP_ALIVE", "5m"))
LEONIDA_MODEL = os.environ.get("LEONIDA_MODEL", "leonida")
# Optional hosted translator (OpenAI-style /v1/completions); Ollama is the fallback.
TRANSLATOR_URL = os.environ.get("TRANSLATOR_URL")
TRANSLATOR_TOKEN = os.environ.get("TRANSLATOR_TOKEN") or os.environ.get("HF_TOKEN")
# On Windows "localhost" tries IPv6 first and adds two seconds to every Ollama call.
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").replace(
    "//localhost:", "//127.0.0.1:")
OLLAMA_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "1h")
NIM_MAX_TOKENS = int(os.environ.get("NIM_MAX_TOKENS", "2048"))
NIM_REASONING_EFFORT = os.environ.get("NIM_REASONING_EFFORT", "low")
TRANSLATORS = {"micro": micro.NAME, "ollama": "Leonida 8B (Ollama)",
               **({"endpoint": "Leonida (hosted)"} if TRANSLATOR_URL else {})}
DEFAULT_TRANSLATOR = (local_settings.get("TRANSLATOR") or os.environ.get("TRANSLATOR")
                      or ("endpoint" if TRANSLATOR_URL else "micro"))
DEFAULT_ORTHOGRAPHY = local_settings.get("ORTHOGRAPHY") or os.environ.get("ORTHOGRAPHY", "kostakis")
MODEL_LABELS = {DEFAULT_OLLAMA_MODEL: "Google Gemma 4 E4B", KRIKRI_MODEL: "ILSP KriKri 8B (Greek)"}


@st.cache_data(ttl=30, show_spinner=False)
def installed_ollama_models(base_url, translator_model):
    return list_ollama_models(base_url, exclude=("leonida", translator_model.split(":")[0]))


@st.cache_data(ttl=3600, show_spinner=False)
def gemini_models(api_key):
    return list_gemini_models(api_key)


st.set_page_config(page_title="Tsakonian Digital Chat", page_icon=FAVICON)
texts = load_texts()
setup_logging()
if "log_id" not in st.session_state:
    st.session_state.log_id = uuid.uuid4().hex[:6]
    log.info("[%s] session started", st.session_state.log_id)


def note(message, level=logging.INFO):
    log.log(level, "[%s] %s", st.session_state.log_id, message)


if "ui_lang" not in st.session_state:
    st.session_state.ui_lang = "tsd"
if "show_greek" not in st.session_state:
    st.session_state.show_greek = True
if "orthography" not in st.session_state:
    st.session_state.orthography = DEFAULT_ORTHOGRAPHY if DEFAULT_ORTHOGRAPHY in ORTHOGRAPHIES else "kostakis"
if "translator_backend" not in st.session_state:
    st.session_state.translator_backend = DEFAULT_TRANSLATOR if DEFAULT_TRANSLATOR in TRANSLATORS else "micro"
ORTHOGRAPHY = st.session_state.orthography


def spell(kostakis):
    """Tsakonian text in the orthography the user chose; the models use Kostakis."""
    return to_marneris(kostakis) if ORTHOGRAPHY == "marneris" else kostakis


interface_text = translator(texts, st.session_state.ui_lang)


def t(key):
    if st.session_state.ui_lang == "tsd" and texts["strings"][key].get("tsd"):
        return spell(interface_text(key))
    return interface_text(key)


def new_turn(typed, kostakis=None):
    """A message as typed; for Marneris also in Kostakis, which is sent to the translator."""
    if ORTHOGRAPHY != "marneris":
        return {"tsd_in": typed}
    return {"tsd_in": typed, "tsd_kostakis": kostakis or to_kostakis(typed), "orthography": ORTHOGRAPHY}


def submit():
    """Queue the message before the rerun, so the page is locked while it is answered."""
    typed = st.session_state.message.strip()
    if typed and st.session_state.get("pending_turn") is None:
        note(f"user message: {clip(typed)}")
        st.session_state.pending_turn = new_turn(typed)
        if ORTHOGRAPHY == "marneris":
            note(f"Marneris -> Kostakis: {clip(st.session_state.pending_turn['tsd_kostakis'])}")


def retry():
    pending = st.session_state.pending_turn
    kept = [key for key in ("ell_in", "ell_out", "tsd_out") if key in pending]
    note(f"retry requested; completed stages kept: {', '.join(kept) or 'none'}")
    del pending["error"]


render_header(t, st.context.theme.type)

# A change of setting would restart the reply in progress; only Clear stays active.
busy = st.session_state.get("pending_turn") is not None and "error" not in st.session_state.pending_turn

with st.sidebar:
    st.segmented_control(
        caps(t("language")), list(texts["languages"]), key="ui_lang", required=True,
        format_func=texts["languages"].get, width="stretch", disabled=busy,
    )
    st.segmented_control(
        caps(t("orthography")), list(ORTHOGRAPHIES), key="orthography", required=True,
        format_func=ORTHOGRAPHIES.get, width="stretch", disabled=busy,
    )
    TRANSLATOR = st.selectbox(
        caps(t("translator")), list(TRANSLATORS), key="translator_backend", format_func=TRANSLATORS.get,
        disabled=busy,
    )
    default_backend = local_settings.get("GREEK_BACKEND") or os.environ.get("GREEK_BACKEND", "ollama")
    # Apply edited defaults to open sessions once, while retaining later
    # choices made with the settings controls and all conversation state.
    defaults = (default_backend, OLLAMA_CHAT_MODEL, *API_DEFAULTS.values())
    if st.session_state.get("assistant_defaults") != defaults:
        st.session_state.greek_backend = default_backend
        st.session_state.local_greek_model = OLLAMA_CHAT_MODEL
        for name, default in API_DEFAULTS.items():
            st.session_state[f"{name}_model"] = default
        st.session_state.assistant_defaults = defaults
    backend = st.segmented_control(
        caps(t("assistant")), ["ollama", *PROVIDERS], key="greek_backend", required=True,
        format_func=lambda value: PROVIDERS[value]["label"] if value in PROVIDERS else "Ollama",
        width="stretch", disabled=busy,
    )
    api_key = provider_key(backend, os.environ) if backend in PROVIDERS else None
    if backend == "ollama":
        local_models = list(dict.fromkeys([
            OLLAMA_CHAT_MODEL, DEFAULT_OLLAMA_MODEL, KRIKRI_MODEL,
            *installed_ollama_models(OLLAMA_BASE_URL, LEONIDA_MODEL),
        ]))
        OLLAMA_CHAT_MODEL = st.selectbox(
            caps(t("model")), local_models, key="local_greek_model",
            format_func=lambda value: MODEL_LABELS.get(value, value), disabled=busy,
        )
        st.caption(t("local_caption"))
    else:
        models = API_MODELS[backend]
        if backend == "gemini":
            current = (gemini_models(api_key) if api_key else []) or GEMINI_TEXT_MODELS
            models = list(dict.fromkeys([*models, *current]))
        API_MODEL = st.selectbox(caps(t("model")), models, key=f"{backend}_model", disabled=busy)
        st.caption(t("nim_caption" if backend == "nim" else f"{backend}_caption"))
        if not api_key:
            st.warning(t("missing_key" if backend == "nim" else f"missing_key_{backend}"))
    st.toggle(caps(t("show_greek")), key="show_greek", disabled=busy)
    st.divider()
    if st.button(t("clear"), icon=":material/delete:", width="stretch"):
        note(f"conversation cleared ({len(st.session_state.get('turns', []))} turns)")
        st.session_state.turns = []
        st.session_state.pending_turn = None
        st.rerun()

show_greek = st.session_state.show_greek
waiting = st.session_state.get("pending_turn")
# The placeholder tells why the composer is locked.
if backend in PROVIDERS and not api_key:
    hint = "locked_key"
elif waiting is not None:
    hint = "locked_failed" if "error" in waiting else "locked_busy"
else:
    hint = "placeholder"
locked = hint != "placeholder"
with st.bottom:
    with st.form("composer", clear_on_submit=True, border=False):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.text_input(t("placeholder"), key="message", placeholder=t(hint),
                          label_visibility="collapsed", disabled=locked)
            st.form_submit_button(t("send"), key="send", type="primary", icon=":material/send:",
                                  disabled=locked, on_click=submit)

client = OpenAI(
    base_url=PROVIDERS[backend]["base_url"], api_key=api_key, timeout=60, max_retries=0,
) if backend in PROVIDERS and api_key else None


TRANSLATOR_NAME = micro.NAME if TRANSLATOR == "micro" else LEONIDA_MODEL


def leonida(text, origin, target):
    if TRANSLATOR == "micro":
        return micro.translate(text, origin, target)
    return translate(
        text, origin, target, model=LEONIDA_MODEL,
        base_url=OLLAMA_BASE_URL, keep_alive=OLLAMA_KEEP_ALIVE,
        endpoint_url=TRANSLATOR_URL if TRANSLATOR == "endpoint" else None,
        endpoint_token=TRANSLATOR_TOKEN,
    )


def timed(stage, model, source, call):
    """Run one pipeline stage, logging its input, duration and result or failure."""
    note(f"{stage} [{model}] started: {clip(source)}")
    started = time.perf_counter()
    try:
        result = call()
    except Exception as e:
        note(f"{stage} [{model}] FAILED after {time.perf_counter() - started:.1f}s: {type(e).__name__}: {e}",
             logging.ERROR)
        raise
    note(f"{stage} [{model}] done in {time.perf_counter() - started:.1f}s: {clip(result)}")
    return result


def show_turn(turn):
    show_user_message(turn)
    with st.chat_message("assistant", avatar=FAVICON):
        show_message_text(spell(turn["tsd_out"]), turn["ell_out"], role="assistant")


def show_greek_translation(slot, text, role="user"):
    if show_greek:
        slot.markdown(
            f'<div class="{role}-greek-translation" lang="el">{escape(text)}</div>',
            unsafe_allow_html=True,
        )


def show_message_text(text, greek_text=None, *, role):
    # Both speakers use the same text layout and translation spacing.
    with st.container(gap=None):
        # Plain text: chat messages must not be read as Markdown or LaTeX.
        st.text(text)
        greek_slot = st.empty()
        if greek_text is not None:
            show_greek_translation(greek_slot, greek_text, role=role)
    return greek_slot


def show_user_message(turn):
    with st.chat_message("user"):
        # Shown as typed, unless the orthography has been changed since.
        same = turn.get("orthography", "kostakis") == ORTHOGRAPHY
        text = turn["tsd_in"] if same else spell(turn.get("tsd_kostakis", turn["tsd_in"]))
        return show_message_text(text, turn.get("ell_in"), role="user")


if "turns" not in st.session_state:
    st.session_state.turns = []
if "pending_turn" not in st.session_state:
    st.session_state.pending_turn = None

for turn in st.session_state.turns:
    show_turn(turn)

if not st.session_state.turns and st.session_state.pending_turn is None:
    starter = render_welcome(texts, t, st.session_state.ui_lang, show_greek, spell)
    if starter:
        # The stored Greek is the exact source of the phrase, so it needs no translating.
        note(f"starter clicked: {clip(starter['tsd'])}")
        st.session_state.pending_turn = {**new_turn(spell(starter["tsd"]), starter["tsd"]), "ell_in": starter["ell"]}
        st.rerun()

pending = st.session_state.pending_turn
if pending is not None:
    greek_slot = show_user_message(pending)
    with st.chat_message("assistant", avatar=FAVICON):
        # A retry empties this slot at once, so no old button stays clickable.
        failure = st.empty()
        run_turn = "error" not in pending
        if "error" in pending:
            with failure.container():
                st.error(pending["error"])
                retry_column, discard_column = st.columns(2)
                retry_column.button(t("retry"), type="primary", on_click=retry)
                if discard_column.button(t("discard")):
                    note("failed turn discarded")
                    st.session_state.pending_turn = None
                    st.rerun()
                if "ell_in" in pending:
                    with st.expander(t("completed_steps"), expanded=True):
                        st.markdown("**1. Leonida (Tsakonian → Greek)**")
                        st.text(pending["ell_in"])
                        if "ell_out" in pending:
                            st.markdown(f"**2. {pending.get('greek_model', 'Assistant')} (Greek reply)**")
                            st.text(pending["ell_out"])

        if run_turn:
            reply_model = API_MODEL if backend in PROVIDERS else OLLAMA_CHAT_MODEL
            note(f"turn started (history {len(st.session_state.turns)} turns, reply assistant "
                 f"{backend}/{reply_model}, translator {TRANSLATOR_NAME})")
            turn_started = time.perf_counter()
            stage = t("status_thinking" if "ell_in" in pending else "status_to_greek")
            try:
                # Save each result immediately. A retry skips completed stages.
                with st.status(stage, expanded=False) as status:
                    if TRANSLATOR == "micro" and not micro.is_ready():
                        status.update(label=t("status_model"))
                        micro.download(progress=status.write)
                        status.update(label=stage)
                    if "ell_in" not in pending:
                        source = pending.get("tsd_kostakis", pending["tsd_in"])
                        pending["ell_in"] = timed(
                            "Tsakonian → Greek", TRANSLATOR_NAME, source,
                            lambda: leonida(source, "Tsakonian", "Greek"))
                        show_greek_translation(greek_slot, pending["ell_in"])
                    else:
                        note(f"Tsakonian → Greek skipped, stored Greek: {clip(pending['ell_in'])}")
                    stage = t("status_thinking")
                    status.update(label=stage)
                    if "ell_out" not in pending:
                        if backend == "ollama":
                            pending["ell_out"] = timed(
                                "Greek reply", f"ollama/{OLLAMA_CHAT_MODEL}", pending["ell_in"],
                                lambda: ask_ollama(
                                    st.session_state.turns, pending["ell_in"], model=OLLAMA_CHAT_MODEL,
                                    base_url=OLLAMA_BASE_URL, keep_alive=OLLAMA_CHAT_KEEP_ALIVE,
                                ))
                            pending["greek_model"] = OLLAMA_CHAT_MODEL
                        else:
                            if client is None:
                                raise ValueError(t("missing_key" if backend == "nim" else f"missing_key_{backend}"))
                            pending["ell_out"] = timed(
                                "Greek reply", f"{backend}/{API_MODEL}", pending["ell_in"],
                                lambda: ask_openai_compatible(
                                    client, API_MODEL, st.session_state.turns, pending["ell_in"],
                                    provider=backend, max_tokens=NIM_MAX_TOKENS,
                                    reasoning_effort=NIM_REASONING_EFFORT,
                                ))
                            pending["greek_model"] = API_MODEL
                    else:
                        note(f"Greek reply skipped, stored reply: {clip(pending['ell_out'])}")
                    stage = t("status_to_tsd")
                    status.update(label=stage)
                    if "tsd_out" not in pending:
                        pending["tsd_out"] = timed(
                            "Greek → Tsakonian", TRANSLATOR_NAME, pending["ell_out"],
                            lambda: leonida(pending["ell_out"], "Greek", "Tsakonian"))
                    status.update(label=t("status_done"), state="complete")
            except APITimeoutError:
                note("turn stopped: the reply service timed out; completed stages are saved", logging.WARNING)
                pending["error"] = t("error_timeout")
                st.rerun()
            except Exception as e:
                note(f"turn stopped at '{stage.rstrip('…')}' ({type(e).__name__}: {e}); completed stages are saved", logging.WARNING)
                # Common API failures get an explanation instead of the raw response; the log keeps it.
                known = {NotFoundError: "error_model", AuthenticationError: "error_key",
                         PermissionDeniedError: "error_key", RateLimitError: "error_rate"}.get(type(e))
                pending["error"] = t(known) if known else f"{t('error_failed')} {stage.rstrip('…')}. {e}"
                st.rerun()
            note(f"turn complete in {time.perf_counter() - turn_started:.1f}s; Tsakonian reply: "
                 f"{clip(pending['tsd_out'])}")
            st.session_state.turns.append(pending.copy())
            st.session_state.pending_turn = None
            st.rerun()

render_footer(t)
