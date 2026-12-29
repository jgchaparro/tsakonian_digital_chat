import importlib
import logging
import os
import time
import uuid
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import streamlit as st
from dotenv import dotenv_values, load_dotenv, set_key, unset_key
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

from pipeline import (DEFAULT_OLLAMA_MODEL, GEMINI_KEY_URL, GEMINI_TEXT_MODELS, KRIKRI_MODEL,
                      PROVIDERS, ask_gemini, ask_ollama, ask_openai, check_gemini_key,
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
# Default and extra models of the API providers; the first is the default.
API_DEFAULTS = {
    name: local_settings.get(f"{name.upper()}_MODEL") or os.environ.get(f"{name.upper()}_MODEL")
    or provider["default_model"] for name, provider in PROVIDERS.items()
}
# AI Studio offers a fixed list, so any other saved model gives way to the default.
if API_DEFAULTS["gemini"] not in GEMINI_TEXT_MODELS:
    API_DEFAULTS["gemini"] = PROVIDERS["gemini"]["default_model"]
API_MODELS = {
    name: list(GEMINI_TEXT_MODELS) if name == "gemini" else list(dict.fromkeys([
        *parse_model_list(local_settings.get(provider["models_env"])
                          or os.environ.get(provider["models_env"]), API_DEFAULTS[name]),
        provider["default_model"],
    ]))
    for name, provider in PROVIDERS.items()
}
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
REPLY_MAX_TOKENS = int(os.environ.get("REPLY_MAX_TOKENS", "2048"))
REPLY_REASONING_EFFORT = os.environ.get("REPLY_REASONING_EFFORT", "low")
# Set by streamlit_app.py on a shared server: each visitor brings an AI Studio key,
# nothing is written to .env and Ollama is not offered.
PUBLIC = os.environ.get("TSD_CHAT_PUBLIC") == "1"
BACKENDS = ["gemini"] if PUBLIC else ["ollama", *PROVIDERS]
TRANSLATORS = {"micro": micro.NAME, **({} if PUBLIC else {"ollama": "Leonida 8B (Ollama)"}),
               **({"endpoint": "Leonida (hosted)"} if TRANSLATOR_URL else {})}
DEFAULT_TRANSLATOR = (local_settings.get("TRANSLATOR") or os.environ.get("TRANSLATOR")
                      or ("endpoint" if TRANSLATOR_URL else "micro"))
DEFAULT_ORTHOGRAPHY = local_settings.get("ORTHOGRAPHY") or os.environ.get("ORTHOGRAPHY", "kostakis")
MODEL_LABELS = {DEFAULT_OLLAMA_MODEL: "Google Gemma 4 E4B", KRIKRI_MODEL: "ILSP KriKri 8B (Greek)"}
SECTIONS = {"translator": "translator", "chat": "section_chat"}  # the first one opens
INPUT_LANGUAGES = {"tsd": "lang_tsd", "el": "lang_el"}
DIRECTIONS = {"el_tsd": ("Greek", "Tsakonian"), "tsd_el": ("Tsakonian", "Greek")}
# Streamlit forgets the value of a widget that is not drawn; these survive a change of section.
KEPT_CHOICES = ("greek_backend", "local_greek_model", "gemini_model", "openai_model",
                "show_greek", "input_lang", "direction", "source_text")


@st.cache_data(ttl=30, show_spinner=False)
def installed_ollama_models(base_url, translator_model):
    return list_ollama_models(base_url, exclude=("leonida", translator_model.split(":")[0]))


@st.cache_data(ttl=600, show_spinner=False)
def gemini_key_problem(api_key):
    """Why Google does not accept the key now, or None."""
    try:
        check_gemini_key(api_key)
    except (httpx.HTTPError, ValueError) as error:
        return getattr(error, "kind", None) or "offline"
    return None


def is_local():
    """Whether the browser is on this computer; only then may a key be written to .env."""
    # The URL comes from the browser, so a public server never trusts it.
    return not PUBLIC and urlsplit(st.context.url or "").hostname in ("localhost", "127.0.0.1", "::1")


def remember(setting, widget):
    """Keep a sidebar choice in this computer's .env, so the app opens with it again."""
    if not is_local():
        return
    try:
        set_key(env_path, setting, st.session_state[widget])
    except OSError as error:  # a read-only folder only loses the memory of the choice
        note(f"could not save {setting} to .env: {error}", logging.WARNING)


def saved_gemini_key():
    """The key in this computer's .env file, or None."""
    return provider_key("gemini", dotenv_values(env_path))


def connect_gemini():
    key = st.session_state.gemini_key_input.strip()
    if not key:
        return
    if gemini_key_problem(key) == "key":
        st.session_state.gemini_key_rejected = True
        return
    if st.session_state.get("gemini_remember") and is_local():
        set_key(env_path, "GEMINI_API_KEY", key)
        st.session_state.pop("gemini_key", None)  # read from .env from now on
        note("AI Studio key saved to .env")
    else:
        st.session_state.gemini_key = key
        note("AI Studio key set for this session")


def forget_gemini():
    """Remove the key in use: this session's, or else the one saved in .env."""
    if st.session_state.pop("gemini_key", None) or not is_local():
        return
    for name in PROVIDERS["gemini"]["key_envs"]:
        value = dotenv_values(env_path).get(name)
        if value:
            unset_key(env_path, name)
            # load_dotenv copied it into the environment.
            if os.environ.get(name) == value:
                del os.environ[name]
    note("AI Studio key removed from .env")


def gemini_key_settings(disabled):
    """Sidebar controls to enter, keep and remove the Google AI Studio key; returns the key."""
    saved = saved_gemini_key()
    session = st.session_state.get("gemini_key")
    # A key saved from the app wins over an older copy in the environment.
    key = session or saved or provider_key("gemini", os.environ)
    problem = gemini_key_problem(key) if key else None
    rejected = st.session_state.pop("gemini_key_rejected", False)
    if key:
        source = "key_session" if session else "key_saved" if saved else "key_env"
        # Do not show any of a shared server's key to its visitors.
        tail = f" (…{key[-4:]})" if session or is_local() else ""
        st.caption(f":material/check_circle: {t(source)}{tail}" if problem != "key" else f"{t(source)}{tail}")
        if problem:
            st.warning(t("error_key" if problem == "key" else "key_unchecked"))
        if session or (saved and is_local()):
            st.button(t("remove_key"), key="gemini_forget", on_click=forget_gemini,
                      icon=":material/key_off:", width="stretch", disabled=disabled)
    else:
        st.warning(missing_key("gemini"))
    if rejected:
        st.error(t("error_key"))
    if not key or problem == "key":
        st.link_button(t("get_key"), GEMINI_KEY_URL, icon=":material/open_in_new:", width="stretch")
        if PUBLIC:
            st.caption(t("public_key_note"))
        with st.form("gemini_key_form", clear_on_submit=True, border=False):
            st.text_input(t("api_key"), key="gemini_key_input", type="password",
                          autocomplete="off", disabled=disabled)
            if is_local():
                st.checkbox(t("remember_key"), key="gemini_remember", value=True, disabled=disabled)
            st.form_submit_button(t("connect"), key="gemini_connect", on_click=connect_gemini,
                                  type="primary", width="stretch", disabled=disabled)
    return key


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
# A link can open a section directly: ?section=chat
linked_section = st.query_params.get("section")
if linked_section not in SECTIONS:
    linked_section = "translator"
for key, default in (("section", linked_section), ("input_lang", "tsd"), ("direction", "el_tsd")):
    if key not in st.session_state:
        st.session_state[key] = default
for key in KEPT_CHOICES:
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]
ORTHOGRAPHY = st.session_state.orthography


def spell(kostakis):
    """Tsakonian text in the orthography the user chose; the models use Kostakis."""
    return to_marneris(kostakis) if ORTHOGRAPHY == "marneris" else kostakis


interface_text = translator(texts, st.session_state.ui_lang)


def t(key):
    if st.session_state.ui_lang == "tsd" and texts["strings"][key].get("tsd"):
        return spell(interface_text(key))
    return interface_text(key)


def missing_key(backend):
    return t("missing_key_public" if PUBLIC else f"missing_key_{backend}")


def new_turn(typed, kostakis=None):
    """A message as typed; for Marneris also in Kostakis, which is sent to the translator."""
    if ORTHOGRAPHY != "marneris":
        return {"tsd_in": typed}
    return {"tsd_in": typed, "tsd_kostakis": kostakis or to_kostakis(typed), "orthography": ORTHOGRAPHY}


def greek_turn(typed):
    """A message written in Greek, which needs no translation before the reply."""
    return {"ell_in": typed, "input": "el"}


def submit():
    """Queue the message before the rerun, so the page is locked while it is answered."""
    typed = st.session_state.message.strip()
    if typed and st.session_state.get("pending_turn") is None:
        in_greek = st.session_state.input_lang == "el"
        note(f"user message{' in Greek' if in_greek else ''}: {clip(typed)}")
        st.session_state.pending_turn = greek_turn(typed) if in_greek else new_turn(typed)
        if ORTHOGRAPHY == "marneris" and not in_greek:
            note(f"Marneris -> Kostakis: {clip(st.session_state.pending_turn['tsd_kostakis'])}")


def retry():
    pending = st.session_state.pending_turn
    kept = [key for key in ("ell_in", "ell_out", "tsd_out") if key in pending]
    note(f"retry requested; completed stages kept: {', '.join(kept) or 'none'}")
    del pending["error"]


render_header(t, st.context.theme.type)

# A change of setting would restart the reply in progress; only Clear stays active.
# The reply is only in progress while the chat is on screen.
busy = (st.session_state.section == "chat" and st.session_state.get("pending_turn") is not None
        and "error" not in st.session_state.pending_turn)
section_labels = {section: t(label) for section, label in SECTIONS.items()}
SECTION = st.segmented_control(
    "Section", list(SECTIONS), key="section", required=True, label_visibility="collapsed",
    format_func=section_labels.get, disabled=busy,
)

with st.sidebar:
    st.segmented_control(
        caps(t("language")), list(texts["languages"]), key="ui_lang", required=True,
        format_func=texts["languages"].get, width="stretch", disabled=busy,
    )
    st.segmented_control(
        caps(t("orthography")), list(ORTHOGRAPHIES), key="orthography", required=True,
        format_func=ORTHOGRAPHIES.get, width="stretch", disabled=busy,
    )
    TRANSLATOR = "micro"
    if len(TRANSLATORS) > 1:
        TRANSLATOR = st.selectbox(
            caps(t("translator")), list(TRANSLATORS), key="translator_backend",
            format_func=TRANSLATORS.get, disabled=busy,
        )
    if SECTION == "chat":
        input_labels = {language: t(label) for language, label in INPUT_LANGUAGES.items()}
        st.segmented_control(
            caps(t("input_lang")), list(INPUT_LANGUAGES), key="input_lang", required=True,
            format_func=input_labels.get, width="stretch", disabled=busy,
        )
        default_backend = local_settings.get("GREEK_BACKEND") or os.environ.get("GREEK_BACKEND")
        if default_backend not in BACKENDS:
            default_backend = BACKENDS[0]
        # Apply edited defaults to open sessions once, while retaining later
        # choices made with the settings controls and all conversation state.
        defaults = (default_backend, OLLAMA_CHAT_MODEL, *API_DEFAULTS.values())
        if st.session_state.get("assistant_defaults") != defaults:
            st.session_state.greek_backend = default_backend
            st.session_state.local_greek_model = OLLAMA_CHAT_MODEL
            for name, default in API_DEFAULTS.items():
                st.session_state[f"{name}_model"] = default
            st.session_state.assistant_defaults = defaults
        backend = BACKENDS[0]
        if len(BACKENDS) > 1:
            backend = st.segmented_control(
                caps(t("assistant")), BACKENDS, key="greek_backend", required=True,
                format_func=lambda value: PROVIDERS[value]["label"] if value in PROVIDERS else "Ollama",
                width="stretch", disabled=busy, on_change=remember, args=("GREEK_BACKEND", "greek_backend"),
            )
        api_key = None
        if backend == "ollama":
            local_models = list(dict.fromkeys([
                OLLAMA_CHAT_MODEL, DEFAULT_OLLAMA_MODEL, KRIKRI_MODEL,
                *installed_ollama_models(OLLAMA_BASE_URL, LEONIDA_MODEL),
            ]))
            OLLAMA_CHAT_MODEL = st.selectbox(
                caps(t("model")), local_models, key="local_greek_model",
                format_func=lambda value: MODEL_LABELS.get(value, value), disabled=busy,
                on_change=remember, args=("OLLAMA_CHAT_MODEL", "local_greek_model"),
            )
            st.caption(t("local_caption"))
        else:
            if backend == "gemini":
                api_key = gemini_key_settings(busy)
            else:
                api_key = provider_key(backend, os.environ)
            API_MODEL = st.selectbox(
                caps(t("model")), API_MODELS[backend], key=f"{backend}_model",
                format_func=lambda value: GEMINI_TEXT_MODELS.get(value, value), disabled=busy,
                on_change=remember, args=(f"{backend.upper()}_MODEL", f"{backend}_model"),
            )
            st.caption(t(f"{backend}_caption"))
            if backend == "openai" and not api_key:
                st.warning(t("missing_key_openai"))
        st.toggle(caps(t("show_greek")), key="show_greek", disabled=busy)
        st.divider()
        if st.button(t("clear"), icon=":material/delete:", width="stretch"):
            note(f"conversation cleared ({len(st.session_state.get('turns', []))} turns)")
            st.session_state.turns = []
            st.session_state.pending_turn = None
            st.rerun()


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


def show_translator():
    """One text at a time, in either direction, without the reply assistant."""
    names = {"Tsakonian": t("lang_tsd"), "Greek": t("lang_el")}
    labels = {key: " → ".join(names[language] for language in pair) for key, pair in DIRECTIONS.items()}
    direction = st.segmented_control(
        "Direction", list(DIRECTIONS), key="direction", required=True, label_visibility="collapsed",
        format_func=labels.get,
    )
    origin, target = DIRECTIONS[direction]
    with st.form("translator_form", border=False):
        typed = st.text_area(t("source_placeholder"), key="source_text", placeholder=t("source_placeholder"),
                             label_visibility="collapsed", height=160, max_chars=2000)
        submitted = st.form_submit_button(t("translate_button"), key="translate", type="primary",
                                          icon=":material/translate:")
    if submitted and typed.strip():
        st.session_state.pop("translation", None)
        source = typed.strip()
        if origin == "Tsakonian" and ORTHOGRAPHY == "marneris":
            source = to_kostakis(source)
        try:
            if TRANSLATOR == "micro" and not micro.is_ready():
                with st.status(t("status_model")) as status:
                    micro.download(progress=status.write)
                    status.update(state="complete")
            with st.spinner(t("status_to_greek" if target == "Greek" else "status_to_tsd")):
                result = timed(f"{origin} → {target}", TRANSLATOR_NAME, source,
                               lambda: leonida(source, origin, target))
        except Exception as e:
            st.error(f"{t('error_failed')} {e}")
        else:
            st.session_state.translation = {"direction": direction, "text": result}
    translation = st.session_state.get("translation")
    if translation and translation["direction"] == direction:
        with st.container(key="translation"):
            st.code(spell(translation["text"]) if target == "Tsakonian" else translation["text"],
                    language=None, wrap_lines=True)


if SECTION == "translator":
    show_translator()
    render_footer(t)
    st.stop()

show_greek = st.session_state.show_greek
waiting = st.session_state.get("pending_turn")
# The placeholder tells why the composer is locked.
if backend in PROVIDERS and not api_key:
    hint = "locked_key_public" if PUBLIC else "locked_key"
elif waiting is not None:
    hint = "locked_failed" if "error" in waiting else "locked_busy"
else:
    hint = "placeholder"
locked = hint != "placeholder"
if not locked and st.session_state.input_lang == "el":
    hint = "placeholder_el"
with st.bottom:
    with st.form("composer", clear_on_submit=True, border=False):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.text_input(t("placeholder"), key="message", placeholder=t(hint),
                          label_visibility="collapsed", disabled=locked)
            st.form_submit_button(t("send"), key="send", type="primary", icon=":material/send:",
                                  disabled=locked, on_click=submit)

client = OpenAI(api_key=api_key, timeout=60, max_retries=0) if backend == "openai" and api_key else None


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
        if turn.get("input") == "el":
            return show_message_text(turn["ell_in"], role="user")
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
    in_greek = st.session_state.input_lang == "el"
    starter = render_welcome(texts, t, st.session_state.ui_lang, show_greek, spell, in_greek)
    if starter:
        # The stored Greek is the exact source of the phrase, so it needs no translating.
        note(f"starter clicked: {clip(starter['ell' if in_greek else 'tsd'])}")
        st.session_state.pending_turn = greek_turn(starter["ell"]) if in_greek else {
            **new_turn(spell(starter["tsd"]), starter["tsd"]), "ell_in": starter["ell"]}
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
                steps = []
                if "ell_in" in pending and pending.get("input") != "el":
                    steps.append(("Leonida (Tsakonian → Greek)", pending["ell_in"]))
                if "ell_out" in pending:
                    steps.append((f"{pending.get('greek_model', 'Assistant')} (Greek reply)", pending["ell_out"]))
                if steps:
                    with st.expander(t("completed_steps"), expanded=True):
                        for number, (name, text) in enumerate(steps, 1):
                            st.markdown(f"**{number}. {name}**")
                            st.text(text)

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
                    elif pending.get("input") != "el":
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
                            if not api_key:
                                raise ValueError(missing_key(backend))
                            if backend == "gemini":
                                reply = lambda: ask_gemini(
                                    api_key, API_MODEL, st.session_state.turns, pending["ell_in"],
                                    max_tokens=REPLY_MAX_TOKENS, thinking_level=REPLY_REASONING_EFFORT)
                            else:
                                reply = lambda: ask_openai(
                                    client, API_MODEL, st.session_state.turns, pending["ell_in"],
                                    max_tokens=REPLY_MAX_TOKENS, reasoning_effort=REPLY_REASONING_EFFORT)
                            pending["ell_out"] = timed(
                                "Greek reply", f"{backend}/{API_MODEL}", pending["ell_in"], reply)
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
                if getattr(e, "kind", None):  # the same explanations for AI Studio
                    known = f"error_{e.kind}"
                pending["error"] = t(known) if known else f"{t('error_failed')} {stage.rstrip('…')}. {e}"
                st.rerun()
            note(f"turn complete in {time.perf_counter() - turn_started:.1f}s; Tsakonian reply: "
                 f"{clip(pending['tsd_out'])}")
            st.session_state.turns.append(pending.copy())
            st.session_state.pending_turn = None
            st.rerun()

render_footer(t)
