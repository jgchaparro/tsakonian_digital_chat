import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import httpx
import streamlit as st
from streamlit.testing.v1 import AppTest

from pipeline import (DEFAULT_OLLAMA_MODEL, KRIKRI_MODEL, GREEK_SYSTEM, TRANSLATION_SYSTEM,
                      ask_gemini, ask_ollama, ask_openai, check_gemini_key,
                      list_ollama_models, parse_model_list, provider_key, translate)
from ui import caps, load_texts


def english_app(section="chat"):
    # The app opens in Tsakonian; these tests check English labels.
    app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=30)
    app.session_state["ui_lang"] = "en"
    app.session_state["section"] = section
    return app.run()


def ollama_response(text="translation", **extra):
    return httpx.Response(
        200, json={"response": text, **extra},
        request=httpx.Request("POST", "http://localhost:11434/api/generate"),
    )


def gemini_response(*parts, reason="STOP"):
    """A generateContent answer; a part is a text or a whole part dictionary."""
    parts = [{"text": part} if isinstance(part, str) else part for part in parts or ["Greek reply"]]
    return httpx.Response(
        200, json={"candidates": [{"content": {"parts": parts}, "finishReason": reason}]},
        request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/x"),
    )


def gemini_error(status, message="error"):
    return httpx.Response(
        status, json={"error": {"message": message}},
        request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/x"),
    )


def openai_response(text="Greek reply", reason="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=text), finish_reason=reason,
    )])


def routed(post):
    """Give the mocked httpx.post one mock for AI Studio and another for everything else."""
    translator, assistant = Mock(), Mock()
    post.side_effect = lambda url, **kwargs: (
        assistant if "generativelanguage" in url else translator)(url, **kwargs)
    return translator, assistant


def said(assistant):
    """The conversation sent in the last AI Studio request."""
    return [(m["role"], m["parts"][0]["text"]) for m in assistant.call_args.kwargs["json"]["contents"]]


def send(app, text):
    app.text_input(key="message").set_value(text)
    return app.button(key="send").click().run()


def press(app, label):
    return next(b for b in app.button if b.label == label).click().run()


def krikri_response(text="Απάντηση", **extra):
    return httpx.Response(
        200, json={"message": {"content": text}, **extra},
        request=httpx.Request("POST", "http://localhost:11434/api/chat"),
    )


class PipelineTests(unittest.TestCase):
    def setUp(self):
        # Keep app tests independent of this computer's provider/model choices and keys.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.env_file = Path(folder.name) / ".env"
        settings_patch = patch("dotenv.dotenv_values", return_value={
            "GREEK_BACKEND": "gemini", "OLLAMA_CHAT_MODEL": DEFAULT_OLLAMA_MODEL,
        })
        self.settings = settings_patch.start()
        self.addCleanup(settings_patch.stop)
        # These tests cover the Ollama translator; test_orthography covers Leonida Micro.
        environ_patch = patch.dict(os.environ, {
            "TRANSLATOR": "ollama", "ORTHOGRAPHY": "kostakis", "TSD_CHAT_HOME": folder.name,
            "GEMINI_API_KEY": "test-key", "GOOGLE_API_KEY": "", "OPENAI_API_KEY": "",
        })
        environ_patch.start()
        self.addCleanup(environ_patch.stop)
        # The model lists fall back to the static choices without Ollama or the internet.
        tags_patch = patch("pipeline.httpx.get", side_effect=httpx.ConnectError("Not reachable"))
        self.get = tags_patch.start()
        self.addCleanup(tags_patch.stop)
        # App runs must not create logs/ in the repository.
        log_patch = patch("activity_log.setup_logging")
        log_patch.start()
        self.addCleanup(log_patch.stop)
        st.cache_data.clear()

    @patch("pipeline.httpx.post")
    def test_greek_text_is_shown_below_messages_during_failure_and_after_retry(self, post):
        translator, assistant = routed(post)
        assistant.side_effect = httpx.ConnectError("Reply service unavailable")
        translator.return_value = ollama_response("Ελληνική μετάφραση <script>unsafe</script>")
        app = english_app()
        send(app, "Tsakonian input")
        self.assertEqual(app.chat_message[0].text[0].value, "Tsakonian input")
        user_blocks = [m.value for m in app.chat_message[0].markdown]
        self.assertIn('class="user-greek-translation"', user_blocks[0])
        self.assertIn('lang="el"', user_blocks[0])
        self.assertIn("Ελληνική μετάφραση &lt;script&gt;unsafe&lt;/script&gt;", user_blocks[0])
        self.assertNotIn("<script>", user_blocks[0])
        assistant.side_effect = None
        assistant.return_value = gemini_response("Απάντηση <script>unsafe</script>")
        translator.return_value = ollama_response("Tsakonian reply")
        press(app, "Retry failed step")
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        completed_user_blocks = [m.value for m in app.chat_message[0].markdown]
        self.assertEqual(completed_user_blocks, user_blocks)
        self.assertEqual(app.chat_message[1].text[0].value, "Tsakonian reply")
        assistant_blocks = [m.value for m in app.chat_message[1].markdown]
        self.assertIn('class="assistant-greek-translation"', assistant_blocks[0])
        self.assertIn('lang="el"', assistant_blocks[0])
        self.assertIn("Απάντηση &lt;script&gt;unsafe&lt;/script&gt;", assistant_blocks[0])
        self.assertNotIn("<script>", assistant_blocks[0])
        self.assertFalse(app.expander)
        self.assertFalse(app.status)

    @patch("pipeline.httpx.post")
    def test_local_assistant_receives_greek_conversation_without_translation_instructions(self, post):
        post.return_value = krikri_response()
        history = [{"ell_in": "Παλιά ερώτηση", "ell_out": "Παλιά απάντηση"}]
        self.assertEqual(ask_ollama(history, "Νέα ερώτηση", base_url="http://localhost:11434/v1/"), "Απάντηση")
        self.assertEqual(post.call_args.args[0], "http://localhost:11434/api/chat")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], DEFAULT_OLLAMA_MODEL)
        self.assertFalse(payload["think"])
        self.assertEqual(payload["keep_alive"], "5m")
        self.assertEqual(payload["messages"], [
            {"role": "system", "content": GREEK_SYSTEM},
            {"role": "user", "content": "Παλιά ερώτηση"},
            {"role": "assistant", "content": "Παλιά απάντηση"},
            {"role": "user", "content": "Νέα ερώτηση"},
        ])
        self.assertNotIn("Translate from", str(payload))

    @patch("pipeline.httpx.post")
    def test_local_assistant_rejects_missing_empty_and_incomplete_answers(self, post):
        for response in [krikri_response(" "), krikri_response(done_reason="length")]:
            post.return_value = response
            with self.assertRaises(ValueError):
                ask_ollama([], "question")
        post.return_value = httpx.Response(404, request=httpx.Request("POST", "http://localhost:11434/api/chat"))
        with self.assertRaisesRegex(ValueError, "not installed"):
            ask_ollama([], "question")

    @patch.dict(os.environ, {"GEMINI_API_KEY": ""})
    @patch("dotenv.dotenv_values", return_value={"GREEK_BACKEND": "ollama", "OLLAMA_CHAT_MODEL": DEFAULT_OLLAMA_MODEL})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_local_mode_runs_all_steps_without_an_api_key(self, client_class, post, values):
        post.side_effect = [ollama_response("Ερώτηση"), krikri_response(), ollama_response("Τσακώνικα")]
        app = english_app()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        send(app, "Καούρα")
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        client_class.assert_not_called()
        self.assertEqual([c.kwargs["json"]["model"] for c in post.call_args_list],
                         ["leonida", DEFAULT_OLLAMA_MODEL, "leonida"])
        self.assertEqual(app.session_state["turns"][0]["greek_model"], DEFAULT_OLLAMA_MODEL)

    @patch("pipeline.httpx.post")
    def test_new_defaults_apply_without_losing_turns_and_krikri_remains_selectable(self, post):
        translator, assistant = routed(post)
        app = english_app()
        pending = {"tsd_in": "Καούρα", "ell_in": "Ερώτηση", "error": "Previous model timed out"}
        app.session_state["pending_turn"] = pending.copy()
        self.settings.return_value = {"GREEK_BACKEND": "ollama", "OLLAMA_CHAT_MODEL": DEFAULT_OLLAMA_MODEL}
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.segmented_control(key="greek_backend").value, "ollama")
        self.assertEqual(app.selectbox(key="local_greek_model").value, "gemma4:e4b")
        self.assertEqual(app.session_state["pending_turn"], pending)
        app.selectbox(key="local_greek_model").select(KRIKRI_MODEL).run()
        app.run()
        self.assertEqual(app.selectbox(key="local_greek_model").value, KRIKRI_MODEL)
        translator.side_effect = [krikri_response(), ollama_response("Τσακώνικα")]
        press(app, "Retry failed step")
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(translator.call_args_list[0].kwargs["json"]["model"], KRIKRI_MODEL)
        self.assertNotIn("think", translator.call_args_list[0].kwargs["json"])
        self.assertEqual(translator.call_count, 2)
        self.assertEqual(app.session_state["turns"][0]["greek_model"], KRIKRI_MODEL)
        assistant.assert_not_called()

    @patch("pipeline.httpx.post")
    def test_failed_cloud_reply_can_resume_locally_using_saved_translation(self, post):
        translator, assistant = routed(post)
        assistant.side_effect = httpx.ReadTimeout("slow")
        translator.return_value = ollama_response("Ερώτηση")
        app = english_app()
        send(app, "Καούρα")
        self.assertEqual(translator.call_count, 1)
        app.segmented_control(key="greek_backend").select("ollama").run()
        self.assertEqual(translator.call_count, 1)
        translator.side_effect = [krikri_response(), ollama_response("Τσακώνικα")]
        press(app, "Retry failed step")
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(translator.call_count, 3)
        self.assertEqual(assistant.call_count, 1)
        self.assertEqual(app.session_state["turns"][0]["greek_model"], DEFAULT_OLLAMA_MODEL)
        self.assertEqual(app.session_state["turns"][0]["ell_in"], "Ερώτηση")

    @patch("pipeline.httpx.post")
    def test_both_directions_use_one_model_and_exact_prompts(self, post):
        post.return_value = ollama_response()
        for origin, target, text in [
            ("Tsakonian", "Greek", "Καούρα"),
            ("Greek", "Tsakonian", "Καλημέρα"),
        ]:
            translate(text, origin, target, base_url="http://localhost:11434/v1/")
            self.assertEqual(post.call_args.args[0], "http://localhost:11434/api/generate")
            payload = post.call_args.kwargs["json"]
            self.assertEqual(payload["model"], "leonida")
            self.assertEqual(payload["keep_alive"], "1h")
            self.assertTrue(payload["raw"])
            prompt = payload["prompt"]
            self.assertTrue(prompt.startswith("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"))
            self.assertIn(TRANSLATION_SYSTEM + "<|eot_id|>", prompt)
            self.assertIn(f"<|start_header_id|>user<|end_header_id|>\n\nTranslate from {origin} to {target}:\n\n{text}<|eot_id|>", prompt)
            self.assertTrue(prompt.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n"))
            self.assertEqual(prompt.count("Translate from "), 1)

    @patch("pipeline.httpx.post")
    def test_translation_errors_are_not_forwarded(self, post):
        for response in [ollama_response(" "), ollama_response(done_reason="length")]:
            post.return_value = response
            with self.assertRaises(ValueError):
                translate("source", "Greek", "Tsakonian")
        post.return_value = httpx.Response(
            404, request=httpx.Request("POST", "http://localhost:11434/api/generate"),
        )
        with self.assertRaises(httpx.HTTPStatusError):
            translate("source", "Greek", "Tsakonian")

    @patch("pipeline.httpx.post")
    def test_gemini_keeps_system_and_last_ten_greek_turns_and_hides_the_key(self, post):
        post.return_value = gemini_response("Απάντηση")
        history = [{"ell_in": f"in {i}", "ell_out": f"out {i}", "tsd_in": "private"}
                   for i in range(12)]
        self.assertEqual(ask_gemini("secret", "gemma-4-31b-it", history, "current"), "Απάντηση")
        url = post.call_args.args[0]
        self.assertTrue(url.endswith("/v1beta/models/gemma-4-31b-it:generateContent"))
        self.assertNotIn("secret", url)
        self.assertEqual(post.call_args.kwargs["headers"], {"x-goog-api-key": "secret"})
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["systemInstruction"], {"parts": [{"text": GREEK_SYSTEM}]})
        messages = said(post)
        self.assertEqual(len(messages), 21)
        self.assertEqual(messages[:2], [("user", "in 2"), ("model", "out 2")])
        self.assertEqual(messages[-1], ("user", "current"))
        self.assertNotIn("private", str(body))

    @patch("pipeline.httpx.post")
    def test_gemma_does_not_think_and_thoughts_never_reach_the_reply(self, post):
        post.return_value = gemini_response(
            {"text": "Σκέψη", "thought": True}, "<thought>draft</thought>Απάντηση")
        self.assertEqual(ask_gemini("k", "gemma-4-31b-it", [], "question"), "Απάντηση")
        config = post.call_args.kwargs["json"]["generationConfig"]
        self.assertEqual(config["thinkingConfig"], {"thinkingLevel": "minimal"})
        ask_gemini("k", "gemini-flash-latest", [], "question")
        config = post.call_args.kwargs["json"]["generationConfig"]
        self.assertEqual(config, {"thinkingConfig": {"thinkingLevel": "low"}, "maxOutputTokens": 2048})

    @patch("pipeline.httpx.post")
    def test_model_without_thinking_levels_is_asked_again_without_them(self, post):
        post.side_effect = [gemini_error(400, "Thinking level is not supported for this model."),
                            gemini_response("Απάντηση")]
        self.assertEqual(ask_gemini("k", "gemini-9-pro", [], "question"), "Απάντηση")
        self.assertEqual(post.call_args.kwargs["json"]["generationConfig"], {"maxOutputTokens": 2048})

    @patch("pipeline.httpx.post")
    def test_cut_off_gemini_reply_is_retried_once_with_more_room(self, post):
        post.side_effect = [gemini_response("part", reason="MAX_TOKENS"), gemini_response("Ολόκληρη")]
        self.assertEqual(ask_gemini("k", "gemini-flash-latest", [], "question"), "Ολόκληρη")
        self.assertEqual([c.kwargs["json"]["generationConfig"]["maxOutputTokens"]
                          for c in post.call_args_list], [2048, 4096])
        post.reset_mock(side_effect=True)
        post.return_value = gemini_response("part", reason="MAX_TOKENS")
        with self.assertRaisesRegex(ValueError, "retry this step"):
            ask_gemini("k", "gemini-flash-latest", [], "question")
        self.assertEqual(post.call_count, 2)
        for budget in (0, 4097):
            with self.assertRaises(ValueError):
                ask_gemini("k", "gemini-flash-latest", [], "question", max_tokens=budget)

    @patch("pipeline.httpx.post")
    def test_blocked_or_empty_gemini_replies_are_rejected(self, post):
        for response in [gemini_response("half", reason="SAFETY"), gemini_response(" "),
                         httpx.Response(200, json={"promptFeedback": {"blockReason": "OTHER"}},
                                        request=httpx.Request("POST", "https://x"))]:
            post.return_value = response
            with self.assertRaisesRegex(ValueError, "no usable Greek reply"):
                ask_gemini("k", "gemini-flash-latest", [], "question")

    @patch("pipeline.httpx.post")
    def test_gemini_failures_say_what_went_wrong(self, post):
        for response, kind in [(gemini_error(400, "API key not valid. Please pass a valid API key."), "key"),
                               (gemini_error(403), "key"), (gemini_error(404), "model"),
                               (gemini_error(429), "rate"), (gemini_error(500), None)]:
            post.return_value = response
            with self.assertRaises(ValueError) as raised:
                ask_gemini("k", "gemini-flash-latest", [], "question")
            self.assertEqual(raised.exception.kind, kind)
        post.side_effect = httpx.ReadTimeout("slow")
        with self.assertRaises(ValueError) as raised:
            ask_gemini("k", "gemini-flash-latest", [], "question")
        self.assertEqual(raised.exception.kind, "timeout")

    def test_gemini_key_check_sends_the_key_and_reports_a_rejected_one(self):
        self.get.side_effect = None
        self.get.return_value = httpx.Response(200, json={"models": []}, request=httpx.Request(
            "GET", "https://generativelanguage.googleapis.com/v1beta/models"))
        check_gemini_key("k")
        self.assertEqual(self.get.call_args.kwargs["headers"], {"x-goog-api-key": "k"})
        self.get.return_value = gemini_error(400, "API key not valid. Please pass a valid API key.")
        with self.assertRaisesRegex(ValueError, "not valid"):
            check_gemini_key("wrong")

    def test_openai_reasoning_models_use_completion_tokens_and_no_temperature(self):
        client = Mock()
        create = client.chat.completions.create
        create.return_value = openai_response()
        ask_openai(client, "gpt-5-mini", [], "question", max_tokens=1024)
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["max_completion_tokens"], 1024)
        self.assertNotIn("temperature", kwargs)
        self.assertEqual(kwargs["reasoning_effort"], "minimal")

    def test_openai_classic_models_keep_temperature_without_reasoning_effort(self):
        client = Mock()
        create = client.chat.completions.create
        create.return_value = openai_response()
        ask_openai(client, "gpt-4.1-mini", [], "question")
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["temperature"], 0.4)
        self.assertNotIn("reasoning_effort", kwargs)
        self.assertIn("max_completion_tokens", kwargs)
        create.return_value = openai_response("partial", "length")
        with self.assertRaisesRegex(ValueError, "retry this step"):
            ask_openai(client, "gpt-4.1-mini", [], "question")

    def test_provider_key_reads_only_the_environment_and_accepts_google_alias(self):
        self.assertIsNone(provider_key("gemini", {}))
        self.assertEqual(provider_key("gemini", {"GOOGLE_API_KEY": "k"}), "k")
        self.assertEqual(provider_key("gemini", {"GEMINI_API_KEY": "a", "GOOGLE_API_KEY": "b"}), "a")
        self.assertEqual(provider_key("openai", {"OPENAI_API_KEY": "o"}), "o")

    @patch("pipeline.httpx.post")
    def test_hosted_translator_gets_the_same_prompt_on_completions(self, post):
        post.return_value = httpx.Response(
            200, json={"choices": [{"text": " Τσακώνικα ", "finish_reason": "stop"}]},
            request=httpx.Request("POST", "https://endpoint.example/v1/completions"))
        result = translate("Γεια", "Greek", "Tsakonian", endpoint_url="https://endpoint.example/",
                           endpoint_token="t")
        self.assertEqual(result, "Τσακώνικα")
        self.assertEqual(post.call_args.args[0], "https://endpoint.example/v1/completions")
        self.assertEqual(post.call_args.kwargs["headers"], {"Authorization": "Bearer t"})
        self.assertIn("Translate from Greek to Tsakonian:\n\nΓεια", post.call_args.kwargs["json"]["prompt"])
        post.return_value = httpx.Response(
            200, json={"choices": [{"text": "x", "finish_reason": "length"}]},
            request=httpx.Request("POST", "https://endpoint.example/v1/completions"))
        with self.assertRaisesRegex(ValueError, "output limit"):
            translate("Γεια", "Greek", "Tsakonian", endpoint_url="https://endpoint.example")

    @patch("openai.OpenAI")
    def test_missing_openai_key_warns_and_locks_sending(self, client_class):
        app = english_app()
        app.segmented_control(key="greek_backend").select("openai").run()
        self.assertFalse(app.exception)
        self.assertIn("OPENAI_API_KEY", app.sidebar.warning[0].value)
        self.assertTrue(app.button(key="send").disabled)
        client_class.assert_not_called()

    @patch("openai.OpenAI")
    @patch("pipeline.httpx.post")
    def test_openai_reply_uses_its_model(self, post, client_class):
        post.side_effect = [ollama_response("Ερώτηση"), ollama_response("Τσακώνικα")]
        client_class.return_value.chat.completions.create.return_value = openai_response("Απάντηση")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "o"}):
            app = english_app()
            app.segmented_control(key="greek_backend").select("openai").run()
            send(app, "Καούρα")
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["turns"][0]["ell_out"], "Απάντηση")
        self.assertEqual(app.session_state["turns"][0]["greek_model"], "gpt-5-mini")

    @patch.dict(os.environ, {"GEMINI_API_KEY": ""})
    @patch("pipeline.httpx.post")
    def test_pasted_key_unlocks_the_chat_for_this_session_and_gemma_can_be_chosen(self, post):
        translator, assistant = routed(post)
        translator.return_value = ollama_response("Τσακώνικα")
        assistant.return_value = gemini_response("Απάντηση")
        app = english_app()
        self.assertFalse(app.exception)
        self.assertIn("Google AI Studio key", app.sidebar.warning[0].value)
        self.assertTrue(app.button(key="send").disabled)
        self.assertEqual(len(app.checkbox), 0)  # no saving unless the browser is on this computer
        app.text_input(key="gemini_key_input").set_value("  pasted-key  ")
        app.button(key="gemini_connect").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["gemini_key"], "pasted-key")
        self.assertFalse(self.env_file.exists())
        self.assertFalse(app.button(key="send").disabled)
        app.selectbox(key="gemini_model").select("gemma-4-31b-it").run()
        send(app, "Καούρα")
        self.assertFalse(app.exception)
        self.assertEqual(assistant.call_args.kwargs["headers"], {"x-goog-api-key": "pasted-key"})
        self.assertIn("gemma-4-31b-it:generateContent", assistant.call_args.args[0])
        self.assertEqual(app.session_state["turns"][0]["greek_model"], "gemma-4-31b-it")
        press(app, "Remove key")
        self.assertTrue(app.button(key="send").disabled)

    @patch.dict(os.environ, {"GEMINI_API_KEY": ""})
    @patch("streamlit.runtime.context.ContextProxy.url", new_callable=PropertyMock,
           return_value="http://localhost:8501/")
    def test_key_can_be_remembered_and_removed_on_this_computer(self, url):
        from dotenv.main import DotEnv
        self.env_file.write_text("GREEK_BACKEND='gemini'\n", encoding="utf-8")
        self.settings.side_effect = lambda path, **kwargs: DotEnv(path).dict()
        app = english_app()
        app.text_input(key="gemini_key_input").set_value("saved-key")
        app.button(key="gemini_connect").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(self.env_file.read_text(encoding="utf-8"),
                         "GREEK_BACKEND='gemini'\nGEMINI_API_KEY='saved-key'\n")
        self.assertNotIn("gemini_key", app.session_state)
        self.assertFalse(app.button(key="send").disabled)
        again = english_app()
        self.assertFalse(again.button(key="send").disabled)
        press(again, "Remove key")
        self.assertFalse(again.exception)
        self.assertEqual(self.env_file.read_text(encoding="utf-8"), "GREEK_BACKEND='gemini'\n")
        self.assertTrue(again.button(key="send").disabled)

    @patch("streamlit.runtime.context.ContextProxy.url", new_callable=PropertyMock,
           return_value="http://localhost:8501/")
    def test_assistant_and_model_are_remembered_on_this_computer(self, url):
        from dotenv.main import DotEnv
        self.env_file.write_text("", encoding="utf-8")
        self.settings.side_effect = lambda path, **kwargs: DotEnv(path).dict()
        with patch.dict(os.environ, {"GREEK_BACKEND": ""}):
            app = english_app()
            app.segmented_control(key="greek_backend").select("gemini").run()
            app.selectbox(key="gemini_model").select("gemma-4-31b-it").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key="gemini_model").value, "gemma-4-31b-it")
            again = english_app()
            self.assertEqual(again.segmented_control(key="greek_backend").value, "gemini")
            self.assertEqual(again.selectbox(key="gemini_model").value, "gemma-4-31b-it")
            self.assertEqual(again.selectbox(key="gemini_model").options,
                             ["Gemini 3.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "Gemma 4 31B"])
            # Going back to Ollama is remembered too.
            again.segmented_control(key="greek_backend").select("ollama").run()
            self.assertEqual(english_app().segmented_control(key="greek_backend").value, "ollama")

    def test_choices_on_a_shared_server_are_not_written(self):
        app = english_app()
        app.selectbox(key="gemini_model").select("gemma-4-31b-it").run()
        self.assertFalse(app.exception)
        self.assertFalse(self.env_file.exists())

    @patch.dict(os.environ, {"GEMINI_API_KEY": ""})
    def test_rejected_key_is_not_kept(self):
        self.get.side_effect = None
        self.get.return_value = gemini_error(400, "API key not valid. Please pass a valid API key.")
        app = english_app()
        app.text_input(key="gemini_key_input").set_value("wrong")
        app.button(key="gemini_connect").click().run()
        self.assertFalse(app.exception)
        self.assertIn("rejected", app.sidebar.error[0].value)
        self.assertNotIn("gemini_key", app.session_state)
        self.assertTrue(app.button(key="send").disabled)

    @patch.dict(os.environ, {"GEMINI_API_KEY": "", "TSD_CHAT_PUBLIC": "1"})
    @patch("streamlit.runtime.context.ContextProxy.url", new_callable=PropertyMock,
           return_value="http://localhost:8501/")
    @patch("micro.is_ready", return_value=True)
    @patch("micro.translate", return_value="Τσακώνικα")
    @patch("pipeline.httpx.post")
    def test_public_server_takes_a_visitor_key_and_writes_nothing(self, post, translator, ready, url):
        post.return_value = gemini_response("Απάντηση")
        app = english_app()
        self.assertFalse(app.exception)
        # A browser claiming to be on this computer still cannot save anything.
        self.assertEqual(len(app.checkbox), 0)
        self.assertEqual([box.key for box in app.selectbox], ["gemini_model"])
        self.assertNotIn("greek_backend", [control.key for control in app.segmented_control])
        self.assertNotIn("Ollama", app.sidebar.warning[0].value)
        self.assertTrue(app.button(key="send").disabled)
        app.text_input(key="gemini_key_input").set_value("visitor-key")
        app.button(key="gemini_connect").click().run()
        app.selectbox(key="gemini_model").select("gemma-4-31b-it").run()
        send(app, "Καούρα")
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["turns"][0]["tsd_out"], "Τσακώνικα")
        self.assertEqual(post.call_args.kwargs["headers"], {"x-goog-api-key": "visitor-key"})
        self.assertFalse(self.env_file.exists())
        # Another visitor starts without the key.
        self.assertTrue(english_app().button(key="send").disabled)

    def test_server_entry_point_runs_the_app_as_public(self):
        app = AppTest.from_file(str(Path(__file__).with_name("streamlit_app.py")), default_timeout=30)
        app.session_state["ui_lang"] = "en"
        app.session_state["section"] = "chat"
        app.run()
        send_locked = app.button(key="send").disabled
        self.assertFalse(app.exception)
        self.assertFalse(send_locked)  # the test key stands for one set in the server's secrets
        self.assertEqual([box.key for box in app.selectbox], ["gemini_model"])
        self.assertEqual(os.environ["CT2_USE_MKL"], "0")
        app.run()  # app.py has to run again on every rerun
        self.assertFalse(app.exception)
        self.assertEqual(len(app.selectbox), 1)

    def test_old_nvidia_setting_falls_back_to_ollama(self):
        self.settings.return_value = {"GREEK_BACKEND": "nim"}
        app = english_app()
        self.assertFalse(app.exception)
        self.assertEqual(app.segmented_control(key="greek_backend").value, "ollama")

    def test_capitalised_labels_drop_accents_but_keep_letter_diacritics(self):
        cases = {"Μοντέλο": "ΜΟΝΤΕΛΟ", "τσάι": "ΤΣΑΪ", "αύριο": "ΑΥΡΙΟ",
                 "τ̔α σ̌ ν̇": "Τ̔Α Σ̌ Ν̇", "Show Greek": "SHOW GREEK"}
        for text, expected in cases.items():
            self.assertEqual(caps(text), expected)

    @patch.dict(os.environ, {"GEMINI_MODEL": "old/stale-model"})
    @patch("dotenv.dotenv_values", return_value={"GREEK_BACKEND": "gemini", "GEMINI_MODEL": "gemma-4-31b-it"})
    @patch("pipeline.httpx.post")
    def test_model_setting_reloads_without_losing_pending_translation(self, post, values):
        translator, assistant = routed(post)
        assistant.return_value = gemini_response("Απάντηση")
        translator.return_value = ollama_response("Τσακώνικα")
        app = english_app()
        app.session_state["pending_turn"] = {
            "tsd_in": "Καούρα", "ell_in": "Ερώτηση", "error": "Previous model timed out",
        }
        app.run()
        press(app, "Retry failed step")
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertIn("gemma-4-31b-it:generateContent", assistant.call_args.args[0])
        self.assertEqual(translator.call_count, 1)
        self.assertEqual(app.session_state["turns"][0]["ell_in"], "Ερώτηση")

    def test_saved_model_outside_the_list_gives_way_to_the_first(self):
        self.settings.return_value = {"GREEK_BACKEND": "gemini", "GEMINI_MODEL": "gemini-flash-latest"}
        app = english_app()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="gemini_model").value, "gemini-3.5-flash-lite")
        self.assertNotIn("gemini-flash-latest", app.selectbox(key="gemini_model").options)

    @patch("pipeline.httpx.post")
    def test_starter_uses_its_stored_greek_instead_of_translating(self, post):
        starter = next(s for s in load_texts()["starters"] if s.get("tsd"))
        translator, assistant = routed(post)
        assistant.return_value = gemini_response("Απάντηση")
        translator.return_value = ollama_response("Τσακώνικα")
        app = english_app()
        app.button(key="starter_0").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(translator.call_count, 1)  # only the Greek → Tsakonian reply
        self.assertEqual(said(assistant)[-1], ("user", starter["ell"]))
        turn = app.session_state["turns"][0]
        self.assertEqual((turn["tsd_in"], turn["ell_in"]), (starter["tsd"], starter["ell"]))

    @patch("pipeline.httpx.post")
    def test_greek_message_is_answered_in_tsakonian_with_greek_underneath(self, post):
        translator, assistant = routed(post)
        assistant.return_value = gemini_response("Απάντηση")
        translator.return_value = ollama_response("Τσακώνικα")
        app = english_app()
        app.segmented_control(key="input_lang").select("el").run()
        self.assertEqual(app.text_input(key="message").placeholder, "Write in Greek…")
        send(app, "Καλημέρα")
        self.assertFalse(app.exception)
        self.assertEqual(translator.call_count, 1)  # only the Greek → Tsakonian reply
        self.assertEqual(said(assistant)[-1], ("user", "Καλημέρα"))
        self.assertEqual(app.session_state["turns"], [{
            "ell_in": "Καλημέρα", "input": "el", "ell_out": "Απάντηση", "tsd_out": "Τσακώνικα",
            "greek_model": "gemini-3.5-flash-lite",
        }])
        user, leonida = app.chat_message
        self.assertEqual(user.text[0].value, "Καλημέρα")
        self.assertEqual(len(user.markdown), 0)  # no translation under a message already in Greek
        self.assertEqual(leonida.text[0].value, "Τσακώνικα")
        self.assertIn("Απάντηση", leonida.markdown[0].value)

    @patch("pipeline.httpx.post")
    def test_failed_reply_to_a_greek_message_can_be_retried(self, post):
        translator, assistant = routed(post)
        assistant.side_effect = httpx.ConnectError("Reply service unavailable")
        translator.return_value = ollama_response("Τσακώνικα")
        app = english_app()
        app.segmented_control(key="input_lang").select("el").run()
        send(app, "Καλημέρα")
        self.assertEqual(len(app.expander), 0)  # no step was completed
        assistant.side_effect = None
        assistant.return_value = gemini_response("Απάντηση")
        press(app, "Retry failed step")
        self.assertFalse(app.exception)
        self.assertEqual(translator.call_count, 1)
        self.assertEqual(app.session_state["turns"][0]["tsd_out"], "Τσακώνικα")

    @patch("pipeline.httpx.post")
    def test_starter_in_greek_mode_is_sent_as_greek(self, post):
        starter = next(s for s in load_texts()["starters"] if s.get("tsd"))
        translator, assistant = routed(post)
        assistant.return_value = gemini_response("Απάντηση")
        translator.return_value = ollama_response("Τσακώνικα")
        app = english_app()
        app.segmented_control(key="input_lang").select("el").run()
        self.assertEqual(app.button(key="starter_0").label, starter["ell"])
        app.button(key="starter_0").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.chat_message[0].text[0].value, starter["ell"])
        self.assertNotIn("tsd_in", app.session_state["turns"][0])

    @patch("pipeline.httpx.post")
    def test_translator_section_translates_both_ways_and_keeps_the_chat(self, post):
        translator, assistant = routed(post)
        assistant.return_value = gemini_response("Απάντηση")
        translator.return_value = ollama_response("Τσακώνικα")
        app = english_app()
        app.selectbox(key="gemini_model").select("gemma-4-31b-it").run()
        app.segmented_control(key="input_lang").select("el").run()
        send(app, "Καλημέρα")
        app.segmented_control(key="section").select("translator").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.chat_message), 0)
        self.assertEqual([box.key for box in app.selectbox], ["translator_backend"])
        app.text_area(key="source_text").set_value("  Καλησπέρα  ")
        app.button(key="translate").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.code[0].value, "Τσακώνικα")
        self.assertIn("Translate from Greek to Tsakonian:\n\nΚαλησπέρα",
                      translator.call_args.kwargs["json"]["prompt"])
        app.segmented_control(key="direction").select("tsd_el").run()
        self.assertEqual(len(app.code), 0)  # the result belonged to the other direction
        translator.return_value = ollama_response("Ελληνικά")
        app.button(key="translate").click().run()
        self.assertEqual(app.code[0].value, "Ελληνικά")
        self.assertEqual(assistant.call_count, 1)  # translating never asks the assistant
        app.segmented_control(key="section").select("chat").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="gemini_model").value, "gemma-4-31b-it")
        self.assertEqual(app.segmented_control(key="input_lang").value, "el")
        self.assertEqual(len(app.chat_message), 2)
        app.segmented_control(key="section").select("translator").run()
        self.assertEqual(app.text_area(key="source_text").value, "  Καλησπέρα  ")

    @patch.dict(os.environ, {"GEMINI_API_KEY": "", "TSD_CHAT_PUBLIC": "1"})
    @patch("micro.is_ready", return_value=True)
    @patch("micro.translate", return_value="Τσακώνικα")
    def test_translator_needs_no_key_on_a_shared_server(self, translator, ready):
        app = english_app("translator")
        app.text_area(key="source_text").set_value("Καλημέρα")
        app.button(key="translate").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.code[0].value, "Τσακώνικα")
        self.assertEqual(len(app.sidebar.warning), 0)

    def test_app_opens_on_the_translator_with_the_chat_settings_in_the_sidebar(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=30)
        app.session_state["ui_lang"] = "en"
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.segmented_control(key="section").value, "translator")
        self.assertEqual(len(app.text_area), 1)
        self.assertNotIn("input_lang", [control.key for control in app.segmented_control])
        app.segmented_control(key="section").select("chat").run()
        self.assertIn("input_lang", [control.key for control in app.sidebar.segmented_control])

    def test_reimporting_the_translator_keeps_the_loaded_model(self):
        import importlib.util

        import micro
        loaded = object()
        with patch.dict(micro._shared, {"engine": loaded}), patch.object(micro, "download"):
            # What Streamlit does after a change to the code: the module is run afresh.
            spec = importlib.util.spec_from_file_location("micro_again", micro.__file__)
            again = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(again)
            with patch.object(again, "download"):
                self.assertIs(again._load(), loaded)

    @patch("pipeline.httpx.post")
    def test_activity_log_records_each_stage_of_a_turn(self, post):
        translator, assistant = routed(post)
        assistant.return_value = gemini_response("Απάντηση")
        translator.side_effect = [ollama_response("Ερώτηση"), ollama_response("Τσακώνικα")]
        app = english_app()
        with self.assertLogs("tsakonian_chat", "INFO") as logs:
            send(app, "Καούρα")
        text = "\n".join(logs.output)
        for expected in ('user message: "Καούρα"', "turn started", "Tsakonian → Greek [leonida] started",
                         'Tsakonian → Greek [leonida] done', '"Ερώτηση"', "Greek reply [gemini/",
                         "Greek → Tsakonian [leonida] done", "turn complete", '"Τσακώνικα"'):
            self.assertIn(expected, text)
        self.assertNotIn("test-key", text)

    @patch("pipeline.httpx.post")
    def test_activity_log_records_failures_and_retries(self, post):
        translator, assistant = routed(post)
        assistant.side_effect = httpx.ConnectError("down")
        translator.return_value = ollama_response("Ερώτηση")
        app = english_app()
        with self.assertLogs("tsakonian_chat", "INFO") as logs:
            send(app, "Καούρα")
            assistant.side_effect = None
            assistant.return_value = gemini_response("Απάντηση")
            translator.return_value = ollama_response("Τσακώνικα")
            press(app, "Retry failed step")
        text = "\n".join(logs.output)
        self.assertIn("ERROR", text)
        self.assertIn("Greek reply [gemini/", text)
        self.assertIn("FAILED", text)
        self.assertIn("retry requested; completed stages kept: ell_in", text)
        self.assertIn("Tsakonian → Greek skipped", text)

    @patch("pipeline.httpx.post")
    def test_cut_off_cloud_reply_recovers_without_repeating_source_translation(self, post):
        translator, assistant = routed(post)
        assistant.side_effect = [gemini_response("partial", reason="MAX_TOKENS"), gemini_response("Απάντηση")]
        translator.side_effect = [ollama_response("Ερώτηση"), ollama_response("Τσακώνικα")]
        app = english_app()
        send(app, "Καούρα")
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(translator.call_count, 2)
        self.assertEqual(assistant.call_count, 2)
        self.assertEqual(app.session_state["turns"][0]["ell_out"], "Απάντηση")
        self.assertIn("Απάντηση<|eot_id|>", translator.call_args.kwargs["json"]["prompt"])
        self.assertNotIn("partial", translator.call_args.kwargs["json"]["prompt"])

    def test_dictionary_branding_and_favicon(self):
        from PIL import Image
        from ui import FAVICON
        with Image.open(FAVICON) as icon:
            self.assertEqual(icon.size, (252, 252))
        app = english_app()
        self.assertFalse(app.exception)
        markup = "\n".join(m.value for m in app.markdown)
        self.assertIn('alt="Tsakonian Digital"', markup)
        self.assertIn('aria-current="page">Digital Lab', markup)

    @patch("pipeline.httpx.post")
    def test_cloud_timeout_keeps_translation_and_shows_actionable_message(self, post):
        translator, assistant = routed(post)
        assistant.side_effect = httpx.ReadTimeout("slow")
        translator.return_value = ollama_response("Ερώτηση")
        app = english_app()
        send(app, "Καούρα")
        self.assertFalse(app.exception)
        self.assertIn("completed steps are saved", app.error[0].value)
        self.assertEqual(app.session_state["pending_turn"]["ell_in"], "Ερώτηση")
        self.assertEqual(translator.call_count, 1)
        self.assertEqual(app.session_state["turns"], [])

    @patch("pipeline.httpx.post")
    def test_chat_pipeline_and_failed_turn_does_not_change_history(self, post):
        translator, assistant = routed(post)
        assistant.return_value = gemini_response("Απάντηση")
        translator.side_effect = [ollama_response("Ερώτηση"), ollama_response("Τσακώνικα")]
        app = english_app()
        self.assertFalse(app.exception)
        send(app, "Καούρα")
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.session_state["turns"], [{
            "tsd_in": "Καούρα", "ell_in": "Ερώτηση", "ell_out": "Απάντηση", "tsd_out": "Τσακώνικα",
            "greek_model": "gemini-3.5-flash-lite",
        }])
        calls = translator.call_args_list
        self.assertEqual(calls[0].kwargs["json"]["model"], calls[1].kwargs["json"]["model"])
        self.assertIn("Translate from Greek to Tsakonian:\n\nΑπάντηση<|eot_id|>",
                      calls[1].kwargs["json"]["prompt"])
        translator.side_effect = httpx.ConnectError("Ollama unavailable")
        send(app, "Second question")
        self.assertFalse(app.exception)
        self.assertIn("Ollama unavailable", app.error[0].value)
        self.assertEqual(len(app.session_state["turns"]), 1)
        self.assertEqual(app.session_state["pending_turn"]["tsd_in"], "Second question")
        press(app, "Clear conversation")
        self.assertEqual(app.session_state["turns"], [])
        self.assertIsNone(app.session_state["pending_turn"])

    def test_retry_resumes_each_failed_stage_without_repeating_completed_calls(self):
        previous = {"tsd_in": "old input", "ell_in": "old Greek input",
                    "ell_out": "old Greek reply", "tsd_out": "old reply"}
        for failed_stage in (1, 2, 3):
            with self.subTest(failed_stage=failed_stage), patch("pipeline.httpx.post") as post:
                translator, assistant = routed(post)
                error = httpx.ConnectError("Temporary outage")
                translator.side_effect = ([error] if failed_stage == 1 else
                                          [ollama_response("Ερώτηση"), error] if failed_stage == 3 else
                                          [ollama_response("Ερώτηση")])
                assistant.side_effect = error if failed_stage == 2 else None
                assistant.return_value = gemini_response("Απάντηση")
                app = english_app()
                app.session_state["turns"] = [previous.copy()]
                send(app, "Καούρα")
                self.assertFalse(app.exception)
                self.assertIn("Temporary outage", app.error[0].value)
                self.assertTrue(app.button(key="send").disabled)
                self.assertEqual(app.session_state["turns"], [previous])
                pending = app.session_state["pending_turn"]
                self.assertEqual("ell_in" in pending, failed_stage > 1)
                self.assertEqual("ell_out" in pending, failed_stage > 2)

                before = (translator.call_count, assistant.call_count)
                app.run()  # A normal rerun must not silently retry a failed request.
                self.assertEqual((translator.call_count, assistant.call_count), before)
                translator.side_effect = lambda *args, **kwargs: ollama_response(
                    "Ερώτηση" if "Translate from Tsakonian to Greek:" in kwargs["json"]["prompt"]
                    else "Τσακώνικα")
                assistant.side_effect = None
                press(app, "Retry failed step")
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertIsNone(app.session_state["pending_turn"])
                self.assertFalse(app.button(key="send").disabled)
                self.assertEqual(app.session_state["turns"], [previous, {
                    "tsd_in": "Καούρα", "ell_in": "Ερώτηση",
                    "ell_out": "Απάντηση", "tsd_out": "Τσακώνικα",
                    "greek_model": "gemini-3.5-flash-lite",
                }])
                self.assertEqual(translator.call_count - before[0], 2 if failed_stage == 1 else 1)
                self.assertEqual(assistant.call_count - before[1], 0 if failed_stage == 3 else 1)
                self.assertEqual(said(assistant), [
                    ("user", previous["ell_in"]), ("model", previous["ell_out"]), ("user", "Ερώτηση"),
                ])
                calls_after_success = (translator.call_count, assistant.call_count)
                app.run()
                self.assertEqual(len(app.session_state["turns"]), 2)
                self.assertEqual((translator.call_count, assistant.call_count), calls_after_success)

    @patch("pipeline.httpx.post")
    def test_repeated_failure_keeps_results_and_discard_allows_another_message(self, post):
        translator, assistant = routed(post)
        assistant.return_value = gemini_response("Απάντηση")
        translator.side_effect = [ollama_response("Ερώτηση"), httpx.ConnectError("Still unavailable")]
        app = english_app()
        send(app, "Καούρα")
        translator.side_effect = httpx.ConnectError("Still unavailable")
        press(app, "Retry failed step")
        self.assertFalse(app.exception)
        self.assertIn("Still unavailable", app.error[0].value)
        self.assertEqual(translator.call_count, 3)
        self.assertEqual(assistant.call_count, 1)
        self.assertEqual(app.session_state["pending_turn"]["ell_out"], "Απάντηση")
        self.assertEqual(app.session_state["turns"], [])
        press(app, "Discard message")
        self.assertIsNone(app.session_state["pending_turn"])
        self.assertFalse(app.button(key="send").disabled)
        self.assertFalse(app.error)
        translator.side_effect = None
        translator.return_value = ollama_response("New translation")
        send(app, "New question")
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["turns"]), 1)
        self.assertEqual(app.session_state["turns"][0]["tsd_in"], "New question")

    def test_installed_models_exclude_the_translator_and_tolerate_ollama_being_down(self):
        self.get.side_effect = None
        self.get.return_value = httpx.Response(200, json={"models": [
            {"name": "leonida:latest"}, {"name": "leonida-q8:latest"}, {"name": "gemma4:e4b"}, {"name": "qwen3:8b"},
        ]}, request=httpx.Request("GET", "http://localhost:11434/api/tags"))
        self.assertEqual(list_ollama_models("http://localhost:11434/v1/"), ["gemma4:e4b", "qwen3:8b"])
        self.assertEqual(self.get.call_args.args[0], "http://localhost:11434/api/tags")
        self.get.side_effect = httpx.ConnectError("Ollama is not running")
        self.assertEqual(list_ollama_models(), [])

    def test_model_list_keeps_the_default_first_without_duplicates(self):
        self.assertEqual(parse_model_list(None, "a/model"), ["a/model"])
        self.assertEqual(parse_model_list(" b/model, a/model ,, c/model", "a/model"),
                         ["a/model", "b/model", "c/model"])

    @patch("pipeline.httpx.post")
    def test_blank_message_is_ignored(self, post):
        app = english_app()
        send(app, "   ")
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["pending_turn"])
        post.assert_not_called()

    def test_interface_language_switches_without_losing_the_conversation(self):
        app = english_app()
        app.session_state["turns"] = [{"tsd_in": "a", "ell_in": "b", "ell_out": "c", "tsd_out": "d"}]
        app.segmented_control(key="ui_lang").select("el").run()
        self.assertFalse(app.exception)
        markup = "\n".join(m.value for m in app.markdown)
        self.assertIn('aria-current="page">Ψηφιακό Εργαστήριο', markup)
        self.assertIn("Καθαρισμός συνομιλίας", [b.label for b in app.button])
        self.assertEqual(len(app.session_state["turns"]), 1)


if __name__ == "__main__":
    unittest.main()
