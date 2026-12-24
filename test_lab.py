import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import APITimeoutError
from streamlit.testing.v1 import AppTest

from pipeline import (DEFAULT_NIM_MODEL, DEFAULT_OLLAMA_MODEL, KRIKRI_MODEL, GREEK_SYSTEM,
                      TRANSLATION_SYSTEM, ask_nim, ask_ollama, ask_openai_compatible,
                      list_ollama_models, parse_model_list, provider_key, translate)
from ui import caps, load_texts


def english_app():
    # The app opens in Tsakonian; these tests check English labels.
    app = AppTest.from_file(str(Path(__file__).with_name("app.py")))
    app.session_state["ui_lang"] = "en"
    return app.run()


def ollama_response(text="translation", **extra):
    return httpx.Response(
        200, json={"response": text, **extra},
        request=httpx.Request("POST", "http://localhost:11434/api/generate"),
    )


def nim_response(text="Greek reply", reason="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=text), finish_reason=reason,
    )])


def send(app, text):
    app.text_input(key="message").set_value(text)
    return app.button(key="send").click().run()


def krikri_response(text="Απάντηση", **extra):
    return httpx.Response(
        200, json={"message": {"content": text}, **extra},
        request=httpx.Request("POST", "http://localhost:11434/api/chat"),
    )


class PipelineTests(unittest.TestCase):
    def setUp(self):
        # Keep app tests independent of this computer's provider/model choices.
        settings_patch = patch("dotenv.dotenv_values", return_value={
            "GREEK_BACKEND": "nim", "NIM_MODEL": DEFAULT_NIM_MODEL,
            "OLLAMA_CHAT_MODEL": DEFAULT_OLLAMA_MODEL,
        })
        self.settings = settings_patch.start()
        self.addCleanup(settings_patch.stop)
        # These tests cover the Ollama translator; test_orthography covers Leonida Micro.
        translator_patch = patch.dict(os.environ, {"TRANSLATOR": "ollama", "ORTHOGRAPHY": "kostakis"})
        translator_patch.start()
        self.addCleanup(translator_patch.stop)
        # The installed-model list falls back to the static choices without Ollama.
        tags_patch = patch("pipeline.httpx.get", side_effect=httpx.ConnectError("Ollama is not running"))
        tags_patch.start()
        self.addCleanup(tags_patch.stop)
        # App runs must not create logs/ in the repository.
        log_patch = patch("activity_log.setup_logging")
        log_patch.start()
        self.addCleanup(log_patch.stop)

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_greek_text_is_shown_below_messages_during_failure_and_after_retry(self, client_class, post):
        create = client_class.return_value.chat.completions.create
        create.side_effect = httpx.ConnectError("Reply service unavailable")
        post.return_value = ollama_response("Ελληνική μετάφραση <script>unsafe</script>")
        app = english_app()
        send(app, "Tsakonian input")
        self.assertEqual(app.chat_message[0].text[0].value, "Tsakonian input")
        user_blocks = [m.value for m in app.chat_message[0].markdown]
        self.assertIn('class="user-greek-translation"', user_blocks[0])
        self.assertIn('lang="el"', user_blocks[0])
        self.assertIn("Ελληνική μετάφραση &lt;script&gt;unsafe&lt;/script&gt;", user_blocks[0])
        self.assertNotIn("<script>", user_blocks[0])
        create.side_effect = None
        create.return_value = nim_response("Απάντηση <script>unsafe</script>")
        post.return_value = ollama_response("Tsakonian reply")
        next(b for b in app.button if b.label == "Retry failed step").click().run()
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

    @patch.dict(os.environ, {"NVIDIA_API_KEY": ""})
    @patch("dotenv.dotenv_values", return_value={"GREEK_BACKEND": "ollama", "OLLAMA_CHAT_MODEL": DEFAULT_OLLAMA_MODEL})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_local_mode_runs_all_steps_without_an_nvidia_key(self, client_class, post, values):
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

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_new_defaults_apply_without_losing_turns_and_krikri_remains_selectable(self, client_class, post):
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
        post.side_effect = [krikri_response(), ollama_response("Τσακώνικα")]
        next(b for b in app.button if b.label == "Retry failed step").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(post.call_args_list[0].kwargs["json"]["model"], KRIKRI_MODEL)
        self.assertNotIn("think", post.call_args_list[0].kwargs["json"])
        self.assertEqual(post.call_count, 2)
        self.assertEqual(app.session_state["turns"][0]["greek_model"], KRIKRI_MODEL)
        client_class.return_value.chat.completions.create.assert_not_called()

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_failed_cloud_reply_can_resume_locally_using_saved_translation(self, client_class, post):
        nim_call = client_class.return_value.chat.completions.create
        nim_call.side_effect = APITimeoutError(request=httpx.Request("POST", "https://integrate.api.nvidia.com/v1/chat/completions"))
        post.return_value = ollama_response("Ερώτηση")
        app = english_app()
        send(app, "Καούρα")
        self.assertEqual(post.call_count, 1)
        app.segmented_control(key="greek_backend").select("ollama").run()
        self.assertEqual(post.call_count, 1)
        post.side_effect = [krikri_response(), ollama_response("Τσακώνικα")]
        next(b for b in app.button if b.label == "Retry failed step").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(post.call_count, 3)
        self.assertEqual(nim_call.call_count, 1)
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

    def test_nim_keeps_system_and_last_ten_greek_turns(self):
        client = Mock()
        client.chat.completions.create.return_value = nim_response()
        history = [{"ell_in": f"in {i}", "ell_out": f"out {i}", "tsd_in": "private"}
                   for i in range(12)]
        ask_nim(client, "nim-model", history, "current")
        messages = client.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(len(messages), 22)
        self.assertEqual(messages[0], {"role": "system", "content": GREEK_SYSTEM})
        self.assertEqual(messages[1], {"role": "user", "content": "in 2"})
        self.assertEqual(messages[-1], {"role": "user", "content": "current"})
        self.assertNotIn("private", str(messages))

    def test_openai_reasoning_models_use_completion_tokens_and_no_temperature(self):
        client = Mock()
        create = client.chat.completions.create
        create.return_value = nim_response()
        ask_openai_compatible(client, "gpt-5-mini", [], "question", provider="openai", max_tokens=1024)
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["max_completion_tokens"], 1024)
        self.assertNotIn("max_tokens", kwargs)
        self.assertNotIn("temperature", kwargs)
        self.assertEqual(kwargs["reasoning_effort"], "minimal")

    def test_openai_classic_models_keep_temperature_without_reasoning_effort(self):
        client = Mock()
        create = client.chat.completions.create
        create.return_value = nim_response()
        ask_openai_compatible(client, "gpt-4.1-mini", [], "question", provider="openai")
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["temperature"], 0.4)
        self.assertNotIn("reasoning_effort", kwargs)
        self.assertIn("max_completion_tokens", kwargs)

    def test_gemini_uses_low_reasoning_and_reports_its_name_on_empty_reply(self):
        client = Mock()
        create = client.chat.completions.create
        create.return_value = nim_response("Απάντηση")
        ask_openai_compatible(client, "gemini-2.5-flash", [], "question", provider="gemini")
        self.assertEqual(create.call_args.kwargs["reasoning_effort"], "low")
        self.assertEqual(create.call_args.kwargs["max_tokens"], 2048)
        self.assertNotIn("temperature", create.call_args.kwargs)
        create.return_value = nim_response(None)
        with self.assertRaisesRegex(ValueError, "Google Gemini"):
            ask_openai_compatible(client, "gemini-2.5-flash", [], "question", provider="gemini")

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

    @patch.dict(os.environ, {"OPENAI_API_KEY": "", "NVIDIA_API_KEY": ""})
    @patch("openai.OpenAI")
    def test_missing_openai_key_warns_and_locks_sending(self, client_class):
        app = english_app()
        app.segmented_control(key="greek_backend").select("openai").run()
        self.assertFalse(app.exception)
        self.assertIn("OPENAI_API_KEY", app.sidebar.warning[0].value)
        self.assertTrue(app.button(key="send").disabled)
        client_class.assert_not_called()

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_gemini_reply_uses_its_endpoint_model_and_logs_the_provider(self, client_class, post):
        client_class.return_value.chat.completions.create.return_value = nim_response("Απάντηση")
        post.return_value = ollama_response("Τσακώνικα")
        app = english_app()
        app.segmented_control(key="greek_backend").select("gemini").run()
        send(app, "Καούρα")
        self.assertFalse(app.exception)
        self.assertIn("generativelanguage.googleapis.com", client_class.call_args.kwargs["base_url"])
        self.assertEqual(client_class.return_value.chat.completions.create.call_args.kwargs["model"],
                         "gemini-flash-latest")
        self.assertEqual(app.session_state["turns"][-1]["greek_model"], "gemini-flash-latest")

    def test_capitalised_labels_drop_accents_but_keep_letter_diacritics(self):
        cases = {"Μοντέλο": "ΜΟΝΤΕΛΟ", "τσάι": "ΤΣΑΪ", "αύριο": "ΑΥΡΙΟ",
                 "τ̔α σ̌ ν̇": "Τ̔Α Σ̌ Ν̇", "Show Greek": "SHOW GREEK"}
        for text, expected in cases.items():
            self.assertEqual(caps(text), expected)

    def test_nim_rejects_missing_or_truncated_reply(self):
        client = Mock()
        for content, reason in [(None, "stop"), ("partial", "length")]:
            client.chat.completions.create.return_value = nim_response(content, reason)
            with self.assertRaises(ValueError):
                ask_nim(client, "nim-model", [], "question")

    def test_reasoning_model_gets_room_for_reasoning_and_bounded_length_retry(self):
        client = Mock()
        create = client.chat.completions.create
        create.side_effect = [nim_response(None, "length"), nim_response("Ολοκληρωμένη απάντηση")]
        result = ask_nim(client, "openai/gpt-oss-20b", [], "question")
        self.assertEqual(result, "Ολοκληρωμένη απάντηση")
        self.assertEqual([c.kwargs["max_tokens"] for c in create.call_args_list], [2048, 4096])
        self.assertTrue(all(c.kwargs["reasoning_effort"] == "low" for c in create.call_args_list))
        self.assertEqual(create.call_args_list[0].kwargs["messages"],
                         create.call_args_list[1].kwargs["messages"])
        self.assertEqual(create.call_count, 2)

    def test_length_retry_does_not_loop_or_retry_network_errors(self):
        client = Mock()
        create = client.chat.completions.create
        create.return_value = nim_response("unfinished", "length")
        with self.assertRaisesRegex(ValueError, "retry this step"):
            ask_nim(client, "openai/gpt-oss-20b", [], "question")
        self.assertEqual(create.call_count, 2)
        create.reset_mock()
        create.side_effect = httpx.ConnectError("Unavailable")
        with self.assertRaises(httpx.ConnectError):
            ask_nim(client, "openai/gpt-oss-20b", [], "question")
        self.assertEqual(create.call_count, 1)

    def test_other_models_do_not_receive_gpt_reasoning_options(self):
        client = Mock()
        create = client.chat.completions.create
        create.return_value = nim_response()
        ask_nim(client, "another/model", [], "question", max_tokens=1024)
        self.assertNotIn("reasoning_effort", create.call_args.kwargs)
        self.assertEqual(create.call_args.kwargs["max_tokens"], 1024)
        for budget in (0, 4097):
            with self.assertRaises(ValueError):
                ask_nim(client, "another/model", [], "question", max_tokens=budget)

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key", "NIM_MODEL": "old/stale-model"})
    @patch("dotenv.dotenv_values", return_value={"GREEK_BACKEND": "nim", "NIM_MODEL": DEFAULT_NIM_MODEL})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_model_setting_reloads_without_losing_pending_translation(self, client_class, post, values):
        nim_call = client_class.return_value.chat.completions.create
        nim_call.return_value = nim_response("Απάντηση")
        post.return_value = ollama_response("Τσακώνικα")
        app = english_app()
        app.session_state["pending_turn"] = {
            "tsd_in": "Καούρα", "ell_in": "Ερώτηση", "error": "Previous model timed out",
        }
        app.run()
        next(b for b in app.button if b.label == "Retry failed step").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(nim_call.call_args.kwargs["model"], DEFAULT_NIM_MODEL)
        self.assertNotIn("reasoning_effort", nim_call.call_args.kwargs)
        self.assertEqual(post.call_count, 1)
        self.assertEqual(app.session_state["turns"][0]["ell_in"], "Ερώτηση")

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_starter_uses_its_stored_greek_instead_of_translating(self, client_class, post):
        starter = next(s for s in load_texts()["starters"] if s.get("tsd"))
        nim_call = client_class.return_value.chat.completions.create
        nim_call.return_value = nim_response("Απάντηση")
        post.return_value = ollama_response("Τσακώνικα")
        app = english_app()
        app.button(key="starter_0").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(post.call_count, 1)  # only the Greek → Tsakonian reply
        self.assertEqual(nim_call.call_args.args[0] if nim_call.call_args.args else
                         nim_call.call_args.kwargs["messages"][-1]["content"], starter["ell"])
        turn = app.session_state["turns"][0]
        self.assertEqual((turn["tsd_in"], turn["ell_in"]), (starter["tsd"], starter["ell"]))

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_activity_log_records_each_stage_of_a_turn(self, client_class, post):
        client_class.return_value.chat.completions.create.return_value = nim_response("Απάντηση")
        post.side_effect = [ollama_response("Ερώτηση"), ollama_response("Τσακώνικα")]
        app = english_app()
        with self.assertLogs("tsakonian_chat", "INFO") as logs:
            send(app, "Καούρα")
        text = "\n".join(logs.output)
        for expected in ('user message: "Καούρα"', "turn started", "Tsakonian → Greek [leonida] started",
                         'Tsakonian → Greek [leonida] done', '"Ερώτηση"', "Greek reply [nim/",
                         "Greek → Tsakonian [leonida] done", "turn complete", '"Τσακώνικα"'):
            self.assertIn(expected, text)

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_activity_log_records_failures_and_retries(self, client_class, post):
        client_class.return_value.chat.completions.create.side_effect = httpx.ConnectError("down")
        post.return_value = ollama_response("Ερώτηση")
        app = english_app()
        with self.assertLogs("tsakonian_chat", "INFO") as logs:
            send(app, "Καούρα")
            client_class.return_value.chat.completions.create.side_effect = None
            client_class.return_value.chat.completions.create.return_value = nim_response("Απάντηση")
            post.return_value = ollama_response("Τσακώνικα")
            next(b for b in app.button if b.label == "Retry failed step").click().run()
        text = "\n".join(logs.output)
        self.assertIn("ERROR", text)
        self.assertIn("Greek reply [nim/", text)
        self.assertIn("FAILED", text)
        self.assertIn("retry requested; completed stages kept: ell_in", text)
        self.assertIn("Tsakonian → Greek skipped", text)

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_cut_off_nim_reply_recovers_without_repeating_source_translation(self, client_class, post):
        nim_call = client_class.return_value.chat.completions.create
        nim_call.side_effect = [nim_response("partial", "length"), nim_response("Απάντηση")]
        post.side_effect = [ollama_response("Ερώτηση"), ollama_response("Τσακώνικα")]
        app = english_app()
        send(app, "Καούρα")
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(post.call_count, 2)
        self.assertEqual(nim_call.call_count, 2)
        self.assertEqual(app.session_state["turns"][0]["ell_out"], "Απάντηση")
        self.assertIn("Απάντηση<|eot_id|>", post.call_args.kwargs["json"]["prompt"])
        self.assertNotIn("partial", post.call_args.kwargs["json"]["prompt"])

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    @patch("openai.OpenAI")
    def test_dictionary_branding_and_favicon(self, client_class):
        from PIL import Image
        from ui import FAVICON
        with Image.open(FAVICON) as icon:
            self.assertEqual(icon.size, (252, 252))
        app = english_app()
        self.assertFalse(app.exception)
        markup = "\n".join(m.value for m in app.markdown)
        self.assertIn('alt="Tsakonian Digital"', markup)
        self.assertIn('aria-current="page">Digital Lab', markup)

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_nim_timeout_keeps_translation_and_shows_actionable_message(self, client_class, post):
        client_class.return_value.chat.completions.create.side_effect = APITimeoutError(
            request=httpx.Request("POST", "https://integrate.api.nvidia.com/v1/chat/completions"),
        )
        post.return_value = ollama_response("Ερώτηση")
        app = english_app()
        send(app, "Καούρα")
        self.assertFalse(app.exception)
        self.assertIn("completed steps are saved", app.error[0].value)
        self.assertEqual(app.session_state["pending_turn"]["ell_in"], "Ερώτηση")
        self.assertEqual(post.call_count, 1)
        self.assertEqual(app.session_state["turns"], [])

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_chat_pipeline_and_failed_turn_does_not_change_history(self, client_class, post):
        client_class.return_value.chat.completions.create.return_value = nim_response("Απάντηση")
        post.side_effect = [ollama_response("Ερώτηση"), ollama_response("Τσακώνικα")]
        app = english_app()
        self.assertFalse(app.exception)
        send(app, "Καούρα")
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.session_state["turns"], [{
            "tsd_in": "Καούρα", "ell_in": "Ερώτηση", "ell_out": "Απάντηση", "tsd_out": "Τσακώνικα",
            "greek_model": DEFAULT_NIM_MODEL,
        }])
        calls = post.call_args_list
        self.assertEqual(calls[0].kwargs["json"]["model"], calls[1].kwargs["json"]["model"])
        self.assertIn("Translate from Greek to Tsakonian:\n\nΑπάντηση<|eot_id|>",
                      calls[1].kwargs["json"]["prompt"])
        post.side_effect = httpx.ConnectError("Ollama unavailable")
        send(app, "Second question")
        self.assertFalse(app.exception)
        self.assertIn("Ollama unavailable", app.error[0].value)
        self.assertEqual(len(app.session_state["turns"]), 1)
        self.assertEqual(app.session_state["pending_turn"]["tsd_in"], "Second question")
        next(b for b in app.button if b.label == "Clear conversation").click().run()
        self.assertEqual(app.session_state["turns"], [])
        self.assertIsNone(app.session_state["pending_turn"])

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    def test_retry_resumes_each_failed_stage_without_repeating_completed_calls(self):
        previous = {"tsd_in": "old input", "ell_in": "old Greek input",
                    "ell_out": "old Greek reply", "tsd_out": "old reply"}
        for failed_stage in (1, 2, 3):
            with self.subTest(failed_stage=failed_stage), patch("pipeline.httpx.post") as post, \
                    patch("openai.OpenAI") as client_class:
                nim_call = client_class.return_value.chat.completions.create
                error = httpx.ConnectError("Temporary outage")
                post.side_effect = ([error] if failed_stage == 1 else
                                    [ollama_response("Ερώτηση"), error] if failed_stage == 3 else
                                    [ollama_response("Ερώτηση")])
                nim_call.side_effect = error if failed_stage == 2 else None
                nim_call.return_value = nim_response("Απάντηση")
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

                before = (post.call_count, nim_call.call_count)
                app.run()  # A normal rerun must not silently retry a failed request.
                self.assertEqual((post.call_count, nim_call.call_count), before)
                post.side_effect = lambda *args, **kwargs: ollama_response(
                    "Ερώτηση" if "Translate from Tsakonian to Greek:" in kwargs["json"]["prompt"]
                    else "Τσακώνικα")
                nim_call.side_effect = None
                next(b for b in app.button if b.label == "Retry failed step").click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertIsNone(app.session_state["pending_turn"])
                self.assertFalse(app.button(key="send").disabled)
                self.assertEqual(app.session_state["turns"], [previous, {
                    "tsd_in": "Καούρα", "ell_in": "Ερώτηση",
                    "ell_out": "Απάντηση", "tsd_out": "Τσακώνικα",
                    "greek_model": DEFAULT_NIM_MODEL,
                }])
                self.assertEqual(post.call_count - before[0], 2 if failed_stage == 1 else 1)
                self.assertEqual(nim_call.call_count - before[1], 0 if failed_stage == 3 else 1)
                self.assertEqual(nim_call.call_args.kwargs["messages"][1:], [
                    {"role": "user", "content": previous["ell_in"]},
                    {"role": "assistant", "content": previous["ell_out"]},
                    {"role": "user", "content": "Ερώτηση"},
                ])
                calls_after_success = (post.call_count, nim_call.call_count)
                app.run()
                self.assertEqual(len(app.session_state["turns"]), 2)
                self.assertEqual((post.call_count, nim_call.call_count), calls_after_success)

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_repeated_failure_keeps_results_and_discard_allows_another_message(self, client_class, post):
        nim_call = client_class.return_value.chat.completions.create
        nim_call.return_value = nim_response("Απάντηση")
        post.side_effect = [ollama_response("Ερώτηση"), httpx.ConnectError("Still unavailable")]
        app = english_app()
        send(app, "Καούρα")
        post.side_effect = httpx.ConnectError("Still unavailable")
        next(b for b in app.button if b.label == "Retry failed step").click().run()
        self.assertFalse(app.exception)
        self.assertIn("Still unavailable", app.error[0].value)
        self.assertEqual(post.call_count, 3)
        self.assertEqual(nim_call.call_count, 1)
        self.assertEqual(app.session_state["pending_turn"]["ell_out"], "Απάντηση")
        self.assertEqual(app.session_state["turns"], [])
        next(b for b in app.button if b.label == "Discard message").click().run()
        self.assertIsNone(app.session_state["pending_turn"])
        self.assertFalse(app.button(key="send").disabled)
        self.assertFalse(app.error)
        post.side_effect = None
        post.return_value = ollama_response("New translation")
        send(app, "New question")
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["turns"]), 1)
        self.assertEqual(app.session_state["turns"][0]["tsd_in"], "New question")

    @patch("pipeline.httpx.get")
    def test_installed_models_exclude_the_translator_and_tolerate_ollama_being_down(self, get):
        get.side_effect = None
        get.return_value = httpx.Response(200, json={"models": [
            {"name": "leonida:latest"}, {"name": "leonida-q8:latest"}, {"name": "gemma4:e4b"}, {"name": "qwen3:8b"},
        ]}, request=httpx.Request("GET", "http://localhost:11434/api/tags"))
        self.assertEqual(list_ollama_models("http://localhost:11434/v1/"), ["gemma4:e4b", "qwen3:8b"])
        self.assertEqual(get.call_args.args[0], "http://localhost:11434/api/tags")
        get.side_effect = httpx.ConnectError("Ollama is not running")
        self.assertEqual(list_ollama_models(), [])

    def test_nim_model_list_keeps_the_default_first_without_duplicates(self):
        self.assertEqual(parse_model_list(None, "a/model"), ["a/model"])
        self.assertEqual(parse_model_list(" b/model, a/model ,, c/model", "a/model"),
                         ["a/model", "b/model", "c/model"])

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    @patch("pipeline.httpx.post")
    @patch("openai.OpenAI")
    def test_blank_message_is_ignored(self, client_class, post):
        app = english_app()
        send(app, "   ")
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["pending_turn"])
        post.assert_not_called()

    @patch.dict(os.environ, {"NVIDIA_API_KEY": ""})
    @patch("openai.OpenAI")
    def test_missing_nim_key_warns_and_locks_sending_without_stopping_the_app(self, client_class):
        app = english_app()
        self.assertFalse(app.exception)
        self.assertIn("NVIDIA_API_KEY", app.sidebar.warning[0].value)
        self.assertTrue(app.button(key="send").disabled)
        app.segmented_control(key="greek_backend").select("ollama").run()
        self.assertFalse(app.button(key="send").disabled)
        client_class.assert_not_called()

    @patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"})
    @patch("openai.OpenAI")
    def test_interface_language_switches_without_losing_the_conversation(self, client_class):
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
