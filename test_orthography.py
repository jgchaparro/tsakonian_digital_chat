"""Orthography conversion, the in-app Leonida Micro and their use in the chat (model calls mocked)."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

import micro
from orthography import to_kostakis, to_marneris

APP = str(Path(__file__).with_name("app.py"))


class ConversionTests(unittest.TestCase):
    def test_letters_are_converted_in_both_directions(self):
        for kostakis, marneris in [
            ("τ̔αν", "τθαν"), ("κ̔άρα", "κχάρα"), ("π̔ουρ", "πφουρ"),
            ("σ̌ίνα", "σhίνα"), ("ατσ̌έ", "ατςhέ"), ("τσ̑αι", "τσαί"),
            ("όν̇ι", "ο 'νι"), ("Ν̂' εμποίκα", "Ννιε μποίκα"), ("έν̇ι", "ένι"), ("ένι", "έννι"),
        ]:
            with self.subTest(kostakis=kostakis):
                self.assertEqual(to_kostakis(marneris), kostakis)
                self.assertEqual(to_marneris(kostakis), marneris)

    def test_punctuation_capitals_and_other_text_are_kept(self):
        self.assertEqual(to_marneris("Κ̔άρα, ΚΑΛ̣ΟΙ… «OpenAI» 2026!"), "Κχάρα, ΚΑΛΟΙ… «OpenAI» 2026!")
        self.assertEqual(to_kostakis("Κχάρα; Ναι."), "Κ̔άρα; Ναι.")
        self.assertEqual(to_marneris(""), "")


class MicroTests(unittest.TestCase):
    def test_text_is_split_into_sentences_but_not_at_abbreviations(self):
        self.assertEqual(micro.split_sentences("Καλημέρα! Τι κάνεις; Ο κ. Γιάννη ήρθε. «Ναι.» Πάμε…"),
                         ["Καλημέρα!", "Τι κάνεις;", "Ο κ. Γιάννη ήρθε.", "«Ναι.»", "Πάμε…"])

    def test_only_greek_and_tsakonian_are_translated(self):
        with self.assertRaises(ValueError):
            micro.translate("Hello", "English", "Greek")


class ChatTests(unittest.TestCase):
    def setUp(self):
        for patcher in (
            patch.dict(os.environ, {"GEMINI_API_KEY": "", "TRANSLATOR": "", "TRANSLATOR_URL": "",
                                    "ORTHOGRAPHY": "kostakis"}),
            patch("dotenv.dotenv_values", return_value={"GREEK_BACKEND": "ollama"}),
            patch("pipeline.httpx.get", side_effect=httpx.ConnectError("Ollama is not running")),
            patch("activity_log.setup_logging"),
            patch("micro.is_ready", return_value=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.translate = patch("micro.translate", side_effect=["Ερώτηση", "Τ̔αν κ̔άρα"]).start()
        self.reply = patch("pipeline.httpx.post", return_value=httpx.Response(
            200, json={"message": {"content": "Απάντηση"}},
            request=httpx.Request("POST", "http://localhost:11434/api/chat"))).start()
        self.addCleanup(patch.stopall)

    def chat(self, orthography, message):
        app = AppTest.from_file(APP)
        app.session_state["ui_lang"] = "en"
        app.session_state["orthography"] = orthography
        app.session_state["section"] = "chat"
        app.run()
        app.text_input(key="message").set_value(message)
        app.button(key="send").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        return app

    def shown(self, app, message):
        return app.chat_message[message].text[0].value

    def test_leonida_micro_is_the_default_translator(self):
        app = self.chat("kostakis", "Κ̔άρα")
        self.assertEqual(app.selectbox(key="translator_backend").value, "micro")
        self.assertEqual([c.args for c in self.translate.call_args_list],
                         [("Κ̔άρα", "Tsakonian", "Greek"), ("Απάντηση", "Greek", "Tsakonian")])
        self.assertEqual(self.reply.call_count, 1)  # the reply only; no Ollama translation
        self.assertEqual(self.shown(app, 1), "Τ̔αν κ̔άρα")

    def test_marneris_is_converted_for_the_model_and_back_for_the_reader(self):
        app = self.chat("marneris", "Κχάρα")
        self.assertEqual(self.translate.call_args_list[0].args, ("Κ̔άρα", "Tsakonian", "Greek"))
        self.assertEqual(self.shown(app, 0), "Κχάρα")
        self.assertEqual(self.shown(app, 1), "Τθαν κχάρα")
        self.assertEqual(app.session_state["turns"][0]["tsd_out"], "Τ̔αν κ̔άρα")
        # Changing the orthography rewrites the saved conversation without new model calls.
        app.segmented_control(key="orthography").select("kostakis").run()
        self.assertEqual(self.shown(app, 0), "Κ̔άρα")
        self.assertEqual(self.shown(app, 1), "Τ̔αν κ̔άρα")
        self.assertEqual(self.translate.call_count, 2)

    def test_greek_input_is_never_converted_from_marneris(self):
        self.translate.side_effect = ["Τ̔αν κ̔άρα"]
        app = AppTest.from_file(APP)
        app.session_state["ui_lang"] = "en"
        app.session_state["orthography"] = "marneris"
        app.session_state["input_lang"] = "el"
        app.session_state["section"] = "chat"
        app.run()
        app.text_input(key="message").set_value("Τι ψάχνεις;")
        app.button(key="send").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(self.shown(app, 0), "Τι ψάχνεις;")
        self.assertEqual(self.shown(app, 1), "Τθαν κχάρα")
        self.assertEqual(self.reply.call_args.kwargs["json"]["messages"][-1]["content"], "Τι ψάχνεις;")

    def test_translator_reads_and_writes_marneris(self):
        self.translate.side_effect = ["Ερώτηση", "Τ̔αν κ̔άρα"]
        app = AppTest.from_file(APP)
        app.session_state["ui_lang"] = "en"
        app.session_state["orthography"] = "marneris"
        app.session_state["section"] = "translator"
        app.session_state["direction"] = "tsd_el"
        app.run()
        app.text_area(key="source_text").set_value("Κχάρα")
        app.button(key="translate").click().run()
        self.assertEqual(self.translate.call_args.args, ("Κ̔άρα", "Tsakonian", "Greek"))
        app.segmented_control(key="direction").select("el_tsd").run()
        app.button(key="translate").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.code[0].value, "Τθαν κχάρα")


if __name__ == "__main__":
    unittest.main()
