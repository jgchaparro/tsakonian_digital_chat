# Tsakonian Digital Chat

## Quickstart

**Windows, with Python 3.11 or newer:** download or clone this repository and
double-click `Start Tsakonian Chat.bat`. On macOS or Linux run `./start.sh`.

**Windows, without Python:** open the latest successful run of
[Windows executable](https://github.com/jgchaparro/tsakonian_digital_chat/actions/workflows/windows-exe.yml),
download `TsakonianChat-windows`, unzip it and double-click `TsakonianChat.exe`.
Keep the whole folder together. GitHub asks you to sign in to download it, and
Windows may warn about an unsigned program (**More info** → **Run anyway**).

The first start downloads [Leonida Micro 2](https://huggingface.co/jgchaparro/Leonida-Micro-2)
from Hugging Face (2.2 GB, first time only) and prepares it for your computer. Later starts need no download. The chat
then opens in your browser.

Leonida Micro 2 only translates. The Greek **replies** need one of:

- [Ollama](https://ollama.com/), installed and running. The launcher offers to download
  the reply model `gemma4:e4b`.
- A [Google AI Studio API key](https://aistudio.google.com/apikey): choose **AI Studio**
  in the sidebar and paste it ([details](#google-ai-studio)). OpenAI also works, with
  `OPENAI_API_KEY` in a `.env` file next to the program.

## Online, on Streamlit Community Cloud

`streamlit_app.py` runs the chat as a public app. Visitors paste their own Google AI
Studio key, which lasts for their browser session; Ollama and the 8B Leonida are not
offered, nothing is written to `.env` and conversations are not logged.

1. Sign in at <https://share.streamlit.io> with GitHub and create an app.
2. Repository `jgchaparro/tsakonian_digital_chat`, branch `main`, main file
   `streamlit_app.py`. The default Python (3.12) works.
3. Leave **Secrets** empty so that each visitor uses their own key. With
   `GEMINI_API_KEY = "..."` there, everyone uses yours, with its limits and costs.

Leonida Micro 2 takes about 1.2 GB of memory (1.4 GB while it is first prepared). Streamlit states between
[690 MB and 2.7 GB per app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)
(figures of February 2024), so an app given the minimum would not run it. An app
without visitors for 12 hours goes to sleep; after waking it may have to download the
model (2.2 GB) again before the first translation.

Other shared servers can use `streamlit_app.py` too. Do not publish `app.py` itself.

## Chat and translator

The buttons under the header switch between two sections; the conversation is kept.
The settings are in the sidebar, which on a phone opens with **»** at the top left.

- **Translator** (opens first): one text of up to 2000 characters, Greek → Tsakonian or
  Tsakonian → Greek, with a button to copy the result. It uses the translator and
  orthography of the sidebar, and needs no reply assistant or API key.
- **Chat**: talk with Leonida. **I write in**, in the sidebar, says whether your messages
  are in Tsakonian (default) or Greek. Leonida answers in Tsakonian either way, with the
  Greek underneath. A Greek message goes straight to the reply assistant, without
  translation or orthography conversion.

## Orthography: Kostakis or Marneris

Pick the orthography in the sidebar, or set `ORTHOGRAPHY=marneris` in `.env`.
The translator always works in Kostakis. In Marneris mode your message is
converted to Kostakis before translation and the reply is converted back. Switching
also rewrites the conversation on screen. Both converters are rules plus word
tables (`orthography/`), take about a millisecond and use no model.

Accuracy on tsakonika.online sentences that were left out when building the tables:

| Direction | Words matching |
| :--- | ---: |
| Marneris → Kostakis | 97.8 % |
| Kostakis → Marneris (current spelling, with νν) | 92.5 % |
| Kostakis → Marneris → Kostakis | 99.3 % |

Known limits: Marneris writes some words in more than one way; `ένι` / `έν̇ι` and
`τσ'` / `τσ̑'` depend on the meaning; and a word the tables have not seen gets `νν`
before an i sound, which is wrong for some Greek loanwords.

To rebuild the tables, with `language-garden-tsd` checked out next to this folder:

```powershell
.venv/Scripts/python.exe -X utf8 scripts/build_orthography.py
```

This repository is public, so the tables use open sources only.

## Translators

The sidebar's **Translator** (or `TRANSLATOR` in `.env`) chooses:

| Value | Translator |
| :--- | :--- |
| `micro` (default) | Leonida Micro 2 inside the app, on the CPU. Licence CC BY-NC 4.0: non-commercial use only |
| `ollama` | The 8B Leonida through Ollama (below) |
| `endpoint` | A hosted 8B Leonida; the default when `TRANSLATOR_URL` is set |

For the 8B Leonida build the Ollama model once:

```powershell
ollama pull hf.co/jgchaparro/Llama-Leonida-GGUF:Q5_K_M
ollama create leonida -f Modelfile
```

Leonida Micro 2's files live in `%LOCALAPPDATA%\TsakonianDigitalChat\models`
(`~/.cache/tsakonian-digital-chat` elsewhere); `TSD_CHAT_MODELS` changes the folder.
Delete its `leonida-micro-2-int8` folder to download newer weights. A `leonida-micro-int8`
folder left by the first Leonida Micro is no longer used and can be deleted.

## About

Repository: [jgchaparro/tsakonian_digital_chat](https://github.com/jgchaparro/tsakonian_digital_chat).
The app uses the **Tsakonian Digital Lab** branding in its interface.

A small Streamlit chat: Tsakonian → Greek with Leonida Micro 2 → Greek reply
from local Google Gemma 4 E4B → Tsakonian with Leonida Micro 2. Messages written in
Greek skip the first step. A translator section translates single texts both ways.
KriKri, Google AI Studio (Gemini and Gemma) and OpenAI are selectable alternatives.
Greek text appears beneath each message; pipeline details disappear when a turn
completes. The reply assistant receives the last ten completed Greek conversation
turns. **Clear conversation** resets it.
The Greek translation appears directly below each user's message as soon as the
first translation finishes, in smaller grey text. It stays visible during failures
and in the completed conversation. The Greek source of each Leonida reply also
appears directly beneath it, with the same smaller grey text and compact spacing.

## Run on this computer

The local project folder is `Tsakonio/tsakonian_digital_chat`. The steps below
use the 8B Leonida (`TRANSLATOR=ollama`); the quickstart above needs none of them. For a new checkout,
clone the repository:

```powershell
git clone https://github.com/jgchaparro/tsakonian_digital_chat.git
cd tsakonian_digital_chat
python -m venv .venv
```

From the project directory in PowerShell:

```powershell
.venv/Scripts/python.exe -m pip install -r requirements.txt
ollama pull hf.co/jgchaparro/Llama-Leonida-GGUF:Q5_K_M
ollama create leonida -f Modelfile
ollama pull gemma4:e4b
.venv/Scripts/python.exe -m streamlit run app.py
```

Ollama must be running. The Modelfile builds `leonida` from the Leonida
Q5_K_M GGUF and sets the Llama 3.1 chat template. Both translation directions
call only `leonida`. To use another Leonida build, create it under its own name
from a Modelfile with a different `FROM` line and set `LEONIDA_MODEL` in `.env`.

Settings are read from the environment or this directory's `.env`; copy `.env.example`
to `.env` to start one. No key is needed for local assistants. Existing environment
variables take precedence except for the provider and model defaults, which are reread
from `.env` on every Streamlit rerun, and for an AI Studio key saved in `.env`. Edited
provider or local-model defaults update open sessions once, retaining subsequent
selections made in the sidebar and all saved conversation results. This lets **Retry
failed step** use a replacement model without losing the completed translation. Never
commit `.env`.

Other optional settings include `LEONIDA_MODEL`, `OLLAMA_BASE_URL` (native URL or the
previous `/v1` URL) and `OLLAMA_KEEP_ALIVE`. The Greek system prompt asks for 1–3
sentences, up to 60 words.

The default keep-alive is one hour after each translation. The first translation
after startup or unloading still needs to load the weights; subsequent directions
reuse that same loaded model. Local translations use a 180-second read timeout.
Network failures remain available for manual retry, preserving completed steps.

## Translation contract

Leonida Micro 2 (the default) is an NLLB model: one sentence at a time, language
tags `tsd_Grek` and `ell_Grek`, the character map of its repository, greedy
decoding and no prompt (`micro.py`).

With the 8B Leonida, every translation is an independent Ollama `/api/generate` request with exactly
these message contents, serialized using the model's Llama 3.1 chat template:

```text
System: You are a precise translation assistant. Output only the translation, nothing else.
User: Translate from {origin} to {target}:\n\n{source}
```

`origin` and `target` are `Greek` and `Tsakonian`, exchanged for the return
translation. The `\n\n` represents two actual newline characters. Translation
requests use temperature zero and carry no chat history. `pipeline.py` includes
the template's beginning-of-text token, role headers, end-of-turn tokens, assistant
generation header, and the tokenizer's fixed date prelude used during training.

Using `raw: true` bypasses the template embedded in the GGUF and sends the exact
serialized prompt the model was trained on, so a single loaded model translates
both ways. (Leonida Beta's direction-specific GGUFs embedded templates that
prepended a fixed direction; the Leonida GGUF has the standard Llama 3.1
template.)

Empty responses or responses that remain token-limited stop the pipeline; an
unfinished answer is never translated or added to history. Completed steps are
saved in the current browser session. If a step fails, **Retry failed step**
resumes there and runs any remaining steps, reusing earlier translations and
assistant replies. Completed steps remain visible while waiting to retry. New messages
are disabled until the pending message finishes or you choose **Discard message**.
**Clear conversation** clears both completed turns and the pending message.
Pending results are held in memory and do not survive a new browser session or
server restart. Failed turns are added to conversation history only after all
their steps succeed. Pipeline completion verifies connectivity and
request handling; translation quality still needs review by a Tsakonian speaker.

## Greek reply assistant

Settings live in the sidebar. **Reply assistant** switches between **Ollama**
(the default), **AI Studio** and **OpenAI**; **Model** changes with the provider. For
Ollama it lists Google Gemma 4 E4B (default), ILSP KriKri 8B (Greek), the configured
model and every other installed model reported by `/api/tags` (refreshed every 30
seconds; Leonida itself is excluded). **Show Greek translation** hides the Greek lines
for practice, and **Clear conversation** is also in the sidebar. You can switch
providers or models after a failed Greek reply and press **Retry failed step**; the
saved initial translation is reused. Each completed turn records which assistant
produced its Greek reply.

This computer has both local assistants installed. On a new installation,
download the default Google model; download KriKri only if desired:

```powershell
ollama pull gemma4:e4b
ollama pull hf.co/ilsp/Llama-Krikri-8B-Instruct-GGUF:Q4_K_M
```

Local mode uses the selected assistant for the Greek conversation and the single Leonida model
for both translation directions. It sends no Greek reply requests to the cloud.
Every assistant gets the same Greek system prompt and the last ten completed Greek turns;
Ollama ones through its native `/api/chat`. Leonida keeps its exact translation prompts.
Gemma 4 on Ollama runs with thinking disabled to keep short conversation replies responsive.

The official KriKri Q4_K_M weights are about 5 GB; Gemma 4 E4B needs additional
disk space and memory for its model and multimodal components. With
16 GB total RAM and other applications open, both models may not fit in physical
memory together. Ollama may evict and reload models, or Windows may page memory;
local mode can consequently be slower than a cloud assistant. Freeing memory helps
keep the selected assistant and Leonida loaded together. A cloud assistant needs only
Leonida locally.

Default `.env` settings are `GREEK_BACKEND=ollama`, `OLLAMA_CHAT_MODEL=gemma4:e4b`,
and `OLLAMA_CHAT_KEEP_ALIVE=5m`. The old `KRIKRI_KEEP_ALIVE` setting is still
accepted as a fallback.
Local assistants are retained for five minutes after their last reply;
Leonida's keep-alive remains independently configurable.

### Google AI Studio

Choose **AI Studio** to have Google's cloud write the Greek replies with a Gemini or
Gemma model. Only Ollama keeps the conversation on this computer.

1. Press **Get a free key** (<https://aistudio.google.com/apikey>) and create a key.
2. Paste it under **Google AI Studio API key** and press **Connect**. A new key can
   take a minute to start working.
3. Pick the **Model**: Gemini 3.5 Flash-Lite, Gemini 3.1 Flash-Lite or Gemma 4 31B.

With **Remember on this computer** the key is written to `.env` as `GEMINI_API_KEY`;
**Remove key** deletes it. Without it, the key lasts for the browser session. The
checkbox appears only when the app is opened through `localhost`: a visitor of a
shared server can use their own key for their session, but cannot write it to the
server. A key can also be set as `GEMINI_API_KEY` (or `GOOGLE_API_KEY`).

The app opens with Ollama until you choose otherwise. When it is opened through
`localhost`, the chosen assistant and model are remembered in `.env`
(`GREEK_BACKEND` and, for example, `GEMINI_MODEL=gemma-4-31b-it`).

There is no "Sign in with Google". The Gemini API's OAuth needs a Google Cloud project
and OAuth client set up by whoever runs the app, and it does not give a signed-in
visitor their own AI Studio quota.

`GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`; a value outside the three models
is ignored. Google has announced that Gemini 3.1 Flash-Lite shuts down on 7 May 2027.
Gemini models think at `REPLY_REASONING_EFFORT` (`low`); Gemma 4 is asked for minimal
thinking. A reply has up to `REPLY_MAX_TOKENS` (2048) tokens, thinking included; a
reply cut off there is generated once more with twice the budget, up to 4096.
Requests time out after 120 seconds. Which models are free, and their limits, are set
by Google.

### OpenAI

Put `OPENAI_API_KEY` in the environment or `.env` and choose **OpenAI**.
`OPENAI_MODEL` (`gpt-5-mini`) and `OPENAI_MODELS` set the models. Requests time out
after 60 seconds. Without a key the app shows a warning and sending is locked.

Source: [ILSP's official KriKri GGUF model](https://huggingface.co/ilsp/Llama-Krikri-8B-Instruct-GGUF).
Google references: [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
and [Ollama Gemma 4 E4B](https://ollama.com/library/gemma4:e4b).

Ollama references: [generation API and raw prompts](https://docs.ollama.com/api/generate),
[Modelfile templates](https://docs.ollama.com/modelfile).

Google AI Studio references: [API keys](https://ai.google.dev/gemini-api/docs/api-key),
[Gemma on the Gemini API](https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api) and
[OAuth](https://ai.google.dev/gemini-api/docs/oauth).

## Leonida's identity

The Greek reply assistant's system prompt (`GREEK_SYSTEM` in `pipeline.py`)
introduces it as Leonida, a digital assistant for chatting in Greek and Tsakonian
that is here to help the user speak Tsakonian. It knows that the user writes in
Tsakonian, that messages reach it translated into Greek and that its reply is
translated back (the prompt is the same for messages written in Greek), so it asks for clarification when a translation makes no sense.
Leonida's translation prompts are unchanged.

## Interface language and starter phrases

The sidebar's **Language** control switches the interface between English, Greek
and Tsakonian. All interface texts and the starter phrases live in
`assets/i18n.json`; a missing Tsakonian text falls back to English. The Tsakonian
texts are translated once from the Greek ones by Leonida, then reviewed by hand:

```powershell
.venv/Scripts/python.exe -X utf8 scripts/translate_ui.py
```

The script fills only empty `tsd` values, so reviewed corrections are never
overwritten; clear a value to translate it again. When a conversation is empty,
Leonida greets the user and offers the starter phrases as buttons; clicking one
sends it with its stored Greek (`ell`), so the first translation step is skipped. In
Greek input mode the buttons show and send the Greek. Starters without a Tsakonian text
are hidden.

## Activity log

Every session writes to the console and to `logs/activity.log` (1 MB files, 3 kept,
ignored by Git). It records, per session id:

- each message the user types or starter they click;
- each stage with its model, duration, input text and result: Tsakonian → Greek
  (Leonida), the Greek reply (Ollama, AI Studio or OpenAI) and Greek → Tsakonian (Leonida);
- skipped stages, failures, retries, discarded turns and cleared conversations;
- each translation made in the translator section.

The log holds conversation text, so keep it private. Set `LOG_LEVEL` (for example
`WARNING`) in `.env` to log less.

## Appearance

The theme follows the Tsakonian Digital Dictionary: a grey page, white
cards, dark/royal blue accents, Calibri/Segoe UI typography, and matching navigation.
Messages are conversation bubbles: the user's on the right with the brand gradient
and white text, Leonida's on the left in white with the helmet avatar. The message
box and a separate round send button are pinned at the bottom; Enter also sends.
`assets/logo.png` and `assets/favicon.png` are copies of the dictionary's original
brand assets. The helmet is used as the browser favicon and assistant avatar.
`ui.py` and `assets/style.css` hold the presentation; `.streamlit/config.toml`
defines matching light and dark themes. The app follows the system setting or the
theme chosen in Streamlit's menu, and `style.css` switches its colour variables to
match. Both mobile and desktop layouts are supported.

## Checks

```powershell
.venv/Scripts/python.exe -X utf8 -m unittest -v test_lab test_orthography
.venv/Scripts/python.exe -X utf8 launcher.py --check
```

`--check` uses the real Leonida Micro 2 (downloading it if needed): both directions,
one chat turn in Marneris and the web server. The Windows workflow runs it on the
built executable.

These tests cover the exact bidirectional prompts and single model name,
keep-alive, Greek history, rejected empty/truncated replies, and the Streamlit
chat flow including retries at each stage, repeated failures, reuse of completed
results, discarding a pending message, and conversation clearing. Network calls
are mocked, so these tests need neither model access nor API credits.
They also cover the thinking settings, bounded output-limit recovery, and branded
asset loading. Desktop/mobile browser checks verify the favicon and page layout.
Local-backend tests cover Greek chat history, no API-key requirement, reuse of
the same Leonida model, incomplete answers, and switching a failed cloud reply
to KriKri without rerunning the source translation.
Message checks verify translation placement for both speakers, persistence after
retry, HTML escaping, and removal of completed pipeline details. Sidebar checks
cover the installed-model list, the three AI Studio models, entering, saving, rejecting
and removing its key, blank messages and switching the interface language without
losing the conversation.

The AI Studio route has been checked with mocked replies and with a rejected key
against Google's endpoint (2026-12-25), not yet with a live generation.

The current default is local Google Gemma 4 E4B. Live Greek checks completed in
26.2 seconds on the first request and 13.5–15.5 seconds on subsequent requests.
These are small conversational checks, not a Greek accuracy benchmark.
A complete browser chat turn using Gemma and the same Leonida translator took
57.2 seconds. All 20 automated checks pass. Desktop/mobile checks measured the
same 4.16-pixel text-to-Greek gap for both speakers and confirmed that completed
messages have no pipeline expander or progress panel.

## Hosted translator

Optional: set `TRANSLATOR_URL` to a private OpenAI-style `/v1/completions` endpoint,
with `TRANSLATOR_TOKEN` (or `HF_TOKEN`). The same raw Llama 3.1 prompt is sent; Ollama
is used when the URL is empty.
