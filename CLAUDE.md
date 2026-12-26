# Tsakonian Digital Chat

This is a standalone repository. The Streamlit interface retains the Tsakonian
Digital Lab branding and shares the dictionary's visual style.

## Architecture

- `app.py`: the translator (opens first) and chat sections, assistant settings, saved
  pipeline stages and retries. A chat message written in Greek skips the first translation.
  Settings belong in the sidebar; only the translation direction sits above its text box.
- `micro.py`: the default translator, Leonida Micro 2 (NLLB) run in the app through
  CTranslate2; downloads it from Hugging Face and converts it to int8 without PyTorch.
- `pipeline.py`: the 8B Leonida translator (Ollama or hosted endpoint) and the Greek
  replies, which use local Google Gemma 4 E4B by default. KriKri, Google AI Studio (Gemini
  and Gemma, native API) and OpenAI are optional. Keys come from the environment or `.env`;
  the AI Studio key can also be pasted in the sidebar, and is saved to `.env` only when the
  app is opened through localhost. Through localhost, the chosen assistant and model are
  also remembered in `.env`.
- `streamlit_app.py`: entry point for Streamlit Community Cloud and other shared servers. It
  runs `app.py` in public mode (`TSD_CHAT_PUBLIC`): visitor AI Studio keys only, no Ollama,
  no `.env` writes, and lower-memory CTranslate2 settings.
- `ui.py`, `assets/`, `.streamlit/config.toml`: presentation and original brand assets.
- `orthography/`: Marneris ⇄ Kostakis conversion. `marneris_rules.py` (the code of the
  converter in `language-garden-tsd`, without its comments) and `tables.json` are written by
  `scripts/build_orthography.py`; never edit them by hand.
- `launcher.py`, `Start Tsakonian Chat.bat`, `start.sh`: one-click start.
  `TsakonianChat.spec` and `.github/workflows/windows-exe.yml`: the Windows executable.
- `test_lab.py`, `test_orthography.py`: mocked pipeline, conversion and Streamlit checks.

## Working conventions

- Models read and write Kostakis. Convert Marneris at the edges of the app only; store
  Kostakis in the conversation.
- This repository is public: put only open-source data in it (never the Kostakis
  dictionary or other closed sources).
- Preserve the 8B Leonida's exact system/user translation prompts and raw Llama 3.1
  template. Both translation directions must use the same configured model.
- Preserve completed stages when retrying; never append partial turns to history.
- Keep Greek text directly beneath each speaker's Tsakonian text with matching
  spacing (a message typed in Greek is shown alone). Completed turns have no pipeline
  panel.
- Keep `.env`, secrets, virtual environments, logs and model weights out of Git.
- Commit and push only when requested.

## Local commands

Run from this repository's directory in PowerShell:

```powershell
.venv/Scripts/python.exe -X utf8 -m unittest -q test_lab test_orthography
.venv/Scripts/python.exe -m streamlit run app.py
```

See `README.md` and `.env.example` for setup and model configuration. Network
calls are mocked in the test suite; automated checks need no API credentials or
running models.
