"""Start Tsakonian Digital Chat: get Leonida Micro 2, check the reply assistant, open the app.

This is what the double-click scripts and the Windows executable run.

    python launcher.py            start the chat in the browser
    python launcher.py --check    self-test without a browser (used to test the executable)
"""

import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))
# Program files, and the folder for the user's .env and logs.
APP = Path(getattr(sys, "_MEIPASS", None) or Path(__file__).resolve().parent)
HOME = Path(sys.executable).parent if FROZEN else APP


def say(message=""):
    print(message, flush=True)


def settings():
    from dotenv import load_dotenv

    load_dotenv(HOME / ".env")
    return os.environ


def prepare_translator(env):
    translator = env.get("TRANSLATOR") or ("endpoint" if env.get("TRANSLATOR_URL") else "micro")
    if translator != "micro":
        return
    import micro

    try:
        micro.download(progress=say)
    except Exception as error:
        # The app retries on the first message, so it still opens.
        say(f"Could not get {micro.NAME} yet: {error}")


def check_assistant(env):
    """Replies come from Ollama unless another provider is set; say what is missing."""
    if env.get("GREEK_BACKEND", "ollama") in ("gemini", "openai"):
        return
    import httpx

    from pipeline import DEFAULT_OLLAMA_MODEL

    url = env.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/").removesuffix("/v1")
    model = env.get("OLLAMA_CHAT_MODEL", DEFAULT_OLLAMA_MODEL)
    try:
        installed = [m["name"] for m in httpx.get(f"{url}/api/tags", timeout=5).json()["models"]]
    except (httpx.HTTPError, ValueError, KeyError):
        say("\nLeonida Micro 2 translates, but the replies need one of these:")
        say(f"  - Ollama (https://ollama.com): install it, start it and run  ollama pull {model}")
        say("  - a Google AI Studio API key: choose AI Studio in the chat's sidebar and paste it")
        say(f"  - an OpenAI API key in {HOME / '.env'}; see .env.example")
        return
    if model in installed or f"{model}:latest" in installed:
        return
    if not sys.stdin.isatty() or input(f"\nDownload the reply model {model} with Ollama now? [Y/n] ").strip().lower() \
            not in ("", "y", "yes"):
        say(f"To download it later:  ollama pull {model}")
        return
    say(f"Downloading {model}; this is several GB and happens only once...")
    try:
        import json

        with httpx.stream("POST", f"{url}/api/pull", json={"model": model}, timeout=None) as response:
            response.raise_for_status()
            shown = None
            for line in response.iter_lines():
                update = json.loads(line)
                if update.get("error"):
                    raise ValueError(update["error"])
                total = update.get("total")
                status = update.get("status", "")
                if total:
                    status += f" {100 * update.get('completed', 0) // total}%"
                if status != shown:
                    print(f"\r{status:<60}", end="", flush=True)
                    shown = status
        say()
    except (httpx.HTTPError, ValueError) as error:
        say(f"\nThe download failed: {error}. To try again:  ollama pull {model}")


def run_streamlit(*options):
    from streamlit.web import cli

    os.chdir(APP)  # .streamlit/config.toml is read from the working directory
    sys.argv = [
        "streamlit", "run", str(APP / "app.py"),
        "--global.developmentMode=false",
        "--server.address=localhost",  # this computer only, not the local network
        "--server.showEmailPrompt=false",
        "--browser.gatherUsageStats=false",
        *options,
    ]
    cli.main()


def check():
    """Model download, both translation directions, the app script and the server."""
    import httpx
    from streamlit.testing.v1 import AppTest

    import micro
    from orthography import to_kostakis, to_marneris

    micro.download(progress=say)
    source = "Καλημέρα. Το σπίτι μας είναι μεγάλο και η φωτιά καίει."
    tsakonian = micro.translate(source, "Greek", "Tsakonian")
    typed = to_marneris(tsakonian)
    assert typed != tsakonian and to_kostakis("τθαν κχάρα") == "τ\u0314αν κ\u0314άρα", typed
    greek = micro.translate(to_kostakis(typed), "Tsakonian", "Greek")
    say(f"Translation: {source} -> {tsakonian}\n  Marneris: {typed}\n  back: {greek}")

    # A real turn in Marneris. No reply assistant is needed: the turn stops there.
    os.environ.update(GREEK_BACKEND="ollama", ORTHOGRAPHY="marneris", OLLAMA_BASE_URL="http://127.0.0.1:9",
                      TSD_CHAT_HOME=tempfile.mkdtemp())  # not the choices remembered in .env
    app = AppTest.from_file(str(APP / "app.py"), default_timeout=300)
    app.session_state["section"] = "chat"
    app.run()
    app.text_input(key="message").set_value(typed)
    app.button(key="send").click().run()
    pending = app.session_state["pending_turn"]
    assert not app.exception, app.exception
    assert pending["ell_in"] and "error" in pending, pending
    say(f"App turn: {pending['tsd_in']} -> {pending['tsd_kostakis']} -> {pending['ell_in']}")

    def probe():
        for _ in range(120):
            time.sleep(1)
            try:
                if httpx.get("http://localhost:8765/_stcore/health", timeout=2).text == "ok":
                    say("Server: OK\nCHECK PASSED")
                    os._exit(0)
            except httpx.HTTPError:
                pass
        say("CHECK FAILED: the server did not start")
        os._exit(1)

    threading.Thread(target=probe, daemon=True).start()
    run_streamlit("--server.headless=true", "--server.port=8765")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.environ.setdefault("TSD_CHAT_HOME", str(HOME))
    # Without this the executable takes itself for a Streamlit development copy.
    os.environ.setdefault("STREAMLIT_GLOBAL_DEVELOPMENT_MODE", "false")
    sys.path.insert(0, str(APP))
    if "--check" in sys.argv:
        check()
        return
    env = settings()
    say("Tsakonian Digital Chat")
    prepare_translator(env)
    check_assistant(env)
    say("\nOpening the chat in your browser. Close this window to stop it.\n")
    run_streamlit()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        traceback.print_exc()
        if FROZEN and sys.stdin.isatty() and "--check" not in sys.argv:
            input("\nPress Enter to close this window.")  # or the error vanishes with it
        sys.exit(1)
