"""Entry point for a shared server, such as Streamlit Community Cloud.

Runs app.py as a public app: each visitor pastes a Google AI Studio key, Ollama is not
offered, nothing is written to .env and conversations are not logged.
On your own computer, run app.py.
"""

import os
import runpy
from pathlib import Path

os.environ["TSD_CHAT_PUBLIC"] = "1"
os.environ.setdefault("LOG_LEVEL", "WARNING")
# The server reports all its processors but grants about two.
os.environ.setdefault("TSD_CHAT_THREADS", "2")
# Without MKL, loading Leonida Micro peaks at 1.1 GB instead of 2.2 GB, with the same
# output. It must be set before CTranslate2 is first used.
os.environ.setdefault("CT2_USE_MKL", "0")
# Streamlit reruns this file on every interaction, so app.py has to run again each time.
runpy.run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
