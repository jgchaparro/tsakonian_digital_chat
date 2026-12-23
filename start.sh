#!/usr/bin/env sh
# Start Tsakonian Digital Chat on macOS or Linux. Needs Python 3.11 or newer.
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt
exec .venv/bin/python launcher.py "$@"
