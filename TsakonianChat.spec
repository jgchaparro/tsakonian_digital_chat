# PyInstaller build of the Windows executable:  pyinstaller --noconfirm TsakonianChat.spec
from PyInstaller.utils.hooks import collect_all

# app.py and its modules are read as files by Streamlit, which runs app.py itself.
datas = [(name, ".") for name in ("app.py", "pipeline.py", "ui.py", "activity_log.py", "micro.py")]
datas += [("orthography/*.py", "orthography"), ("orthography/tables.json", "orthography"),
          ("assets", "assets"), (".streamlit/config.toml", ".streamlit")]
binaries, hiddenimports = [], ["micro", "pipeline", "ui", "activity_log", "orthography", "orthography.marneris_rules"]
for package in ("streamlit", "ctranslate2", "tokenizers", "safetensors", "huggingface_hub", "openai", "dotenv", "httpx"):
    package_datas, package_binaries, package_imports = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_imports

analysis = Analysis(["launcher.py"], pathex=["."], datas=datas, binaries=binaries, hiddenimports=hiddenimports,
                    excludes=["torch", "transformers", "tensorflow", "tkinter"])
exe = EXE(PYZ(analysis.pure), analysis.scripts, [], exclude_binaries=True, name="TsakonianChat",
          console=True, icon="assets/favicon.png")
COLLECT(exe, analysis.binaries, analysis.datas, name="TsakonianChat")
