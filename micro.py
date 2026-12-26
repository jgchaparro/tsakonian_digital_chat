"""Leonida Micro 2 inside the app: download once from Hugging Face, run on the CPU.

Leonida Micro 2 is an NLLB-200 (M2M100) translator, so Ollama cannot run it. It runs
here through CTranslate2 with int8 weights. The app downloads them ready-made (1.1 GB)
if the model repository has a ct2_int8/ folder, made with convert(); new weights there
need a new one. Without that folder, as now, the app downloads the fp16 weights
(2.2 GB) and converts them itself. No PyTorch is needed for any of this.

Command line (download now and translate a test sentence):

    python micro.py
"""

import json
import os
import re
import shutil
import sys
import threading
import unicodedata
from pathlib import Path

REPO = "jgchaparro/Leonida-Micro-2"
NAME = "Leonida Micro 2"
LANGUAGES = {"Tsakonian": "tsd_Grek", "Greek": "ell_Grek"}
MAX_TOKENS = 256  # sentence length the model was trained with
EXTRA_FILES = ("tokenizer.json", "tsd_charmap.json")
FREE_SPACE = 5 * 1024**3  # weights, converted model and some margin

# Sentence ends followed by the capital of the next sentence; a single letter
# before a full stop (κ. Γιάννη) is an abbreviation. ";" is the Greek question mark.
_SENTENCE_END = re.compile(
    r"(?:(?<=[!?;;…])|(?<=\.)(?<!\b\w\.))([\"»”')]*)\s+(?=[\"«“'(—–-]*[A-ZΑ-ΩΆ-ΏΪΫ])")
# Streamlit imports this module again after a change to the code. The loaded model is kept
# on sys, which is never reloaded, so that a second copy of it is not loaded beside the first.
_shared = sys.__dict__.setdefault("_leonida_micro", {"lock": threading.Lock()})


def models_dir():
    if os.environ.get("TSD_CHAT_MODELS"):
        return Path(os.environ["TSD_CHAT_MODELS"])
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "TsakonianDigitalChat" / "models"
    return Path.home() / ".cache" / "tsakonian-digital-chat"


def model_path():
    return models_dir() / "leonida-micro-2-int8"


def is_ready():
    return (model_path() / "model.bin").is_file()


def download(progress=print):
    """Make the model available on this computer; does nothing if it already is."""
    with _shared["lock"]:
        _download(progress)
    return model_path()


def _download(progress):
    if is_ready():
        return
    from huggingface_hub import list_repo_files, snapshot_download

    models_dir().mkdir(parents=True, exist_ok=True)
    staging, output = models_dir() / "download", models_dir() / "converting"
    exported = any(name.startswith("ct2_int8/") for name in list_repo_files(REPO))
    if not exported and shutil.disk_usage(models_dir()).free < FREE_SPACE:
        raise OSError(f"Leonida Micro needs 5 GB of free disk space for its first setup, in {models_dir()}.")
    size = "1.1 GB" if exported else "2.2 GB"
    progress(f"Downloading {NAME} from Hugging Face ({size}, first time only)...")
    wanted = ["ct2_int8/*"] if exported else ["model.safetensors", "config.json"]
    # An interrupted download continues from here the next time.
    snapshot_download(REPO, local_dir=staging, allow_patterns=[*wanted, *EXTRA_FILES])
    shutil.rmtree(output, ignore_errors=True)
    if exported:
        shutil.copytree(staging / "ct2_int8", output)
    else:
        progress(f"Preparing {NAME} for this computer (a few minutes, first time only)...")
        convert(staging, output)
    for name in EXTRA_FILES:
        shutil.copyfile(staging / name, output / name)
    # The rename is last, so a half-written model is never taken for a ready one.
    shutil.rmtree(model_path(), ignore_errors=True)
    output.rename(model_path())
    shutil.rmtree(staging, ignore_errors=True)
    progress(f"{NAME} is ready.")


def convert(source, output):
    """Hugging Face M2M100 weights to an int8 CTranslate2 model, using numpy only.

    The same layout as CTranslate2's own Transformers converter, which needs PyTorch.
    """
    import numpy as np
    from ctranslate2.converters import utils
    from ctranslate2.specs import common_spec, transformer_spec
    from safetensors import safe_open
    from tokenizers import Tokenizer

    source = Path(source)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config["model_type"] != "m2m_100" or config["activation_function"] != "relu":
        raise ValueError(f"{REPO} is no longer the expected NLLB model; update the app.")

    def tensor(name):
        # Reopened each time, so the pages of tensors already converted are released.
        with safe_open(source / "model.safetensors", framework="np") as weights:
            # A writable fp32 copy: quantization edits in place. The stored weights are fp16.
            return np.array(weights.get_tensor(name), dtype=np.float32)

    def linear(spec, name):
        spec.weight = tensor(f"{name}.weight")
        spec.bias = tensor(f"{name}.bias")

    def norm(spec, name):
        spec.gamma = tensor(f"{name}.weight")
        spec.beta = tensor(f"{name}.bias")

    def attention(spec, name, self_attention):
        parts = [common_spec.LinearSpec() for _ in range(3)]
        for part, projection in zip(parts, ("q_proj", "k_proj", "v_proj")):
            linear(part, f"{name}.{projection}")
        if self_attention:
            utils.fuse_linear(spec.linear[0], parts)
        else:
            utils.fuse_linear(spec.linear[0], parts[:1])
            utils.fuse_linear(spec.linear[1], parts[1:])
        linear(spec.linear[-1], f"{name}.out_proj")

    spec = transformer_spec.TransformerSpec.from_config(
        (config["encoder_layers"], config["decoder_layers"]), config["encoder_attention_heads"],
        pre_norm=True, activation=common_spec.Activation.RELU, layernorm_embedding=False)
    embeddings = tensor("model.shared.weight")
    positions = _positions(config["max_position_embeddings"], config["d_model"])
    for side, layers in (("encoder", spec.encoder), ("decoder", spec.decoder)):
        layers.scale_embeddings = config["d_model"] ** 0.5 if config["scale_embedding"] else 1.0
        layers.position_encodings.encodings = positions
        (layers.embeddings[0] if isinstance(layers.embeddings, list) else layers.embeddings).weight = embeddings
        norm(layers.layer_norm, f"model.{side}.layer_norm")
        for i, layer in enumerate(layers.layer):
            name = f"model.{side}.layers.{i}"
            attention(layer.self_attention, f"{name}.self_attn", True)
            norm(layer.self_attention.layer_norm, f"{name}.self_attn_layer_norm")
            if side == "decoder":
                attention(layer.attention, f"{name}.encoder_attn", False)
                norm(layer.attention.layer_norm, f"{name}.encoder_attn_layer_norm")
            linear(layer.ffn.linear_0, f"{name}.fc1")
            linear(layer.ffn.linear_1, f"{name}.fc2")
            norm(layer.ffn.layer_norm, f"{name}.final_layer_norm")
            # Quantize layer by layer, so the whole fp32 model is never in memory.
            layer.validate()
            layer._quantize("int8")
    spec.decoder.projection.weight = embeddings  # tied to the input embeddings

    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    size = config["vocab_size"]
    tokens = [tokenizer.id_to_token(i) for i in range(min(size, tokenizer.get_vocab_size()))]
    tokens += [f"madeupword{i}" for i in range(size - len(tokens))]
    spec.register_source_vocabulary(tokens)
    spec.register_target_vocabulary(tokens)
    spec.config.bos_token = "<s>"
    spec.config.eos_token = "</s>"
    spec.config.unk_token = "<unk>"
    spec.config.decoder_start_token = tokens[config["decoder_start_token_id"]]
    spec.config.add_attribute("loader", "M2M100Loader")

    spec.validate()
    spec._alias_variables()  # one copy of the shared embeddings
    spec._quantize("int8", variable_filter=lambda name: "/layer_" not in name)
    Path(output).mkdir(parents=True, exist_ok=True)
    spec.save(str(output))


def _positions(count, width):
    """M2M100's sinusoidal position table, which is computed rather than stored."""
    import numpy as np

    offset, half = 2, width // 2
    steps = np.exp(np.arange(half, dtype=np.float32) * -np.float32(np.log(10000) / (half - 1)))
    angles = np.arange(offset, count + offset, dtype=np.float32)[:, None] * steps[None, :]
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=1).astype(np.float32)


def _load():
    download()
    with _shared["lock"]:
        if "engine" not in _shared:
            import ctranslate2
            from tokenizers import Tokenizer

            path = model_path()
            charmap = json.loads((path / "tsd_charmap.json").read_text(encoding="utf-8"))["charmap"]
            _shared["engine"] = (
                ctranslate2.Translator(str(path), device="cpu", compute_type="int8",
                                       intra_threads=int(os.environ.get("TSD_CHAT_THREADS")
                                                         or min(8, os.cpu_count() or 4))),
                Tokenizer.from_file(str(path / "tokenizer.json")),
                str.maketrans(charmap),
                str.maketrans({mapped: original for original, mapped in charmap.items()}),
            )
    return _shared["engine"]


def split_sentences(line):
    """The model was trained on single sentences."""
    parts = _SENTENCE_END.split(line.strip())
    # split() alternates sentences and the closing quotes kept by the pattern.
    return [sentence + closing for sentence, closing in zip(parts[::2], parts[1::2] + [""]) if sentence]


def translate(text, origin, target):
    """Translate between "Greek" and "Tsakonian" (Kostakis spelling), greedily."""
    if (origin, target) not in {("Tsakonian", "Greek"), ("Greek", "Tsakonian")}:
        raise ValueError("Translation must be between Greek and Tsakonian.")
    translator, tokenizer, encode_marks, decode_marks = _load()
    lines = [split_sentences(line) for line in unicodedata.normalize("NFC", text).split("\n")]
    batch = []
    for sentence in (sentence for line in lines for sentence in line):
        tokens = tokenizer.encode(sentence.translate(encode_marks), add_special_tokens=False).tokens
        if len(tokens) > MAX_TOKENS - 2:
            raise ValueError("A sentence is too long for Leonida Micro 2. Try shorter sentences.")
        batch.append([LANGUAGES[origin], *tokens, "</s>"])
    if not batch:
        raise ValueError("There is nothing to translate.")
    results = translator.translate_batch(
        batch, target_prefix=[[LANGUAGES[target]]] * len(batch), beam_size=1,
        max_decoding_length=MAX_TOKENS + 1, max_batch_size=4)  # a long text needs more memory
    translations = []
    for result in results:
        output = result.hypotheses[0]
        if len(output) > MAX_TOKENS:
            raise ValueError("Leonida reached its output limit. Try a shorter message.")
        ids = [tokenizer.token_to_id(token) for token in output]
        translation = tokenizer.decode(ids, skip_special_tokens=True).translate(decode_marks)
        translations.append(unicodedata.normalize("NFC", translation).strip())
    if not all(translations):
        raise ValueError("Leonida returned an empty translation.")
    remaining = iter(translations)
    return "\n".join(" ".join(next(remaining) for _ in line) for line in lines).strip()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    download()
    tsakonian = translate("Καλημέρα, τι κάνεις;", "Greek", "Tsakonian")
    print(f"Καλημέρα, τι κάνεις; -> {tsakonian} -> {translate(tsakonian, 'Tsakonian', 'Greek')}")
