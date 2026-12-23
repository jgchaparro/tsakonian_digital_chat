"""Quick, offline conversion between the Marneris and Kostakis orthographies.

The models read and write Kostakis. Marneris text is converted on the way in
(to_kostakis) and the reply on the way out (to_marneris). Both are plain rules
plus small word tables, so they run in milliseconds.

* to_kostakis: the converter of the corpus (marneris_rules.py, the code of the one
  in language-garden-tsd), then the exceptions in tables.json.
* to_marneris: the letter rules below, after the exceptions in tables.json.
* tables.json: built from open sources only by scripts/build_orthography.py.
"""

import json
import re
import sys
import types
import unicodedata
from functools import lru_cache
from pathlib import Path

ORTHOGRAPHIES = {"kostakis": "Kostakis", "marneris": "Marneris"}
TABLES = Path(__file__).with_name("tables.json")

# A word with its combining marks and any elision apostrophe on either side.
WORD = re.compile(r"'?[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])*'?")
_MARK = "[\u0300-\u036f]"
_I_SOUND = "(?=(?:[ιηυ]|[εο]\u0301?ι(?!\u0308)))"


def _nfc(text):
    return unicodedata.normalize("NFC", text)


def normalize(text):
    return _nfc(text).replace("’", "'").replace("‘", "'")


def _rules():
    """Import the corpus converter; its word-fix step is replaced by our tables."""
    shim = types.ModuleType("ortho_words")
    shim.apply_word_fixes = lambda text, batch=None: text
    sys.modules.setdefault("ortho_words", shim)
    from . import marneris_rules
    return marneris_rules


@lru_cache(maxsize=1)
def _tables():
    return json.loads(TABLES.read_text(encoding="utf-8"))


def _like(source, target):
    """Give `target` the capitals of `source`."""
    letters = [c for c in source if c.isalpha()]
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return _nfc(unicodedata.normalize("NFD", target).upper())
    if letters and letters[0].isupper():
        for i, c in enumerate(target):
            if c.isalpha():
                return target[:i] + c.upper() + target[i + 1:]
    return target


def apply_table(text, table, fallback=None):
    """Replace words and two-word phrases found in `table` (lower-case keys).

    Phrases match only across plain spaces. Other words go through `fallback`,
    which gets the word and the next one (or "") and may consume both.
    """
    words = list(WORD.finditer(text))
    out, last, i = [], 0, 0
    while i < len(words):
        first = words[i]
        following = words[i + 1] if i + 1 < len(words) else None
        if following and text[first.end():following.start()].strip(" "):
            following = None
        used, new = 1, None
        if following:
            new = table.get(f"{first.group()} {following.group()}".lower())
            if new is not None:
                used = 2
        if new is None:
            new = table.get(first.group().lower())
        if new is None and fallback:
            new, used = fallback(first.group(), following.group() if following else "")
        end = words[i + used - 1].end()
        source = text[first.start():end]
        unchanged = new is None or new.lower() == source.lower()
        out += [text[last:first.start()], source if unchanged else _like(source, new)]
        last, i = end, i + used
    out.append(text[last:])
    return "".join(out)


def marneris_word_rules(word):
    """Letter rules Kostakis -> Marneris (lower case) for a word not in the table."""
    w = unicodedata.normalize("NFD", word.lower())
    # Palatal ν (plain ν before an i sound) is written νν; ν̇ is a plain ν.
    w = re.sub(f"(?<!ν)ν(?!{_MARK}){_I_SOUND}", "νν", w)
    w = w.replace("ν\u0302", "νν")
    # Third person plural: -αϊ, -οϊ, -ωι are -αει, -οει, -ωει; -ούν̇ι is -ούνει.
    w = re.sub("([αο]\u0301?)ι\u0308$", r"\1ει", w)
    w = re.sub("(ω\u0301?)ι$", r"\1ει", w)
    w = re.sub("(ου\u0301|α\u0301)ν\u0307ι$", r"\1νει", w)
    w = w.replace("ν\u0307", "ν").replace("λ\u0323", "λ")
    w = w.replace("τσ\u030c", "τςh").replace("τσ\u0311", "τσ")
    w = w.replace("σ\u030c", "σh").replace("ζ\u030c", "ζh")
    w = w.replace("τ\u0314", "τθ").replace("π\u0314", "πφ").replace("κ\u0314", "κχ")
    return _nfc(w)


def _marneris_fallback(word, following):
    lower = word.lower()
    if lower == "ν\u0302'" and following:
        # ν̂' εμποίκα is written ννιε μποίκα: the augment joins the pronoun.
        augmented = re.match("ε(?![\u0301ι])(?=[βγδζθκλμνξπρσςτφχψ])", unicodedata.normalize("NFD", following.lower()))
        if augmented:
            return f"ννιε {marneris_word_rules(following[1:])}", 2
        return "ννι", 1
    return marneris_word_rules(word), 1


def to_kostakis(text):
    """Text typed in Marneris spelling, in Kostakis spelling."""
    converted = _rules()
    if converted._LEXICON is None:
        converted._LEXICON = _tables()["lexicon"]
    return apply_table(converted.apply_kostakis(normalize(text)), _tables()["to_kostakis"])


def to_marneris(text):
    """Kostakis text in Marneris spelling."""
    return apply_table(normalize(text), _tables()["to_marneris"], _marneris_fallback)
