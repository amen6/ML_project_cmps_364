"""Text normalisation for questions and aliases (Arabic and Latin script).

The question and every alias go through the same ``normalize`` so that spelling variants
meet: ``تبولة`` / ``تبوله`` / ``التَّبولة`` and ``Tabbouleh`` / ``tabbouleh``.

Owner: Member 3. See README.md.
"""

from __future__ import annotations

import re

# Arabic harakat, tanween, shadda, sukun (U+064B-U+0652) and the superscript alef (U+0670).
_DIACRITICS = re.compile("[ً-ْٰ]")
_TATWEEL = "ـ"
_LETTERS = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ة": "ه",
        "ؤ": "و",
        "ئ": "ي",
    }
)
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Arabic: drop diacritics (U+064B-U+0652, U+0670) and tatweel (U+0640); أ إ آ ٱ -> ا;
    ى -> ي; ة -> ه; ؤ -> و; ئ -> ي. Latin: lowercase. Punctuation -> space; collapse spaces.

    "Punctuation" is every character that is not a letter, a digit or a space (so ``?``,
    ``،``, ``؟``, ``'``, ``-`` all become spaces).
    """
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    text = text.translate(_LETTERS).lower()
    text = "".join(c if c.isalnum() or c.isspace() else " " for c in text)
    return _SPACES.sub(" ", text).strip()


def tokens(text: str) -> list[str]:
    """``normalize(text)`` split on spaces."""
    return normalize(text).split()
