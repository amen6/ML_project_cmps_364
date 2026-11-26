"""Entity linking: find the dish, condition, allergen and nutrient a question is about.

    from foodkg.qa.link import link
    aliases = pd.read_csv(path("aliases"))
    link("هل التبولة مناسبة لمرضى السكري؟", aliases)
    # {"dish": "dish:arab:tabbouleh", "condition": "cond:diabetes", "allergen": None,
    #  "nutrient": None, "matches": [("التبولة", "dish:arab:tabbouleh", 100.0), ...]}

How (docs/members/3-moussa-m2-retriever.md, S5):
1. The question and every alias are normalised the same way (``qa.normalize``).
2. Exact first: an alias matches when its tokens appear consecutively in the question's
   tokens. Longer aliases are checked first; the longest match per node type wins.
   Arabic attached prefixes: the first matched token may also carry one of و ف ب ل ك, or
   لل for ال (للقلب matches القلب; لورق عنب matches ورق عنب). The word as written is always
   tried first. (A decision beyond the playbook's wording, noted in the PR.)
3. Fuzzy only if no dish matched exactly: ``rapidfuzz.fuzz.partial_ratio(alias, question)``
   >= ``fuzzy_threshold`` (90, configs/m2.yaml) over the dish aliases; best score wins, ties
   go to the longer alias.
4. Nutrients by keyword (``NUTRIENT_WORDS``): ``saturated`` before ``fat``; a sugar word is
   the nutrient unless it is part of a matched condition alias (``blood sugar``).
5. Words of the matched dish name are not matched again as a condition, allergen or
   nutrient (``Potato egg salad`` is not an egg question by itself).

Owner: Member 3. See README.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from rapidfuzz import fuzz

from foodkg import schema
from foodkg.qa.normalize import normalize

# Checked in this order: "saturated" before "fat" (a saturated-fat question also says "fat").
# Words are normalised before matching, so ة/ه and أ/ا spellings need not be listed twice.
NUTRIENT_WORDS: dict[str, list[str]] = {
    "saturated_fat": [
        "saturated fat",
        "saturated fats",
        "saturated",
        "sat fat",
        "دهون مشبعة",
        "الدهون المشبعة",
        "مشبعة",
    ],
    "fat": ["fat", "fats", "fatty", "دهون", "الدهون", "دهن", "دسم", "دسمة"],
    "sugars": ["sugar", "sugars", "sugary", "سكر", "السكر", "سكريات", "السكريات"],
    "salt": ["salt", "salty", "sodium", "ملح", "الملح", "مالح", "مالحة", "صوديوم", "الصوديوم"],
}

# node type in aliases.csv -> key in link()'s result
_KINDS = {"dish": "dish", "cond": "condition", "allergen": "allergen"}


@dataclass(frozen=True)
class _Alias:
    alias: str  # as written in aliases.csv
    norm: str  # normalised
    toks: tuple[str, ...]
    node_id: str
    kind: str  # dish / cond / allergen


def _index(aliases: pd.DataFrame) -> list[_Alias]:
    """Normalised aliases, longest first (by tokens, then characters, then text)."""
    out = []
    for node_id, alias in zip(aliases["node_id"], aliases["alias"], strict=True):
        norm = normalize(str(alias))
        kind = schema.node_type(node_id)
        if norm and kind in _KINDS:
            out.append(_Alias(str(alias), norm, tuple(norm.split()), node_id, kind))
    out.sort(key=lambda a: (-len(a.toks), -len(a.norm), a.norm, a.node_id))
    return out


# The alias table is the same for thousands of questions: build its index once per frame.
# The frame is kept in the cache so its id() cannot be reused by another object.
_CACHE: dict[int, tuple[pd.DataFrame, list[_Alias]]] = {}


def _cached_index(aliases: pd.DataFrame) -> list[_Alias]:
    hit = _CACHE.get(id(aliases))
    if hit is None or hit[0] is not aliases:
        if len(_CACHE) >= 8:
            _CACHE.clear()
        hit = (aliases, _index(aliases))
        _CACHE[id(aliases)] = hit
    return hit[1]


# Arabic one-letter words written joined to the next word: و (and), ف (so), ب (with),
# ل (for), ك (like). "لل" is ل + ال with the alef dropped: للقلب = ل + القلب.
_PROCLITICS = ("و", "ف", "ب", "ل", "ك")


def _first_token_forms(tok: str) -> set[str]:
    """``tok`` as written, plus ``tok`` without one attached Arabic prefix (at least 2 letters
    left). Only the first token of an alias may carry the prefix: للقلب, لورق عنب."""
    forms = {tok}
    if tok.startswith("لل") and len(tok) >= 4:
        forms.add("ال" + tok[2:])
    if tok[:1] in _PROCLITICS and len(tok) >= 3:
        forms.add(tok[1:])
    return forms


def _match_at(toks: list[str], i: int, sub: tuple[str, ...]) -> bool:
    n = len(sub)
    return (
        i + n <= len(toks)
        and tuple(toks[i + 1 : i + n]) == sub[1:]
        and sub[0] in _first_token_forms(toks[i])
    )


def _find(toks: list[str], sub: tuple[str, ...], taken: set[int]) -> set[int]:
    """Token positions of the first run of ``sub`` in ``toks`` that uses no ``taken``
    position (first token may carry an Arabic prefix); empty set if none."""
    n = len(sub)
    for i in range(len(toks) - n + 1):
        span = set(range(i, i + n))
        if _match_at(toks, i, sub) and not taken & span:
            return span
    return set()


_NUTRIENT_TOKENS = {
    nutrient: sorted((tuple(normalize(w).split()) for w in words), key=len, reverse=True)
    for nutrient, words in NUTRIENT_WORDS.items()
}


def _nutrient(toks: list[str], taken: set[int]) -> str | None:
    """First nutrient (in NUTRIENT_WORDS order) whose word appears outside ``taken`` tokens."""
    for nutrient, words in _NUTRIENT_TOKENS.items():
        if any(_find(toks, w, taken) for w in words):
            return nutrient
    return None


def link(question: str, aliases: pd.DataFrame, fuzzy_threshold: int = 90) -> dict:
    """{"dish": node_id | None, "condition": node_id | None, "allergen": node_id | None,
    "nutrient": str | None, "matches": [(alias, node_id, score), ...]}

    ``aliases`` is the ``aliases`` table (columns node_id, alias, lang). ``matches`` lists
    the chosen match of each node type (exact matches score 100).

    Words of the matched dish name are not matched again as a condition, allergen or
    nutrient ("Potato egg salad", "رز بحليب", "Sugar cookies"), and words of the matched
    condition are not a nutrient ("blood sugar").
    """
    toks = normalize(question).split()
    result: dict = {"dish": None, "condition": None, "allergen": None, "nutrient": None}
    matches: list[tuple[str, str, float]] = []
    index = _cached_index(aliases)

    def exact(kind: str, taken: set[int]) -> set[int]:
        for a in index:  # longest first, so the first hit is the longest match
            if a.kind == kind:
                span = _find(toks, a.toks, taken)
                if span:
                    result[_KINDS[kind]] = a.node_id
                    matches.append((a.alias, a.node_id, 100.0))
                    return span
        return set()

    dish_tokens = exact("dish", set())
    cond_tokens = exact("cond", dish_tokens)
    exact("allergen", dish_tokens)

    if result["dish"] is None and toks:
        q = " ".join(toks)
        best: tuple[float, int, _Alias] | None = None
        for a in index:
            if a.kind != "dish":
                continue
            score = fuzz.partial_ratio(a.norm, q)
            if score >= fuzzy_threshold and (
                best is None or (score, len(a.norm)) > (best[0], best[1])
            ):
                best = (score, len(a.norm), a)
        if best is not None:
            result["dish"] = best[2].node_id
            matches.append((best[2].alias, best[2].node_id, float(best[0])))

    result["nutrient"] = _nutrient(toks, dish_tokens | cond_tokens)
    result["matches"] = matches
    return result
