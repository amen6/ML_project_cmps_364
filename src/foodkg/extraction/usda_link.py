"""USDA linking (playbook J14): every extracted ingredient mention -> one USDA food (NDB number).

    linker = Linker(usda_foods)              # embeds every USDA description once
    links = run(records, linker)             # usda_links rows (docs/DATA_CONTRACTS.md §4)

Candidate search (v2, after the first run showed the right food was often not among the five the
LLM saw: tahini -> "Taro, tahitian", rice -> "Cereals, CREAM OF RICE", burghol -> fast food):

- the search runs over the USDA foods that can be a recipe ingredient: the food groups in
  EXCLUDED_CATEGORIES (baby foods, fast foods, restaurant foods, ready meals, snacks, breakfast
  cereals, processed meats, American Indian foods) are left out;
- a mention written with an Arabic name is searched under its English name too (SYNONYMS:
  burghol -> bulgur, tehineh -> tahini, laban -> yogurt, ...);
- lexical score = mean of rapidfuzz token_set_ratio (whole words of the mention found in the
  description) and the ratio with the description's main name (the text before its first
  comma: USDA writes "Rice, white, long-grain, raw"), on lowercase singular words; ties go to
  the shorter (plainer) description;
- the top 20 by lexical score, the top 10 by embedding cosine (multilingual-e5-small, "query: "
  mention vs "passage: " description) and, for a spice, the top 3 of "Spices and Herbs" are
  pooled; combined score = mean of lexical / 100 and the cosine (clipped at 0);
- the best 10 are shown to the LLM, which picks one or 0 for none. An exact (case-insensitive)
  description match skips the LLM (method "exact", link_score 1.0).

Sub-recipe lines are not linked (the calculator and the graph expand them). Links are left as
the LLM chose them: wrong links are what M1 must find (LEAKAGE rules 13 and 18); calculator-only
fixes go to data/manual/calc_link_overrides.csv. Owner: Member 1.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process, utils

from foodkg import llm
from foodkg.extraction import prompt

LINK_COLUMNS = ("recipe_id", "recipe_source", "dish_slug", "line_no", "mention", "candidates",
                "ndb", "usda_description", "link_score", "method")
TOP_LEXICAL = 20
TOP_EMBEDDING = 10
TOP_SPICES = 3
SHOWN = 10            # candidates the LLM sees [ours]
SYSTEM = "You match recipe ingredients to USDA foods. Answer with one JSON object."

# USDA food groups whose foods are never an ingredient of these recipes (composite or branded).
EXCLUDED_CATEGORIES = frozenset({
    "Baby Foods", "Fast Foods", "Restaurant Foods", "Meals, Entrees, and Side Dishes", "Snacks",
    "Breakfast Cereals", "Sausages and Luncheon Meats", "American Indian/Alaska Native Foods",
})
# Arabic (transliterated) ingredient names -> the English words USDA uses; searched as well.
SYNONYMS = {
    "burghol": "bulgur", "burghul": "bulgur", "tehineh": "tahini", "tahina": "tahini",
    "laban": "yogurt", "aubergine": "eggplant", "smeed": "semolina", "samneh": "ghee",
    "jew's mallow": "jute potherb", "mloukhieh": "jute potherb", "kishk": "kishk",
}
# A bare generic word is searched under its common form too (USDA lists dozens of flours and
# oils; the plain one ranks below rye flour or palm oil on words alone). Search terms only:
# the LLM still chooses among the candidates.
COMMON_FORMS = {
    "flour": "wheat flour, white, all-purpose", "oil": "oil, vegetable",
    "vegetable oil": "oil, vegetable", "chicken": "chicken, broilers or fryers, meat only, raw",
}


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("oes"):
        return word[:-2]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def norm(text: str) -> str:
    """lowercase, punctuation out, every word singular ("Potatoes, raw" -> "potato raw")."""
    return " ".join(_singular(w) for w in utils.default_process(str(text)).split())


def search_terms(mention: str) -> list[str]:
    """The mention and, if it has an Arabic name in SYNONYMS, its English name too."""
    m = mention.strip().casefold()
    terms = [m]
    for arabic, english in SYNONYMS.items():
        if arabic in m and english not in terms:
            terms.append(m.replace(arabic, english))
    if m in COMMON_FORMS:
        terms.append(COMMON_FORMS[m])
    return terms

Embed = Callable[[list[str]], np.ndarray]   # texts -> L2-normalised rows


def e5_embedder(encoder: str = "intfloat/multilingual-e5-small") -> Embed:
    """sentence-transformers embedder (imported here: CI has no torch)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(encoder)

    def embed(texts: list[str]) -> np.ndarray:
        return np.asarray(model.encode(texts, batch_size=256, normalize_embeddings=True,
                                       show_progress_bar=False))
    return embed


class Linker:
    """Candidate search over usda_foods and the LLM choice."""

    def __init__(self, usda_foods: pd.DataFrame,
                 encoder: str = "intfloat/multilingual-e5-small", embed: Embed | None = None):
        foods = usda_foods.dropna(subset=["description"]).drop_duplicates("ndb")
        if "food_category" in foods:
            foods = foods[~foods["food_category"].isin(EXCLUDED_CATEGORIES)]
        self.ndbs = [int(n) for n in foods["ndb"]]
        self.descriptions = [str(d) for d in foods["description"]]
        cats = foods["food_category"] if "food_category" in foods else pd.Series([""] * len(foods))
        self.spices = np.array([str(c) == "Spices and Herbs" for c in cats])
        self._norm = [norm(d) for d in self.descriptions]
        self._head = [norm(d.split(",")[0]) for d in self.descriptions]
        self._length = np.array([len(d) for d in self.descriptions], dtype=float)
        self._exact = {}
        for n, d in zip(self.ndbs, self.descriptions, strict=True):
            self._exact.setdefault(d.strip().casefold(), n)
        self.embed = embed or e5_embedder(encoder)
        self.matrix = self.embed([f"passage: {d}" for d in self.descriptions])

    def lexical(self, mention: str) -> np.ndarray:
        """Lexical score (0-100) of every description; the best over the mention's terms."""
        best = np.zeros(len(self.descriptions))
        for term in search_terms(mention):
            q, q_head = norm(term), norm(term.split(",")[0])
            if not q:
                continue
            words = process.cdist([q], self._norm, scorer=fuzz.token_set_ratio)[0]
            heads = process.cdist([q_head], self._head, scorer=fuzz.ratio)[0]
            best = np.maximum(best, (words + heads) / 2.0)
        return best

    def candidates(self, mention: str, k: int = SHOWN, query: np.ndarray | None = None
                   ) -> list[tuple[int, str, float]]:
        """Best ``k`` of (ndb, description, combined score), highest first. ``query``: the
        mention's embedding if already computed (run() embeds all mentions in one batch)."""
        if not mention.strip():
            return []
        lex = self.lexical(mention)
        order = np.lexsort((self._length, -lex))      # best lexical first, shorter on ties
        pool = set(order[:TOP_LEXICAL].tolist())
        if query is None:
            query = self.embed([f"query: {search_terms(mention)[-1]}"])[0]
        cos = self.matrix @ query
        pool |= set(np.argsort(-cos)[:TOP_EMBEDDING].tolist())
        # a spice named alone ("pepper") must also show the spice, not only the vegetables
        spices = [i for i in order.tolist() if self.spices[i] and lex[i] >= 50][:TOP_SPICES]
        scored = []
        for i in pool | set(spices):
            score = (lex[i] / 100.0 + max(float(cos[i]), 0.0)) / 2.0
            scored.append((round(score, 4), self._length[i], self.ndbs[i], i))
        scored.sort(key=lambda c: (-c[0], c[1], c[2]))
        keep = [c for c in scored if c[3] not in spices][: k - len(spices)]
        keep += [c for c in scored if c[3] in spices]
        keep.sort(key=lambda c: (-c[0], c[1], c[2]))
        return [(n, self.descriptions[i], s) for s, _, n, i in keep[:k]]

    def exact(self, mention: str) -> int | None:
        return self._exact.get(mention.strip().casefold())

    def choose_many(self, items: list[tuple[str, str, list[tuple[int, str, float]]]]
                    ) -> list[tuple[int | None, float | None, str]]:
        """(mention, context, candidates) -> (ndb or None, score, method), one LLM batch."""
        out: list[tuple[int | None, float | None, str] | None] = [None] * len(items)
        ask, prompts = [], []
        for i, (mention, context, cands) in enumerate(items):
            ndb = self.exact(mention)
            if ndb is not None:
                out[i] = (ndb, 1.0, "exact")
            elif not cands:
                out[i] = (None, None, "fuzzy+embedding+llm")
            else:
                ask.append(i)
                prompts.append(prompt.link_prompt(mention, context, cands))
        for i, ans in zip(ask, llm.generate_json(prompts, system=SYSTEM,
                                                 required_keys=("choice",)), strict=True):
            cands = items[i][2]
            try:
                pick = int(ans["choice"]) if ans is not None else 0
            except (TypeError, ValueError):
                pick = 0
            if 1 <= pick <= len(cands):
                out[i] = (cands[pick - 1][0], cands[pick - 1][2], "fuzzy+embedding+llm")
            else:
                out[i] = (None, None, "fuzzy+embedding+llm")
        return out  # type: ignore[return-value]

    def choose(self, mention: str, context: str, cands: list[tuple[int, str, float]]
               ) -> tuple[int | None, float | None, str]:
        """Exact description match -> (ndb, 1.0, "exact"); else the LLM picks 1-5 or 0."""
        return self.choose_many([(mention, context, cands)])[0]


def run(records: list[dict], linker: Linker, names: dict[str, str] | None = None
        ) -> pd.DataFrame:
    """usda_links rows for every mention of every record, sub-recipe lines excepted."""
    names = names or {}
    mentions = sorted({str(i.get("mention", "")).strip() for rec in records
                       for i in rec["ingredients"] if i.get("sub_recipe_book_no") in (None, "")}
                      - {""})
    vectors = dict(zip(mentions, linker.embed([f"query: {m}" for m in mentions]), strict=True)) \
        if mentions else {}
    rows, items = [], []
    for rec in records:
        dish = names.get(rec["recipe_id"]) or rec["dish_slug"].replace("_", " ") \
            or rec["recipe_id"]
        for ing in rec["ingredients"]:
            if ing.get("sub_recipe_book_no") not in (None, ""):
                continue
            mention = str(ing.get("mention", "")).strip()
            cands = linker.candidates(mention, query=vectors.get(mention))
            context = f"{dish}: {ing.get('evidence') or mention}"
            rows.append({"recipe_id": rec["recipe_id"], "recipe_source": rec["recipe_source"],
                         "dish_slug": rec["dish_slug"], "line_no": ing["line_no"],
                         "mention": mention, "candidates": json.dumps([c[0] for c in cands])})
            items.append((mention, context, cands))
    desc = dict(zip(linker.ndbs, linker.descriptions, strict=True))
    for row, (ndb, score, method) in zip(rows, linker.choose_many(items), strict=True):
        row.update(ndb="" if ndb is None else ndb,
                   usda_description="" if ndb is None else desc[ndb],
                   link_score="" if score is None else score, method=method)
    return pd.DataFrame(rows, columns=list(LINK_COLUMNS))


def spot_check(links: pd.DataFrame, records: list[dict], n: int = 20, seed: int = 0
               ) -> pd.DataFrame:
    """``n`` random links (fixed seed) with the printed text, for the by-eye check of J14."""
    evidence = {}
    for rec in records:
        for ing in rec["ingredients"]:
            evidence[(rec["recipe_id"], str(ing["line_no"]), ing["mention"])] = ing["evidence"]
    df = links.fillna("").astype(str)
    picked = random.Random(seed).sample(range(len(df)), min(n, len(df)))
    out = df.iloc[sorted(picked)][["recipe_id", "line_no", "mention", "usda_description",
                                   "link_score"]].copy()
    out.insert(2, "printed", [evidence.get((r.recipe_id, str(int(float(r.line_no))), r.mention),
                                           "") for r in out.itertuples()])
    out["right_or_wrong"] = ""
    return out.reset_index(drop=True)


def linked_foods(links: pd.DataFrame) -> pd.DataFrame:
    """Every distinct linked NDB number with its description (the rows allergen_map needs)."""
    df = links.fillna("").astype(str)
    df = df[df["ndb"].str.strip() != ""]
    df = df.assign(ndb=df["ndb"].map(lambda v: int(float(v))))
    return (df.groupby(["ndb", "usda_description"]).size().reset_index(name="n_links")
            .sort_values("ndb").reset_index(drop=True))
