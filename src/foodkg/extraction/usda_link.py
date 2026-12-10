"""USDA linking (playbook J14): every extracted ingredient mention -> one USDA food (NDB number).

    linker = Linker(usda_foods)              # embeds every USDA description once
    links = run(records, linker)             # usda_links rows (docs/DATA_CONTRACTS.md §4)

For each mention: the top 10 USDA descriptions by rapidfuzz WRatio and the top 10 by embedding
cosine (multilingual-e5-small, "query: " mention vs "passage: " description) are pooled; each
candidate's combined score is the mean of WRatio / 100 and the cosine (clipped at 0); the best
5 are shown to the LLM, which picks one or 0 for none. An exact (case-insensitive) description
match skips the LLM (method "exact", link_score 1.0).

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
TOP_FUZZY = 10
TOP_EMBEDDING = 10
SYSTEM = "You match recipe ingredients to USDA foods. Answer with one JSON object."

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
        self.ndbs = [int(n) for n in foods["ndb"]]
        self.descriptions = [str(d) for d in foods["description"]]
        self._exact = {}
        for n, d in zip(self.ndbs, self.descriptions, strict=True):
            self._exact.setdefault(d.strip().casefold(), n)
        self.embed = embed or e5_embedder(encoder)
        self.matrix = self.embed([f"passage: {d}" for d in self.descriptions])

    def candidates(self, mention: str, k: int = 5, query: np.ndarray | None = None
                   ) -> list[tuple[int, str, float]]:
        """Best ``k`` of (ndb, description, combined score), highest first. ``query``: the
        mention's embedding if already computed (run() embeds all mentions in one batch)."""
        if not mention.strip():
            return []
        fuzzy = process.extract(mention, self.descriptions, scorer=fuzz.WRatio,
                                processor=utils.default_process, limit=TOP_FUZZY)
        if query is None:
            query = self.embed([f"query: {mention}"])[0]
        cos = self.matrix @ query
        pool = {i for _, _, i in fuzzy}
        pool |= set(np.argsort(-cos)[:TOP_EMBEDDING].tolist())
        scored = []
        for i in pool:
            wr = fuzz.WRatio(mention, self.descriptions[i], processor=utils.default_process)
            score = (wr / 100.0 + max(float(cos[i]), 0.0)) / 2.0
            scored.append((self.ndbs[i], self.descriptions[i], round(score, 4)))
        scored.sort(key=lambda c: (-c[2], c[0]))
        return scored[:k]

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
