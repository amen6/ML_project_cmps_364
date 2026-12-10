"""Rankers: order a question's candidate paths, best first. One interface for every variant.

    ranker.rank(question, paths) -> [(path, score), ...]   # highest first, every path returned

Every ranker returns exactly the paths it was given, only reordered (ties keep the input
order), so the variants differ only in ranking quality (RQ2; every system then passes the
top k = 5, LEAKAGE rule 14).

    BM25Ranker      keyword rules (rank_bm25.BM25Okapi) over the normalised path sentences;
                    the query is the normalised question plus the names of its linked
                    entities (alias expansion), so an Arabic question meets English paths
    EncoderRanker   cosine of "query: " + question and "passage: " + path text with the
                    untrained intfloat/multilingual-e5-small

    M2Stage1Ranker  the same, with M2's stage-1 encoder (``path("m2_encoder", seed=s)``,
                    fine-tuned by train.train_stage1, script 09 --stage 1)

M2Stage2Ranker (+ M1 fusion) comes with stage 2 (train.py; task S13).

Owner: Member 3. See README.md.
"""

from __future__ import annotations

import pandas as pd

from foodkg.config import load_config, path
from foodkg.qa.link import link
from foodkg.qa.normalize import normalize


def _ordered(paths: list[dict], scores) -> list[tuple[dict, float]]:
    """Paths with their scores, highest first; ties keep the input order (deterministic)."""
    order = sorted(range(len(paths)), key=lambda i: (-float(scores[i]), i))
    return [(paths[i], float(scores[i])) for i in order]


class BM25Ranker:
    """BM25 over the normalised path sentences of one question's candidates.

    Query = the normalised question + every alias (en, ar, translit) of the dish, condition
    and allergen ``link`` finds in it + the linked nutrient's name as path sentences write it
    ("saturated fat"). ``aliases`` defaults to ``path("aliases")``.
    """

    name = "bm25"

    def __init__(self, aliases: pd.DataFrame | None = None) -> None:
        from rank_bm25 import BM25Okapi  # imported here: optional dependency ([llm] extra)

        self._bm25 = BM25Okapi
        self.aliases = aliases if aliases is not None else pd.read_csv(path("aliases"))
        self._names = self.aliases.groupby("node_id")["alias"].apply(list).to_dict()

    def query_tokens(self, question: str) -> list[str]:
        ent = link(question, self.aliases)
        words = [question]
        for key in ("dish", "condition", "allergen"):
            if ent[key]:
                words += self._names.get(ent[key], [])
        if ent["nutrient"]:
            words.append(ent["nutrient"].replace("_", " "))
        return normalize(" ".join(words)).split()

    def rank(self, question: str, paths: list[dict]) -> list[tuple[dict, float]]:
        if not paths:
            return []
        corpus = [normalize(p["text"]).split() for p in paths]
        if not any(corpus):
            return _ordered(paths, [0.0] * len(paths))
        scores = self._bm25(corpus).get_scores(self.query_tokens(question))
        return _ordered(paths, scores)


class EncoderRanker:
    """Cosine similarity of "query: " + question and "passage: " + path text.

    ``model`` is a sentence-transformers name or folder (default: the untrained
    ``encoder`` of configs/m2.yaml, intfloat/multilingual-e5-small). Tests pass ``encoder``,
    any object with ``encode(texts, ...) -> array`` of unit vectors, so no model is loaded.
    Passage vectors are cached by text: the same path sentence recurs across questions.
    """

    name = "untrained"

    def __init__(self, model: str | None = None, encoder=None, batch_size: int = 64) -> None:
        cfg = load_config("m2")
        self.model_name = model or cfg["encoder"]
        self.query_prefix = cfg["query_prefix"]
        self.passage_prefix = cfg["passage_prefix"]
        self.batch_size = batch_size
        self._encoder = encoder
        self._cache: dict[str, object] = {}

    @property
    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer  # [llm] extra, loaded once

            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def _encode(self, texts: list[str]):
        return self.encoder.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def rank(self, question: str, paths: list[dict]) -> list[tuple[dict, float]]:
        if not paths:
            return []
        new = sorted({p["text"] for p in paths} - self._cache.keys())
        if new:
            vectors = self._encode([self.passage_prefix + t for t in new])
            self._cache.update(zip(new, vectors, strict=True))
        q = self._encode([self.query_prefix + question])[0]
        scores = [float(q @ self._cache[p["text"]]) for p in paths]
        return _ordered(paths, scores)


class M2Stage1Ranker(EncoderRanker):
    """``EncoderRanker`` with the stage-1 encoder of one seed (scripts/09_train_m2.py
    --stage 1 --seed s writes it). Tests pass ``encoder`` and load nothing."""

    name = "stage1"

    def __init__(self, seed: int = 0, encoder=None, batch_size: int = 64) -> None:
        folder = path("m2_encoder", seed=seed)
        if encoder is None and not folder.exists():
            raise FileNotFoundError(
                f"no stage-1 encoder for seed {seed} at {folder}: "
                f"run python scripts/09_train_m2.py --stage 1 --seed {seed}"
            )
        super().__init__(model=str(folder), encoder=encoder, batch_size=batch_size)
        self.seed = seed
