"""Passage index of the text RAG system: the 5 passages most similar to a question.

    python -m foodkg.text_rag.index          # embed ``passages``, save ``text_rag_index``
    index = load()
    index.search("Is falafel high in salt?", k=5)    # passage dicts, each + "score"

The encoder is the untrained multilingual-e5-small with the prefixes of configs/m2.yaml, the
same one graph RAG uses (``foodkg.m2.rankers.EncoderRanker``), so text RAG and graph RAG differ
in what is retrieved, not in how it is embedded. Similarity = cosine (unit vectors).

``text_rag_index`` = ``torch.save({"passage_ids": [...], "emb": FloatTensor[N, 384]})``.

Owner: Member 4. Passages: Member 1 (DATA_CONTRACTS §4). See README.md.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from foodkg.config import path
from foodkg.m2.rankers import EncoderRanker
from foodkg.systems.runs import read_jsonl


def _encode(ranker: EncoderRanker, prefix: str, texts: list[str]) -> np.ndarray:
    return np.asarray(ranker.encoder.encode(
        [prefix + t for t in texts], batch_size=ranker.batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False))


@dataclass
class Index:
    passages: list[dict]       # in the order of the rows of ``emb``
    emb: np.ndarray            # [N, d], unit vectors
    ranker: EncoderRanker

    def search(self, question: str, k: int = 5) -> list[dict]:
        """The ``k`` most similar passages, best first (ties keep the file order)."""
        q = _encode(self.ranker, self.ranker.query_prefix, [question])[0]
        scores = self.emb @ q
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:k]
        return [{**self.passages[i], "score": float(scores[i])} for i in order]


def build(passages: list[dict], encoder=None) -> Index:
    """Embed every passage. ``encoder``: any object with ``encode`` (tests); None = e5-small."""
    ids = [p["passage_id"] for p in passages]
    if len(set(ids)) != len(ids):
        raise ValueError("two passages have the same passage_id")
    if not passages:
        raise ValueError("no passages to index")
    ranker = EncoderRanker(encoder=encoder)
    emb = _encode(ranker, ranker.passage_prefix, [p["text"] for p in passages])
    return Index(passages, emb, ranker)


def save(index: Index) -> None:
    import torch

    torch.save({"passage_ids": [p["passage_id"] for p in index.passages],
                "emb": torch.from_numpy(index.emb)}, path("text_rag_index", mkdir=True))


def load(encoder=None) -> Index:
    """The saved index with the texts of ``passages``; an old index of other passages fails."""
    for name, fix in (("passages", "Member 1 writes it (J22)"),
                      ("text_rag_index", "run `python -m foodkg.text_rag.index`")):
        if not path(name).exists():
            raise FileNotFoundError(f"{path(name)} is not there yet: {fix}")
    import torch

    saved = torch.load(path("text_rag_index"), map_location="cpu")
    passages = read_jsonl(path("passages"))
    if saved["passage_ids"] != [p["passage_id"] for p in passages]:
        raise ValueError("text_rag_index was made from other passages: run "
                         "`python -m foodkg.text_rag.index` again")
    return Index(passages, saved["emb"].numpy(), EncoderRanker(encoder=encoder))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="unused: nothing here is random")
    parser.parse_args()
    if not path("passages").exists():
        raise SystemExit(f"{path('passages')} is not there yet (Member 1, passages.jsonl)")
    index = build(read_jsonl(path("passages")))
    save(index)
    print(f"wrote {path('text_rag_index')}: {len(index.passages)} passages, "
          f"dim {index.emb.shape[1]}")


if __name__ == "__main__":
    main()
