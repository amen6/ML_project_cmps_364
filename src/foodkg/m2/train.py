"""M2 training. Stage 1 (S12): contrastive fine-tuning of e5-small on the training questions.

    from foodkg.m2 import train
    examples, counts = train.stage1_examples(questions, graph, EncoderRanker(), n_neg=3)
    train.train_stage1(examples, seed=0, out_dir=path("m2_encoder", seed=0))

Stage 1, as in the playbook:
- one example per (question, gold path): ("query: " + question, "passage: " + gold path text,
  "passage: " + ``n_neg`` hard negatives). Hard negatives are the question's other candidate
  paths (not gold), the ones the untrained encoder ranks highest. Candidates come from
  ``graph.paths.candidate_paths`` with the question's own entities (``m2_train`` stores
  ``candidate_paths: null``). Questions with no gold path are skipped; a question with fewer
  than ``n_neg`` other candidates repeats its last one (same column count for every example);
  one with none is skipped;
- sentence-transformers ``MultipleNegativesRankingLoss``: the other examples in the batch are
  extra negatives. Batches never hold the same text twice (``BatchSamplers.NO_DUPLICATES``),
  because two paraphrases of one question share their gold path, and a copy of the right
  answer must not count as a wrong one;
- batch 32, lr 2e-5, 2 epochs, 10% warm-up (configs/m2.yaml); saved to ``path("m2_encoder",
  seed=s)`` and read back by ``rankers.M2Stage1Ranker(s)``.

Stage 2 (M1 fusion) comes with S13.
torch, sentence-transformers and datasets are imported only inside ``train_stage1``.
Owner: Member 3. See README.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from foodkg.config import load_config
from foodkg.graph.paths import candidate_paths, reference

ENTITY_KEYS = ("dish", "condition", "allergen", "nutrient")


def stage1_examples(
    questions: Sequence[dict], graph, ranker, n_neg: int
) -> tuple[list[tuple[str, ...]], dict[str, int]]:
    """Training examples ``(query, positive, negative_1, ..., negative_n)`` with the prefixes,
    and counts {"questions", "no_gold", "no_negative", "examples"}.

    ``ranker`` (the untrained ``EncoderRanker``) orders the non-gold candidates; the first
    ``n_neg`` are the hard negatives. Raises if a question's gold paths differ from what the
    graph gives now (``m2_train`` was made on another graph: run 08 again).
    """
    cfg = load_config("m2")
    qp, pp = cfg["query_prefix"], cfg["passage_prefix"]
    examples: list[tuple[str, ...]] = []
    counts = {"questions": len(questions), "no_gold": 0, "no_negative": 0, "examples": 0}
    for q in questions:
        if not q["gold_paths"]:
            counts["no_gold"] += 1
            continue
        _, gold = reference(graph, q)
        if [g["edge_ids"] for g in gold] != q["gold_paths"]:
            raise ValueError(f"{q['qid']}: gold paths differ from the graph's; was m2_train "
                             "made on another graph version? Run 08 again.")
        entities = {key: q.get(key) for key in ENTITY_KEYS}
        cands = candidate_paths(graph, entities, max_hops=cfg["max_hops"],
                                cap=cfg["max_paths_per_question"])
        gold_ids = {tuple(g["edge_ids"]) for g in gold}
        others = [c for c in cands if tuple(c["edge_ids"]) not in gold_ids]
        if not others:
            counts["no_negative"] += 1
            continue
        hard = [p["text"] for p, _ in ranker.rank(q["question"], others)[:n_neg]]
        hard += [hard[-1]] * (n_neg - len(hard))
        for g in gold:
            examples.append((qp + q["question"], pp + g["text"], *(pp + t for t in hard)))
    counts["examples"] = len(examples)
    return examples, counts


def train_stage1(examples: Sequence[tuple[str, ...]], seed: int, out_dir: Path,
                 base_model: str | None = None) -> Path:
    """Fine-tune the encoder on ``examples`` (MNRL, the m2.yaml settings) and save it to
    ``out_dir``. Needs torch, sentence-transformers and datasets (Colab)."""
    import torch
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        losses,
    )
    from sentence_transformers.training_args import BatchSamplers

    if not examples:
        raise ValueError("no training examples")
    cfg = load_config("m2")
    n_cols = len(examples[0])
    columns = {"anchor": [e[0] for e in examples], "positive": [e[1] for e in examples]}
    for j in range(2, n_cols):
        columns[f"negative_{j - 1}"] = [e[j] for e in examples]

    model = SentenceTransformer(base_model or cfg["encoder"])
    args = SentenceTransformerTrainingArguments(
        output_dir=str(Path(out_dir).parent / "stage1_trainer"),
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        learning_rate=float(cfg["lr"]),
        warmup_ratio=cfg["warmup_fraction"],
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        fp16=torch.cuda.is_available(),
        seed=seed,
        save_strategy="no",
        logging_steps=50,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict(columns),
        loss=losses.MultipleNegativesRankingLoss(model),
    )
    trainer.train()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir))
    return Path(out_dir)


def read_jsonl(file: Path) -> list[dict]:
    import json

    with open(file, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_stage1(graph_version: str, seed: int) -> dict:
    """Script 09 --stage 1: examples from ``m2_train``, fine-tune, save ``m2_encoder``, then
    Recall@5 on ``m2_val`` for BM25, the untrained encoder and stage 1 (by question type)."""
    from foodkg.config import path
    from foodkg.graph.io import load_graph
    from foodkg.m2.metrics import evaluate
    from foodkg.m2.rankers import BM25Ranker, EncoderRanker, M2Stage1Ranker

    cfg = load_config("m2")
    graph = load_graph(graph_version)
    train_q, val_q = read_jsonl(path("m2_train")), read_jsonl(path("m2_val"))
    untrained = EncoderRanker()
    examples, counts = stage1_examples(train_q, graph, untrained, cfg["hard_negatives"])
    out = train_stage1(examples, seed, path("m2_encoder", seed=seed))
    recall = {name: evaluate(val_q, graph, ranker) for name, ranker in (
        ("bm25", BM25Ranker()), ("untrained", untrained), ("stage1", M2Stage1Ranker(seed)))}
    return {"counts": counts, "encoder": out, "val_questions": len(val_q), "recall": recall}
