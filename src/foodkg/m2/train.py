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


# ======================================================================= stage 2 (S13)
#
# The stage-1 encoder is frozen. For each candidate path:
#     score = cos_scale * cosine(q, p) + MLP([q ; mean of M1's embeddings of the path's nodes])
# MLP = Linear -> ReLU -> ... -> Linear(1), stage2.mlp_layers layers, stage2.hidden units.
# cos_scale (20) is the scale stage 1 was trained with (MNRL); the last layer starts at zero,
# so training starts from stage 1's ranking and the MLP learns only what M1 adds.
# (First run, Dec 11, with cos_scale 1 and a random last layer: the MLP drowned the cosine
# gaps and Recall@5 on m2_val fell from 0.998 to 0.913-0.926.)
# Loss: softmax cross-entropy over each question's candidates, the gold paths as targets
# (-log of the softmax mass on the gold paths). Question and path vectors are computed once
# (the encoder does not change). M1 embeddings: path("m1_node_embeddings", seed=0) only.


class M1Embeddings:
    """M1's node embeddings as numpy: ``mean(nodes)`` is the mean vector of the nodes it
    has (zeros if none)."""

    def __init__(self, node_ids: Sequence[str], emb) -> None:
        import numpy as np

        self.emb = np.asarray(emb, dtype=np.float32)
        self.index = {n: i for i, n in enumerate(node_ids)}
        self.dim = self.emb.shape[1]

    @classmethod
    def load(cls, seed: int) -> M1Embeddings:
        import torch

        from foodkg.config import path

        d = torch.load(path("m1_node_embeddings", seed=seed), map_location="cpu")
        return cls(list(d["node_ids"]), d["emb"].detach().float().numpy())

    def mean(self, nodes: Sequence[str]):
        import numpy as np

        rows = [self.index[n] for n in nodes if n in self.index]
        if not rows:
            return np.zeros(self.dim, dtype=np.float32)
        return self.emb[rows].mean(axis=0)


def edge_ends(*graphs) -> dict[str, tuple[str, str]]:
    """edge_id -> (head, tail) over every edge of the graphs (removed ones included)."""
    ends: dict[str, tuple[str, str]] = {}
    for g in graphs:
        for eid, h, t in g.edges[["edge_id", "head", "tail"]].itertuples(index=False):
            ends[eid] = (h, t)
    return ends


def path_nodes(edge_ids: Sequence[str], ends: dict[str, tuple[str, str]]) -> list[str]:
    """The nodes a path passes through, in order, each once (unknown edges skipped)."""
    nodes: list[str] = []
    for eid in edge_ids:
        for n in ends.get(eid, ()):
            if n not in nodes:
                nodes.append(n)
    return nodes


def mlp_forward(layers: Sequence[tuple], x):
    """Numpy forward pass: ``layers`` = [(W, b), ...] as in torch.nn.Linear (W: out x in);
    ReLU between layers, none after the last. ``x``: (n, in) -> (n,)."""
    import numpy as np

    h = np.asarray(x, dtype=np.float32)
    for i, (w, b) in enumerate(layers):
        h = h @ np.asarray(w).T + np.asarray(b)
        if i < len(layers) - 1:
            h = np.maximum(h, 0.0)
    return h[:, 0]


def fusion_layers(state_dict) -> list[tuple]:
    """[(W, b), ...] as numpy from a torch.nn.Sequential state dict ("0.weight", "2.bias"...)."""
    idx = sorted({int(k.split(".")[0]) for k in state_dict if k.endswith(".weight")})
    return [(state_dict[f"{i}.weight"].detach().cpu().numpy(),
             state_dict[f"{i}.bias"].detach().cpu().numpy()) for i in idx]


def stage2_data(questions: Sequence[dict], graph, encode, m1: M1Embeddings, ends) -> dict:
    """Vectors for stage-2 training, each path stored once.

    ``encode(texts) -> unit vectors`` (the frozen stage-1 encoder, with the prefixes added
    here). Returns {"q": (nq, d), "p": (np, d), "m": (np, d_m1), "items": [(path rows, gold
    mask), ...], "counts"}. Questions with no gold path, or whose gold paths are not among
    their candidates, are skipped and counted.
    """
    import numpy as np

    cfg = load_config("m2")
    texts: dict[str, int] = {}
    m_rows: list = []
    items, q_texts = [], []
    counts = {"questions": len(questions), "no_gold": 0, "gold_not_candidate": 0, "used": 0}
    for q in questions:
        if not q["gold_paths"]:
            counts["no_gold"] += 1
            continue
        cands = candidate_paths(graph, {key: q.get(key) for key in ENTITY_KEYS},
                                max_hops=cfg["max_hops"], cap=cfg["max_paths_per_question"])
        gold = {tuple(g) for g in q["gold_paths"]}
        mask = [tuple(c["edge_ids"]) in gold for c in cands]
        if sum(mask) != len(gold):
            counts["gold_not_candidate"] += 1
            continue
        rows = []
        for c in cands:
            if c["text"] not in texts:
                texts[c["text"]] = len(texts)
                m_rows.append(m1.mean(path_nodes(c["edge_ids"], ends)))
            rows.append(texts[c["text"]])
        items.append((np.array(rows), np.array(mask)))
        q_texts.append(q["question"])
    counts["used"] = len(items)
    p_texts = sorted(texts, key=texts.get)
    return {
        "q": encode([cfg["query_prefix"] + t for t in q_texts]),
        "p": encode([cfg["passage_prefix"] + t for t in p_texts]),
        "m": np.stack(m_rows) if m_rows else np.zeros((0, m1.dim), dtype=np.float32),
        "items": items,
        "counts": counts,
    }


def train_stage2(data: dict, seed: int, out_file: Path | None = None,
                 epochs: int | None = None) -> list[tuple]:
    """Train the fusion MLP on ``stage2_data`` (settings: m2.yaml ``stage2``); save
    ``{"state_dict", "config"}`` to ``out_file``; return the layers as numpy. ``epochs``
    overrides ``stage2.epochs`` (tests only: a 2-question test needs more steps)."""
    import numpy as np
    import torch

    cfg = load_config("m2")["stage2"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    q_dim, m_dim = data["q"].shape[1], data["m"].shape[1]
    mods: list = []
    width = q_dim + m_dim
    for _ in range(cfg["mlp_layers"] - 1):
        mods += [torch.nn.Linear(width, cfg["hidden"]), torch.nn.ReLU()]
        width = cfg["hidden"]
    mods.append(torch.nn.Linear(width, 1))
    torch.nn.init.zeros_(mods[-1].weight)  # start from stage 1's ranking
    torch.nn.init.zeros_(mods[-1].bias)
    mlp = torch.nn.Sequential(*mods)
    scale = float(cfg["cos_scale"])
    opt = torch.optim.Adam(mlp.parameters(), lr=float(cfg["lr"]))
    Q = torch.tensor(data["q"], dtype=torch.float32)
    P = torch.tensor(data["p"], dtype=torch.float32)
    M = torch.tensor(data["m"], dtype=torch.float32)
    items = [(torch.tensor(r, dtype=torch.long), torch.tensor(g, dtype=torch.bool))
             for r, g in data["items"]]
    batch = 32
    n_epochs = cfg["epochs"] if epochs is None else epochs
    for epoch in range(n_epochs):
        order = rng.permutation(len(items))
        total = 0.0
        for start in range(0, len(order), batch):
            losses = []
            for i in order[start:start + batch]:
                rows, gold = items[i]
                q = Q[i]
                x = torch.cat([q.expand(len(rows), -1), M[rows]], 1)
                s = scale * (P[rows] @ q) + mlp(x)[:, 0]
                losses.append(torch.logsumexp(s, 0) - torch.logsumexp(s[gold], 0))
            loss = torch.stack(losses).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(losses)
        if epochs is None:
            print(f"stage 2 epoch {epoch + 1}: loss {total / max(len(items), 1):.4f}")
    config = {"q_dim": q_dim, "m_dim": m_dim, "hidden": cfg["hidden"],
              "mlp_layers": cfg["mlp_layers"], "cos_scale": scale,
              "m1_embeddings_seed": cfg["m1_embeddings_seed"],
              "encoder_seed": seed}
    if out_file is not None:
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": mlp.state_dict(), "config": config}, out_file)
    return fusion_layers(mlp.state_dict())


def run_stage2(graph_version: str, seed: int) -> dict:
    """Script 09 --stage 2: freeze the stage-1 encoder of ``seed``, train the fusion MLP on
    ``m2_train`` with M1's seed-0 embeddings, save ``m2_fusion``, then Recall@5 on ``m2_val``
    for BM25, untrained, stage 1 and stage 2 (by question type)."""
    from foodkg.config import path
    from foodkg.graph.io import load_graph
    from foodkg.m2.metrics import evaluate
    from foodkg.m2.rankers import BM25Ranker, EncoderRanker, M2Stage1Ranker, M2Stage2Ranker

    cfg = load_config("m2")
    m1_seed = cfg["stage2"]["m1_embeddings_seed"]
    if m1_seed != 0:
        raise ValueError("LEAKAGE rule 9: M2 uses the main M1 run, seed 0, only")
    graph = load_graph(graph_version)
    train_q, val_q = read_jsonl(path("m2_train")), read_jsonl(path("m2_val"))
    m1 = M1Embeddings.load(m1_seed)
    ends = edge_ends(load_graph("v0", drop_removed=False),
                     load_graph("repaired", drop_removed=False))
    stage1 = M2Stage1Ranker(seed)
    data = stage2_data(train_q, graph, stage1._encode, m1, ends)
    out = path("m2_fusion", seed=seed)
    layers = train_stage2(data, seed, out)
    stage2 = M2Stage2Ranker(seed, encoder=stage1.encoder, fusion=layers, m1=m1, ends=ends)
    covered = sum(n in m1.index for n in graph.nodes.index)
    recall = {name: evaluate(val_q, graph, ranker) for name, ranker in (
        ("bm25", BM25Ranker()), ("untrained", EncoderRanker()), ("stage1", stage1),
        ("stage2", stage2))}
    return {"counts": data["counts"], "fusion": out, "val_questions": len(val_q),
            "m1_nodes": f"{covered} of {len(graph.nodes)} graph nodes have an M1 embedding",
            "recall": recall}
