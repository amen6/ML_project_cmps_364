"""The 5 folds of M1 (DECISIONS R8, D15; LEAKAGE rules 6, 7, 11). Owner: Member 2.

Run ``06_train_m1.py --mode cv --fold k`` for k = 0..4. Each run hides two things:
- **triple fold k**: every LLM-extracted Arab ``contains`` edge (all 101 dishes, ``source=llm``)
  has a fold 0-4 assigned *within its dish* (round robin after a seeded shuffle), so a dish
  keeps ~80% of its ingredients in every run; fold k's edges are hidden with their reverses
  and then scored by the link head: out-of-fold scores (rule 7);
- **level fold k**: the 71 training dishes have a fold 0-4; fold k's labels are hidden and
  predicted (CV levels). Test dishes are never in a level fold: their labels are always hidden.
**Corruptions** (the "wrong" examples for the AUC and the repair threshold, rule 11): in fold
k's triples, ``corruption_fraction`` of the triples get their ingredient replaced, half by a
random ingredient and half by the most similar one by name embedding (never one the dish
already contains). Corruptions are scored, never added to the graph.

Per run, files in ``m1_cv_dir/<model>_seed<seed>/``: ``levels.csv`` (m1_level_predictions rows
with model ``cv_fold<k>`` for the fold's hidden training dishes), ``majority.json`` (the fold's
most-frequent classes), and for the R-GCN ``triple_scores.csv`` (edge_id, fold, score) and
``corruptions.csv`` (dish, original_edge_id, tail, kind, fold, score). ``collect`` joins the
five runs once all exist. Scores are sigmoid(DistMult) in [0, 1]: low = likely wrong.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from foodkg import schema

RUN_FILES = ("levels.csv", "majority.json")
RGCN_FILES = ("triple_scores.csv", "corruptions.csv")


def extracted_triples(edges: pd.DataFrame) -> pd.DataFrame:
    """The LLM-extracted Arab ``contains`` edges (status not removed): the triples M1 checks."""
    e = edges
    mask = ((e["relation"] == "contains") & (e["source"] == "llm")
            & e["head"].str.startswith("dish:arab:") & (e["status"] != "removed"))
    return e[mask]


def triple_folds(edges: pd.DataFrame, k: int, seed: int) -> dict[str, int]:
    """edge_id -> fold, assigned within each dish: shuffle the dish's sorted edge ids, then
    round robin from a random start, so every fold takes ~1/k of each dish."""
    rng = random.Random(seed)
    out = {}
    triples = extracted_triples(edges)
    for dish in sorted(set(triples["head"])):
        ids = sorted(triples.loc[triples["head"] == dish, "edge_id"])
        rng.shuffle(ids)
        start = rng.randrange(k)
        for i, edge in enumerate(ids):
            out[edge] = (start + i) % k
    return out


def level_folds(train_slugs: list[str], k: int, seed: int) -> dict[str, int]:
    """dish node id -> fold for the training dishes only (sorted, shuffled with ``seed``)."""
    slugs = sorted(train_slugs)
    random.Random(seed).shuffle(slugs)
    return {schema.dish_id(s): i % k for i, s in enumerate(slugs)}


def corruptions(
    fold_triples: pd.DataFrame,
    dish_ingredients: dict[str, set[str]],
    ingredients: list[str],
    name_emb: np.ndarray,
    fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Corrupted (dish, ingredient) pairs for one fold: dish, original_edge_id, tail, kind.

    ingredients: every ingredient node id; name_emb: their (normalized) name embeddings, same
    order. round(fraction x n) triples are picked; the first half (rounded down) get the most
    similar ingredient by name, the rest a random one; never an ingredient the dish contains.
    """
    rng = random.Random(seed)
    rows = fold_triples.sort_values("edge_id")[["edge_id", "head", "tail"]].values.tolist()
    n = round(fraction * len(rows))
    picked = rng.sample(rows, n) if n else []
    n_similar = n // 2
    pos = {ing: i for i, ing in enumerate(ingredients)}
    out = []
    for j, (edge, dish, tail) in enumerate(picked):
        banned = dish_ingredients.get(dish, set()) | {tail}
        allowed = [i for i in ingredients if i not in banned]
        if not allowed:
            continue
        if j < n_similar and tail in pos:
            sims = name_emb[[pos[i] for i in allowed]] @ name_emb[pos[tail]]
            new, kind = allowed[int(np.argmax(sims))], "similar"
        else:
            new, kind = rng.choice(allowed), "random"
        out.append({"dish": dish, "original_edge_id": edge, "tail": new, "kind": kind})
    return pd.DataFrame(out, columns=["dish", "original_edge_id", "tail", "kind"])


def link_scores(net, data, index: dict[str, int], heads: list[str], tails: list[str]):
    """sigmoid(DistMult) for (head, tail) node-id pairs with a trained M1 (eval mode)."""
    import torch

    net.eval()
    with torch.no_grad():
        h = net(data.to(next(net.parameters()).device))
        d = torch.tensor([index[x] for x in heads], dtype=torch.long, device=h.device)
        i = torch.tensor([index[x] for x in tails], dtype=torch.long, device=h.device)
        return torch.sigmoid(net.link(h[d], h[i])).cpu().numpy()


def run_dir(cv_dir: Callable[[int], Path], fold: int, model: str, seed: int) -> Path:
    """m1_cv_dir/fold<k>/<model>_seed<seed>/ (cv_dir(k) = path("m1_cv_dir", fold=k))."""
    return Path(cv_dir(fold)) / f"{model}_seed{seed}"


def collect(cv_dir: Callable[[int], Path], model: str, seed: int, k: int) -> dict | None:
    """The k runs of one model and seed joined, or None while a fold is missing.

    Returns {"levels": DataFrame, "majority": {fold: [4 classes]}, and for rgcn
    "triple_scores", "corruptions"}.
    """
    dirs = [run_dir(cv_dir, f, model, seed) for f in range(k)]
    need = RUN_FILES + (RGCN_FILES if model == "rgcn" else ())
    if not all((d / name).exists() for d in dirs for name in need):
        return None
    out = {
        "levels": pd.concat([pd.read_csv(d / "levels.csv") for d in dirs], ignore_index=True),
        "majority": {f: json.loads((d / "majority.json").read_text(encoding="utf-8"))
                     for f, d in enumerate(dirs)},
    }
    if model == "rgcn":
        out["triple_scores"] = pd.concat([pd.read_csv(d / "triple_scores.csv") for d in dirs],
                                         ignore_index=True)
        out["corruptions"] = pd.concat([pd.read_csv(d / "corruptions.csv") for d in dirs],
                                       ignore_index=True)
    return out


def cv_level_arrays(collected: dict, labels: dict[str, list[int]]):
    """(y_true, y_pred, y_most_frequent) [n, 4] over the training dishes the CV runs predicted;
    each dish's most-frequent prediction uses the majority of the fold that hid it."""
    from foodkg.levels import LEVELS, NUTRIENTS

    lv = collected["levels"]
    dishes = sorted(set(lv["dish"]) & set(labels))
    pred = {(d, n): LEVELS.index(p) for d, n, p in zip(
        lv["dish"], lv["nutrient"], lv["predicted_level"], strict=True)}
    fold_of = {d: int(str(m).removeprefix("cv_fold")) for d, m in zip(
        lv["dish"], lv["model"], strict=True)}
    y_true = np.array([labels[d] for d in dishes], dtype=int).reshape(-1, len(NUTRIENTS))
    y_pred = np.array([[pred[(d, n)] for n in NUTRIENTS] for d in dishes],
                      dtype=int).reshape(-1, len(NUTRIENTS))
    y_mf = np.array([collected["majority"][fold_of[d]] for d in dishes],
                    dtype=int).reshape(-1, len(NUTRIENTS))
    return y_true, y_pred, y_mf


def error_entries(collected: dict, seed: int, triples_labeled: pd.DataFrame | None) -> list[dict]:
    """m1_errors.json objects: AUC of finding the corruptions among the out-of-fold scored
    triples, and (when Member 1's labels exist) AUC on triples_labeled. "wrong" = positive;
    a lower score means more likely wrong, so the AUC uses -score."""
    from foodkg.m1.metrics import auc

    ts, cor = collected["triple_scores"], collected["corruptions"]
    scores = np.concatenate([ts["score"].to_numpy(), cor["score"].to_numpy()])
    wrong = np.concatenate([np.zeros(len(ts)), np.ones(len(cor))])
    out = [{"model": "rgcn", "seed": seed, "eval": "corruptions", "auc": auc(-scores, wrong),
            "n_wrong": int(len(cor)), "n_correct": int(len(ts)),
            "by_kind": {kind: auc(-np.concatenate([ts["score"], g["score"]]),
                                  np.concatenate([np.zeros(len(ts)), np.ones(len(g))]))
                        for kind, g in cor.groupby("kind")}}]
    if triples_labeled is not None:
        lab = triples_labeled.merge(ts[["edge_id", "score"]], on="edge_id", how="inner")
        y = (lab["label"] == "wrong").astype(int).to_numpy()
        out.append({"model": "rgcn", "seed": seed, "eval": "triples_labeled",
                    "auc": auc(-lab["score"].to_numpy(), y), "n_wrong": int(y.sum()),
                    "n_correct": int(len(y) - y.sum()),
                    "n_unscored": int(len(triples_labeled) - len(lab))})
    return out


def link_holdout(edges: pd.DataFrame, fraction: float, seed: int) -> set[str]:
    """Edge ids of ``fraction`` of the Arab ``contains`` edges (sorted, drawn with ``seed``):
    hidden with their reverses for link prediction (G10)."""
    e = edges[(edges["relation"] == "contains") & edges["head"].str.startswith("dish:arab:")
              & (edges["status"] != "removed")]
    ids = sorted(e["edge_id"])
    return set(random.Random(seed).sample(ids, round(fraction * len(ids))))


def held_out_ranks(net, m1, edges: pd.DataFrame, held: set[str]) -> dict[str, float]:
    """Filtered MRR and Hits@10 of the held-out (dish, ingredient) pairs: each true ingredient
    is ranked among all ingredient nodes, with the dish's other true ingredients removed."""
    import torch

    from foodkg.m1.metrics import filtered_ranks

    ings = [i for i, n in enumerate(m1.node_ids) if n.startswith("ing:")]
    contains = edges[(edges["relation"] == "contains") & (edges["status"] != "removed")
                     & edges["head"].isin(m1.index) & edges["tail"].isin(m1.index)]
    known: dict[int, set[int]] = {}
    for h, t in zip(contains["head"], contains["tail"], strict=True):
        known.setdefault(m1.index[h], set()).add(m1.index[t])
    pairs = [(m1.index[h], m1.index[t]) for e, h, t in zip(
        contains["edge_id"], contains["head"], contains["tail"], strict=True) if e in held]
    net.eval()
    with torch.no_grad():
        h = net(m1.data.to(next(net.parameters()).device))
        cand = h[torch.tensor(ings, dtype=torch.long, device=h.device)]

        def scores(dish: int):
            return net.link(h[dish].expand_as(cand), cand).cpu().numpy()

        return filtered_ranks(scores, pairs, known, ings)
