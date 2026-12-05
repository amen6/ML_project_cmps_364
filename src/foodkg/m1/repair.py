"""Repair the graph with M1's out-of-fold scores (script 07, G12). Owner: Member 2.

1. **Threshold** tau = the score that maximises F1 for finding the injected corruptions among
   the out-of-fold scored triples ("wrong" = score < tau). Never tuned on triples_labeled
   (LEAKAGE rule 11). Written into configs/m1.yaml (repair_threshold).
2. Every LLM-extracted Arab triple with out-of-fold score < tau -> ``status = removed``. No row
   is ever deleted.
3. **Replacement**: for a removed triple, the mention's other USDA candidates
   (``usda_links.candidates`` of the same dish and ingredient; a training dish's ``book:`` links
   and a test dish's ``lu:`` links only, rule 17) are scored by the same fold model; the best
   one >= tau, not in any of the dish's contains rows (removed ones included), is added as
   ``contains``, ``source = m1``,
   ``status = predicted``, evidence = the original evidence.
4. **may_contain**: with the main seed-0 model, for each Arab dish, the allergen-bearing
   ingredients (those with an ``in_group`` edge) it does not list (removed rows included) are
   scored; the top
   ``may_contain_top_k`` with sigmoid(score) >= ``may_contain_min_prob`` become ``may_contain``,
   ``source = m1``, ``status = predicted``.
Scores are sigmoid(DistMult) in [0, 1]. The scoring functions are passed in, so this module
needs no torch.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from foodkg import schema

ScoreFn = Callable[[str, Sequence[str]], np.ndarray]  # (dish, ingredient ids) -> scores


def best_threshold(scores, wrong) -> tuple[float, float]:
    """(tau, F1): "wrong" is predicted when score < tau; tau is chosen among the midpoints of
    the sorted unique scores (and one above the largest) to maximise F1 on ``wrong`` = 1.
    Ties go to the lowest tau (fewest removals)."""
    s, w = np.asarray(scores, dtype=float), np.asarray(wrong, dtype=int)
    if w.sum() == 0:
        raise ValueError("no corruptions to choose a threshold on")
    u = np.unique(s)
    cands = np.concatenate([(u[:-1] + u[1:]) / 2, [u[-1] + 1e-9]]) if len(u) > 1 else u + 1e-9
    best = (float(cands[0]), -1.0)
    for tau in cands:
        pred = s < tau
        tp = int((pred & (w == 1)).sum())
        fp, fn = int((pred & (w == 0)).sum()), int((~pred & (w == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best[1]:
            best = (float(tau), f1)
    return best


def new_edge(head: str, relation: str, tail: str, confidence: float, evidence: str,
             split: str, source_ref: str) -> dict:
    """An edges.csv row added by M1 (source m1, status predicted)."""
    return {"edge_id": schema.edge_id(head, relation, tail, "m1"), "head": head,
            "relation": relation, "tail": tail, "source": "m1", "source_ref": source_ref,
            "confidence": float(confidence), "status": "predicted", "evidence": evidence,
            "split": split}


def dish_split(dish: str, split: Mapping[str, list[str]]) -> str:
    slug = dish.removeprefix("dish:arab:")
    return "test" if slug in split["test"] else "train" if slug in split["train"] else ""


def link_candidates(usda_links: pd.DataFrame, split: Mapping[str, list[str]]
                    ) -> dict[tuple[str, str], list[str]]:
    """(dish node, ingredient node) -> the other USDA candidates of that mention, as ingredient
    node ids, from the links the graph uses (training: ``book:``, test: ``lu:``; rule 17)."""
    out: dict[tuple[str, str], list[str]] = {}
    for rid, slug, ndb, cands in zip(usda_links["recipe_id"], usda_links["dish_slug"],
                                     usda_links["ndb"], usda_links["candidates"], strict=True):
        if not slug or str(ndb).strip() in ("", "nan"):
            continue
        want = "lu:" if slug in split["test"] else "book:"
        if not str(rid).startswith(want):
            continue
        key = (schema.dish_id(slug), schema.ing_id(ndb))
        listed = json.loads(cands) if isinstance(cands, str) else list(cands)
        bucket = out.setdefault(key, [])
        for c in listed:
            node = schema.ing_id(c)
            if node != key[1] and node not in bucket:
                bucket.append(node)
    return out


def repair(
    edges: pd.DataFrame,
    triple_scores: pd.DataFrame,
    tau: float,
    candidates: Mapping[tuple[str, str], list[str]],
    fold_score: Callable[[int, str, Sequence[str]], np.ndarray],
    known_nodes: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(edges with removed statuses, the removed rows, the replacement rows).

    fold_score(fold, dish, ingredients) scores with the model of that fold; candidates outside
    ``known_nodes`` (no node, so no embedding) are skipped.
    """
    out = edges.copy()
    scores = triple_scores.set_index("edge_id")
    low = scores[scores["score"] < tau]
    removed_mask = out["edge_id"].isin(low.index)
    out.loc[removed_mask, "status"] = "removed"
    removed = out[removed_mask]
    # every contains row, removed ones included: a replacement never re-adds a removed triple
    rows_c = out[out["relation"] == "contains"]
    has = rows_c.groupby("head")["tail"].agg(set).to_dict()
    new_rows = []
    for edge, dish, tail, evidence, split in zip(removed["edge_id"], removed["head"],
                                                 removed["tail"], removed["evidence"],
                                                 removed["split"], strict=True):
        options = [c for c in candidates.get((dish, tail), [])
                   if c in known_nodes and c not in has.get(dish, set())]
        if not options:
            continue
        fold = int(low.loc[edge, "fold"])
        s = np.asarray(fold_score(fold, dish, options), dtype=float)
        best = int(np.argmax(s))
        if s[best] >= tau:
            row = new_edge(dish, "contains", options[best], s[best], evidence, split,
                           f"m1 seed0 fold{fold} replaces {edge}")
            new_rows.append(row)
            has.setdefault(dish, set()).add(options[best])
    return out, removed, pd.DataFrame(new_rows, columns=list(schema.EDGE_COLUMNS))


def may_contain(
    edges: pd.DataFrame,
    dishes: Sequence[str],
    split: Mapping[str, list[str]],
    main_score: ScoreFn,
    top_k: int,
    min_prob: float,
) -> pd.DataFrame:
    """may_contain rows: per Arab dish, the top_k allergen-bearing ingredients it does not
    contain with score >= min_prob. An ingredient the dish lists in ANY contains row (removed
    ones too) is never proposed, so M1 does not remove a triple and re-add it as may_contain."""
    live = edges[edges["status"] != "removed"]
    allergen_ings = sorted(set(live.loc[live["relation"] == "in_group", "head"]))
    rows_c = edges[edges["relation"] == "contains"]
    contains = rows_c.groupby("head")["tail"].agg(set).to_dict()
    rows = []
    for dish in dishes:
        options = [i for i in allergen_ings if i not in contains.get(dish, set())]
        if not options or top_k <= 0:
            continue
        s = np.asarray(main_score(dish, options), dtype=float)
        for j in np.argsort(-s, kind="stable")[:top_k]:
            if s[j] >= min_prob:
                rows.append(new_edge(dish, "may_contain", options[j], s[j], "",
                                     dish_split(dish, split), "m1 seed0"))
    return pd.DataFrame(rows, columns=list(schema.EDGE_COLUMNS))


def set_yaml_value(file: Path, key: str, value) -> None:
    """Replace the value of a top-level ``key:`` line in a YAML file, keeping its comment."""
    file = Path(file)
    text = file.read_text(encoding="utf-8")
    pattern = re.compile(rf"^({re.escape(key)}:\s*)([^#\n]*?)(\s*#.*)?$", re.MULTILINE)
    if not pattern.search(text):
        raise KeyError(f"{key} not found in {file}")
    text = pattern.sub(lambda m: f"{m.group(1)}{value}{m.group(3) or ''}", text, count=1)
    file.write_text(text, encoding="utf-8")


def real_error_counts(triples_labeled: pd.DataFrame, removed: pd.DataFrame,
                      replaced: pd.DataFrame) -> dict:
    """G16 on Member 1's labeled triples: caught = ``wrong`` triples M1 removed; false alarms =
    ``correct`` triples it removed; ``removed_wrong`` lists the caught ones with M1's
    replacement (if any) for Member 1 to mark right or wrong (LEAKAGE rule 12). ``fixed`` stays
    None until those marks are in."""
    lab = triples_labeled.set_index("edge_id")["label"]
    gone = set(removed["edge_id"])
    repl = {}
    for ref, tail, conf in zip(replaced["source_ref"], replaced["tail"], replaced["confidence"],
                               strict=True):
        repl[str(ref).rsplit(" replaces ", 1)[-1]] = (tail, float(conf))
    rows = removed.set_index("edge_id")
    wrong = [e for e in lab.index if lab[e] == "wrong"]
    caught = [e for e in wrong if e in gone]
    return {
        "n_wrong": len(wrong), "n_correct": int((lab == "correct").sum()),
        "caught": len(caught),
        "false_alarms": int(sum(1 for e in lab.index if lab[e] == "correct" and e in gone)),
        "fixed": None,
        "removed_wrong": [{"edge_id": e, "dish": rows.loc[e, "head"], "tail": rows.loc[e, "tail"],
                           "evidence": rows.loc[e, "evidence"],
                           "replacement": repl.get(e, (None, None))[0],
                           "replacement_score": repl.get(e, (None, None))[1]} for e in caught],
    }
