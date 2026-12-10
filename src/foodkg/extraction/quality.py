"""Extraction quality (playbook J21, J26): sample LLM-extracted triples for labeling, summarize
the labels.

    sample = sample_triples(edges)                       # 200 Arab contains edges, source llm
    sheet = triples_sheet(sample, nodes, usda_links)     # the rows of the sheet "P12 triples"
    summarize(triples_labeled)                           # precision, error types (script 12)

Member 1 labels every row; Member 4 labels the 50 rows marked ``double_label`` without seeing
Member 1's labels (agreement). Nobody labels data for a model they train (LEAKAGE rule 12):
Member 1 does not train M1. Owner: Member 1.
"""

from __future__ import annotations

import pandas as pd

from foodkg.data import arab

ERROR_TYPES = ("missed", "wrong_usda_match", "not_an_ingredient", "other")
SHEET_COLUMNS = ("edge_id", "head", "dish", "tail", "usda_description", "mention", "evidence",
                 "source_ref", "double_label", "label", "error_type", "labeler", "notes")
LABELED_COLUMNS = ("edge_id", "head", "tail", "mention", "evidence", "label", "error_type",
                   "labeler", "notes")


def sample_triples(edges: pd.DataFrame, n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Uniform random ``n`` Arab contains edges with source llm (training and test dishes)."""
    pool = edges[(edges["relation"] == "contains") & (edges["source"] == "llm")
                 & edges["head"].str.startswith("dish:arab:")]
    if len(pool) <= n:
        return pool.reset_index(drop=True)
    return pool.sample(n=n, random_state=seed).reset_index(drop=True)


def _mention(row: dict, links: dict) -> str:
    """The extracted mention behind an edge: source_ref starts '<recipe_id> line <n>'."""
    parts = str(row["source_ref"]).split()
    if len(parts) >= 3 and parts[1] == "line":
        return links.get((parts[0], parts[2], row["tail"].removeprefix("ing:")), "")
    return ""


def triples_sheet(sample: pd.DataFrame, nodes: pd.DataFrame, usda_links: pd.DataFrame,
                  n_double: int = 50, seed: int = 42) -> pd.DataFrame:
    """The sheet rows: the edge, the dish and USDA names, the mention and evidence, a
    ``double_label`` mark on ``n_double`` random rows (Member 4's blind labels), empty
    label / error_type / labeler / notes."""
    names = nodes.set_index("node_id")["name"].to_dict() if "node_id" in nodes else \
        nodes["name"].to_dict()
    links = {}
    for r in usda_links.fillna("").astype(str).to_dict("records"):
        if r["ndb"].strip():
            key = (r["recipe_id"], str(int(float(r["line_no"]))),
                   str(int(float(r["ndb"]))))
            links.setdefault(key, r["mention"])
    rows = sample.to_dict("records")
    double = set(pd.Series(range(len(rows))).sample(n=min(n_double, len(rows)),
                                                    random_state=seed))
    out = []
    for i, r in enumerate(rows):
        out.append({
            "edge_id": r["edge_id"], "head": r["head"], "dish": names.get(r["head"], ""),
            "tail": r["tail"], "usda_description": names.get(r["tail"], ""),
            "mention": _mention(r, links), "evidence": r["evidence"],
            "source_ref": r["source_ref"], "double_label": "yes" if i in double else "",
            "label": "", "error_type": "", "labeler": "", "notes": "",
        })
    return pd.DataFrame(out, columns=list(SHEET_COLUMNS))


def check_labeled(labeled: pd.DataFrame) -> list[str]:
    """Problems in triples_labeled.csv: columns, labels, error types (empty list = fine)."""
    missing = [c for c in LABELED_COLUMNS if c not in labeled.columns]
    if missing:
        return [f"missing columns {missing}"]
    out = []
    for i, r in enumerate(labeled.fillna("").astype(str).to_dict("records"), start=2):
        if r["label"] not in ("correct", "wrong"):
            out.append(f"row {i}: label {r['label']!r} is not correct / wrong")
        if r["label"] == "wrong" and r["error_type"] not in ERROR_TYPES:
            out.append(f"row {i}: wrong needs an error_type in {ERROR_TYPES}")
        if r["label"] == "correct" and r["error_type"]:
            out.append(f"row {i}: a correct triple has no error_type")
        if not r["labeler"]:
            out.append(f"row {i}: labeler is empty")
    return out


def summarize(labeled: pd.DataFrame, splits: dict | None = None) -> dict:
    """{"n", "precision", "by_error_type", "by_split"} from triples_labeled (script 12)."""
    splits = splits or arab.split()
    test = set(splits["test"])
    df = labeled.fillna("").astype(str)
    df = df[df["label"].isin(["correct", "wrong"])]
    n = len(df)

    def precision(part: pd.DataFrame) -> float | None:
        return round(float((part["label"] == "correct").mean()), 4) if len(part) else None

    slug = df["head"].str.removeprefix("dish:arab:")
    by_split = {}
    for name, part in (("train", df[~slug.isin(test)]), ("test", df[slug.isin(test)])):
        by_split[name] = {"n": len(part), "precision": precision(part)}
    wrong = df[df["label"] == "wrong"]
    return {"n": n, "precision": precision(df),
            "by_error_type": {e: int((wrong["error_type"] == e).sum()) for e in ERROR_TYPES},
            "by_split": by_split}
