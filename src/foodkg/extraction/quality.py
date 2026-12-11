"""Extraction quality (playbook J21, J26, J27): sample LLM-extracted triples for labeling,
summarize the labels, and list M1's replacements to mark.

    sample = sample_triples(edges)                       # 200 Arab contains edges, source llm
    sheet = triples_sheet(sample, nodes, usda_links)     # the rows of the sheet "P12 triples"
    double_sheet(sheet)                                  # the 50 rows of the second labeler
    import_labels(sheet, first, second)                  # the two exports -> triples_labeled
    summarize(triples_labeled)                           # precision, error types (script 12)
    replacements_sheet(removed_wrong, nodes, labeled)    # M1's replacements to mark (J27)

One member labels every row; a second one labels the 50 rows marked ``double_label`` in their
own sheet, which has none of the first labels (agreement). The first label always counts: it is
never changed after the second one is seen. Nobody labels data for a model they train (LEAKAGE
rule 12), so Member 2 labels nothing here. Owner: Member 1.
"""

from __future__ import annotations

import pandas as pd

from foodkg.data import arab

ERROR_TYPES = ("missed", "wrong_usda_match", "not_an_ingredient", "other")
SHEET_COLUMNS = ("edge_id", "head", "dish", "tail", "usda_description", "mention", "evidence",
                 "source_ref", "double_label", "label", "error_type", "labeler", "notes")
LABELED_COLUMNS = ("edge_id", "head", "tail", "mention", "evidence", "label", "error_type",
                   "labeler", "notes")
LABELS = ("correct", "wrong")
SECOND_COLUMNS = ("label_2", "error_type_2", "labeler_2")      # empty outside the double rows
REPLACEMENT_COLUMNS = ("edge_id", "dish", "mention", "evidence", "wrong_ingredient",
                       "replacement", "replacement_description", "mark", "checked_by", "notes")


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
    ``double_label`` mark on ``n_double`` random rows (the second, blind labels), empty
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


def double_sheet(sheet: pd.DataFrame) -> pd.DataFrame:
    """The ``double_label`` rows for the second labeler, with every label column empty."""
    out = sheet[sheet["double_label"] == "yes"].drop(columns="double_label")
    return out.assign(label="", error_type="", labeler="", notes="").reset_index(drop=True)


def _labels(export: pd.DataFrame, wanted: list[str], who: str) -> dict[str, dict]:
    """edge_id -> its label cells, from a sheet export; every wanted row exactly once."""
    df = export.fillna("").astype(str)
    if df["edge_id"].duplicated().any():
        raise ValueError(f"{who}: an edge_id appears twice")
    if set(df["edge_id"]) != set(wanted):
        raise ValueError(f"{who}: {len(set(wanted) - set(df['edge_id']))} rows missing, "
                         f"{len(set(df['edge_id']) - set(wanted))} rows not in the sample")
    return {r["edge_id"]: {"label": r["label"].strip().lower(),
                           "error_type": r["error_type"].strip().lower(),
                           "labeler": r["labeler"].strip(), "notes": r["notes"].strip()}
            for r in df.to_dict("records")}


def import_labels(sheet: pd.DataFrame, first: pd.DataFrame,
                  second: pd.DataFrame | None = None) -> pd.DataFrame:
    """triples_labeled.csv from the exported sheets. ``sheet``: ``triples_sheet`` made again from
    graph v0, the source of every column but the labels, so an edited cell cannot get in."""
    ids = list(sheet["edge_id"])
    one = _labels(first, ids, "first labels")
    out = sheet[["edge_id", "head", "tail", "mention", "evidence"]].copy()
    for c in ("label", "error_type", "labeler", "notes"):
        out[c] = [one[e][c] for e in ids]
    if second is not None:
        two = _labels(second, list(sheet.loc[sheet["double_label"] == "yes", "edge_id"]),
                      "second labels")
        for c in ("label", "error_type", "labeler"):
            out[f"{c}_2"] = [two.get(e, {}).get(c, "") for e in ids]
    return out


def check_labeled(labeled: pd.DataFrame) -> list[str]:
    """Problems in triples_labeled.csv: columns, labels, error types, for both labelers (empty
    list = fine)."""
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
        if not any(r.get(c) for c in SECOND_COLUMNS):
            continue
        if r.get("label_2") not in LABELS:
            out.append(f"row {i}: label_2 {r.get('label_2')!r} is not correct / wrong")
        if (r.get("label_2") == "wrong") != (r.get("error_type_2") in ERROR_TYPES):
            out.append(f"row {i}: error_type_2 does not fit label_2")
        if r.get("labeler_2") in ("", None, r["labeler"]):
            out.append(f"row {i}: labeler_2 must be another member")
    return out


def agreement(labeled: pd.DataFrame) -> dict | None:
    """``{"n", "agree", "kappa"}`` of the two labelers on correct / wrong (Cohen's kappa; None when
    both gave one and the same label everywhere). None without second labels."""
    if "label_2" not in labeled:
        return None
    df = labeled.fillna("").astype(str)
    df = df[df["label_2"].isin(LABELS)]
    if df.empty:
        return None
    from sklearn.metrics import cohen_kappa_score

    a, b = list(df["label"]), list(df["label_2"])
    kappa = None if len(set(a) | set(b)) == 1 else round(float(cohen_kappa_score(a, b)), 4)
    return {"n": len(df), "agree": round(float((df["label"] == df["label_2"]).mean()), 4),
            "kappa": kappa}


def summarize(labeled: pd.DataFrame, splits: dict | None = None) -> dict:
    """{"n", "precision", "by_error_type", "by_split", "double"} from triples_labeled (script 12);
    ``double`` is ``agreement`` (None without second labels). Only the first labels count for
    the precision."""
    splits = splits or arab.split()
    test = set(splits["test"])
    df = labeled.fillna("").astype(str)
    df = df[df["label"].isin(LABELS)]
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
            "by_split": by_split, "double": agreement(df)}


# ---------------------------------------------------------------- M1's replacements (J27)


def replacements_sheet(removed_wrong: list[dict], nodes: pd.DataFrame,
                       labeled: pd.DataFrame) -> pd.DataFrame:
    """The sheet "P12 replacements": the ``wrong`` triples M1 removed and put another USDA food in
    the place of (``removed_wrong`` of ``m1_errors.json``, Member 2's G16). ``mark`` is empty:
    right / wrong against the recipe, by a person who does not train M1 (rule 12). M1's score is
    left out so that it cannot influence the mark."""
    names = (nodes.set_index("node_id") if "node_id" in nodes else nodes)["name"].to_dict()
    mention = labeled.set_index("edge_id")["mention"].to_dict()
    rows = [{"edge_id": r["edge_id"], "dish": names.get(r["dish"], r["dish"]),
             "mention": mention[r["edge_id"]], "evidence": r["evidence"],
             "wrong_ingredient": names.get(r["tail"], r["tail"]), "replacement": r["replacement"],
             "replacement_description": names.get(r["replacement"], ""),
             "mark": "", "checked_by": "", "notes": ""}
            for r in removed_wrong if r["replacement"]]
    return pd.DataFrame(rows, columns=list(REPLACEMENT_COLUMNS))


def count_fixed(marked: pd.DataFrame, removed_wrong: list[dict]) -> int:
    """Replacements marked ``right`` (Member 2's ``fixed``). Raises unless every one is marked."""
    df = marked.fillna("").astype(str)
    want = {r["edge_id"] for r in removed_wrong if r["replacement"]}
    marks = df["mark"].str.strip().str.lower()
    if len(df) != len(want) or set(df["edge_id"]) != want:
        raise ValueError(f"the sheet must have the {len(want)} replaced triples, once each")
    if not marks.isin(["right", "wrong"]).all() or (df["checked_by"].str.strip() == "").any():
        raise ValueError("every row needs mark = right / wrong and checked_by")
    return int((marks == "right").sum())
