"""Report tables: rows in, one ``.md`` and one ``.csv`` per table out (``tables_dir``).

    from foodkg.eval import tables
    t = tables.levels_table(json.load(open(path("m1_levels_json"))))
    tables.write(t, path("tables_dir"))        # rq1_levels.md + rq1_levels.csv

Every builder takes plain data that was already read from a result file and returns a
``Table``; none of them loads a model or the graph. Numbers are printed with 3 decimals, a
mean over seeds as ``mean ± SD`` (sample SD, ddof = 1, as in ``foodkg.m1.figures``). The same
input always gives the same bytes: rows are sorted, newlines are ``\\n``, no dates are written.

RQ1 (this module, from Member 2's JSON files):
    levels_table   accuracy and macro-F1 per nutrient, every model next to most-frequent (D8)
    links_table    MRR and Hits@10 of M1 next to DistMult alone
    errors_table   AUC on the injected corruptions; real-label rows, ``pending`` until
                   ``triples_labeled`` is there

Owner: Member 4. Script: scripts/12_make_tables.py.
"""

from __future__ import annotations

import csv
import io
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from foodkg.config import load_config
from foodkg.levels import NUTRIENTS

PENDING = "pending"
NONE = "–"            # the metric does not exist for this cell (e.g. macro-F1 of one class)

MODEL_NAMES = {
    "rgcn": "M1 (R-GCN)",
    "mlp": "MLP (no graph)",
    "distmult": "DistMult alone",
    "calculator": "USDA calculator",
    "most_frequent": "Most frequent level",
}
EVAL_NAMES = {
    "arab_test": "30 Arab test dishes",
    "arab_cv": "71 Arab training dishes (5-fold CV)",
    "fndds_test": "FNDDS test foods",
    "calculator": "Arab test dishes with a book recipe",
}
NUTRIENT_NAMES = {"fat": "Fat", "saturated_fat": "Sat. fat", "sugars": "Sugars", "salt": "Salt"}


@dataclass
class Table:
    """One report table. ``rows`` hold display strings, in ``columns`` order."""

    name: str                    # file name without extension
    title: str
    columns: Sequence[str]
    rows: list[list[str]]
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        for r in self.rows:
            if len(r) != len(self.columns):
                raise ValueError(f"{self.name}: row {r} does not fit the columns {self.columns}")


# --------------------------------------------------------------------------- writing


def to_markdown(t: Table) -> str:
    def line(cells: Iterable[str]) -> str:
        return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"

    out = [f"# {t.title}", "", line(t.columns), line(["---"] * len(t.columns))]
    out += [line(r) for r in t.rows]
    if t.notes:
        out += [""] + [f"- {n}" for n in t.notes]
    return "\n".join(out) + "\n"


def to_csv(t: Table) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(t.columns)
    writer.writerows(t.rows)
    return buf.getvalue()


def write(t: Table, out_dir: Path) -> list[Path]:
    """Write ``<name>.md`` and ``<name>.csv``; return the two paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for ext, text in (("md", to_markdown(t)), ("csv", to_csv(t))):
        f = out_dir / f"{t.name}.{ext}"
        f.write_bytes(text.encode("utf-8"))      # bytes: the same file on Windows and Linux
        files.append(f)
    return files


# --------------------------------------------------------------------------- numbers


def num(x: float | None, digits: int = 3) -> str:
    return NONE if x is None else f"{x:.{digits}f}"


def mean_sd(values: Sequence[float | None], digits: int = 3) -> str:
    """``mean ± SD`` over seeds; one value alone has no spread; None (no metric) -> ``–``."""
    vals = [v for v in values if v is not None]
    if not vals:
        return NONE
    if len(vals) != len(values):
        raise ValueError(f"some seeds have the metric and some do not: {list(values)}")
    if len(vals) == 1:
        return num(vals[0], digits)
    return f"{statistics.fmean(vals):.{digits}f} ± {statistics.stdev(vals):.{digits}f}"


def _by_seed(entries: Iterable[Mapping], key: Sequence[str]) -> dict[tuple, list[Mapping]]:
    """Group entries by ``key``, sorted by seed; the same run twice in a file is an error."""
    groups: dict[tuple, dict[int, Mapping]] = {}
    for e in entries:
        k = tuple(e.get(c) for c in key)
        seeds = groups.setdefault(k, {})
        if e["seed"] in seeds:
            raise ValueError(f"two entries for {dict(zip(key, k, strict=True))} seed {e['seed']}")
        seeds[e["seed"]] = e
    return {k: [s[i] for i in sorted(s)] for k, s in groups.items()}


def _seeds(entries: Sequence[Mapping]) -> str:
    return ", ".join(str(e["seed"]) for e in entries)


# --------------------------------------------------------------------------- RQ1: levels


def _level_cells(metrics: Sequence[Mapping], single_class: Iterable[str], fixed: bool) -> list[str]:
    """Accuracy and macro-F1 per nutrient over seeds. ``fixed``: the model has no randomness,
    so equal seeds are printed as one value."""
    cells = []
    for n in NUTRIENTS:
        for metric in ("accuracy", "macro_f1"):
            vals = [m[metric].get(n) for m in metrics]
            if metric == "macro_f1" and n in single_class:
                vals = [None]
            if fixed and len(set(vals)) == 1:
                vals = vals[:1]
            cells.append(mean_sd(vals))
    return cells


def levels_table(entries: Iterable[Mapping]) -> Table:
    """RQ1 levels: every model on every set, accuracy and macro-F1 next to most-frequent.

    The baseline is read from the ``most_frequent`` block every entry carries, so it is always
    the one of the same dishes; entries of one set that disagree about it are an error.
    """
    single = {"arab_test": set(load_config("eval")["single_class_on_arab_test"])}
    single["calculator"] = single["arab_test"]      # a subset of the same 30 dishes
    groups = _by_seed(entries, ("eval", "with_fndds", "model"))
    rows, notes = [], []
    for ev in EVAL_NAMES:
        one = single.get(ev, set())
        block = {(f, m): es for (e, f, m), es in groups.items() if e == ev}
        if not block:
            continue
        for model in ("rgcn", "mlp", "calculator"):
            for fndds in (True, False):
                es = block.get((fndds, model))
                if not es:
                    continue
                trained = "n/a" if model == "calculator" else ("yes" if fndds else "no")
                rows.append([EVAL_NAMES[ev], MODEL_NAMES[model], trained, _seeds(es),
                             *_level_cells(es, one, fixed=model == "calculator")])
        every = [e for es in block.values() for e in es]
        base = {}                                   # fndds -> the baseline's cells
        for fndds in (True, False):
            blocks = [e["most_frequent"] for e in every
                      if e.get("with_fndds") == fndds and e.get("most_frequent")]
            if not blocks:
                continue
            if any(b != blocks[0] for b in blocks):
                raise ValueError(f"{ev}: the entries disagree about the most-frequent baseline")
            base[fndds] = _level_cells(blocks[:1], one, fixed=True)
        if not base:
            raise ValueError(f"{ev}: no most-frequent baseline in m1_levels.json")
        if len(base) == 2 and base[True] == base[False]:
            rows.append([EVAL_NAMES[ev], MODEL_NAMES["most_frequent"], "yes / no", NONE,
                         *base[True]])
        else:
            for fndds, cells in base.items():
                rows.append([EVAL_NAMES[ev], MODEL_NAMES["most_frequent"],
                             "yes" if fndds else "no", NONE, *cells])
        counts = {tuple(e["n_labels"][n] for n in NUTRIENTS) for e in every}
        if len(counts) != 1:
            raise ValueError(f"{ev}: the entries have different label counts {sorted(counts)}")
        shown = ", ".join(
            f"{NUTRIENT_NAMES[n].lower()} {c}"
            for n, c in zip(NUTRIENTS, counts.pop(), strict=True)
        )
        notes.append(f"{EVAL_NAMES[ev]}: labels per nutrient: {shown}.")
    columns = ["Test set", "Model", "Trained with FNDDS", "Seeds"]
    for n in NUTRIENTS:
        columns += [f"{NUTRIENT_NAMES[n]} acc.", f"{NUTRIENT_NAMES[n]} macro-F1"]
    notes = [
        "Mean ± SD over the seeds listed. Macro-F1 averages over the levels present in the set.",
        f"Sugars on the Arab test dishes: every dish is low, so only accuracy exists ({NONE}).",
        "Most frequent level: the most common level of the training labels, for every dish.",
    ] + notes
    return Table("rq1_levels", "RQ1: nutrient levels predicted by M1 and its baselines",
                 columns, rows, notes)


# --------------------------------------------------------------------------- RQ1: links


def links_table(entries: Iterable[Mapping]) -> Table:
    """RQ1 links: filtered MRR and Hits@10 of M1 next to DistMult without the GNN."""
    groups = _by_seed(entries, ("eval", "with_fndds", "model"))
    rows, sizes = [], set()
    for model in ("rgcn", "distmult"):
        for (_, fndds, m), es in sorted(groups.items(), key=lambda g: not g[0][1]):
            if m != model:
                continue
            rows.append([MODEL_NAMES[model], "yes" if fndds else "no", _seeds(es),
                         mean_sd([e["mrr"] for e in es]), mean_sd([e["hits@10"] for e in es])])
            sizes |= {(e["n_held_out"], e["n_candidates"]) for e in es}
    if len(sizes) != 1:
        raise ValueError(f"links: the runs rank different edge sets {sorted(sizes)}")
    held, cands = sizes.pop()
    return Table(
        "rq1_links", "RQ1: predicting the hidden ingredients of Arab dishes",
        ["Model", "Trained with FNDDS", "Seeds", "MRR", "Hits@10"], rows,
        [f"{held} hidden Arab contains edges, each ranked among {cands} ingredients (filtered).",
         "Mean ± SD over the seeds listed."],
    )


# --------------------------------------------------------------------------- RQ1: errors


def errors_table(entries: Iterable[Mapping], labeled_exists: bool) -> Table:
    """RQ1 error detection: AUC on injected corruptions, then M1 on the hand-labeled triples.

    Member 2's entries: ``corruptions`` and ``triples_labeled`` (AUC, script 06) and
    ``repair_triples_labeled`` (caught / false alarms / fixed, script 07). The last two exist
    only once Member 1's labels do; until then their rows say ``pending``.
    """
    by_eval = _by_seed(entries, ("eval", "model"))

    def size(e: Mapping) -> str:
        return f"{e['n_wrong']} wrong, {e['n_correct']} correct"

    rows = []
    for e in by_eval.get(("corruptions", "rgcn"), []):
        seed = str(e["seed"])
        rows.append(["Injected corruptions, all", seed, "AUC", num(e["auc"]), size(e)])
        for kind in ("random", "similar"):
            if kind in e.get("by_kind", {}):
                rows.append([f"Injected corruptions, {kind} ingredient", seed, "AUC",
                             num(e["by_kind"][kind]), NONE])
    real = "Real extraction errors (hand-labeled triples)"
    aucs = by_eval.get(("triples_labeled", "rgcn"), [])
    repairs = by_eval.get(("repair_triples_labeled", "rgcn"), [])
    for e in aucs:
        rows.append([real, str(e["seed"]), "AUC", num(e["auc"]), size(e)])
    if not aucs:
        rows.append([real, NONE, "AUC", PENDING, PENDING])
    for e in repairs:
        fixed = PENDING if e.get("fixed") is None else f"{e['fixed']} of {e['caught']}"
        for metric, value in (
            ("Wrong triples caught", f"{e['caught']} of {e['n_wrong']}"),
            ("Correct triples removed", f"{e['false_alarms']} of {e['n_correct']}"),
            ("Caught triples fixed", fixed),
        ):
            rows.append([real, str(e["seed"]), metric, value, size(e)])
    if not repairs:
        for metric in ("Wrong triples caught", "Correct triples removed", "Caught triples fixed"):
            rows.append([real, NONE, metric, PENDING, PENDING])
    notes = ["Every triple is scored by the fold model that did not train on it. AUC 0.5 = chance."]
    if any(PENDING in r for r in rows):
        notes.append(
            "Pending: " + ("M1's results on triples_labeled.csv (Member 2, G16)."
                           if labeled_exists
                           else "triples_labeled.csv is not there yet (Member 1, #19)."))
    return Table("rq1_errors", "RQ1: wrong ingredient links found by M1",
                 ["Triples", "Seed", "Metric", "Value", "Size"], rows, notes)
