"""RQ1 figures (G17): two PNGs into ``figures_dir``, made from result files. Owner: Member 2.

    entries = json.loads(path("m1_levels_json").read_text(encoding="utf-8"))
    plot_macro_f1(macro_f1_table(entries), figures_dir / "m1_macro_f1.png")
    truth = truth_levels(load_graph("v0").edges, split)
    plot_confusion(confusion(preds, truth, ("fat", "salt")), figures_dir / "m1_confusion.png")

1. ``m1_macro_f1.png``: per-nutrient macro-F1 of each model on the three level sets
   (arab_test, arab_cv, fndds_test), mean over seeds with the spread (standard deviation) as
   error bars, and the most-frequent baseline as a dashed line per nutrient. A set or a model
   that has not run yet is left out; sugars on arab_test is single-class (no macro-F1).
2. ``m1_confusion.png``: confusion matrices (true level x predicted level, counts) of M1
   (``main_seed0`` rows of ``m1_level_predictions``) on the 30 test dishes, for fat and salt.

The table functions need only pandas; matplotlib is imported inside the plot functions.
Truth for the confusion matrix = the test dishes' ``lu`` has_level edges (metrics only: these
labels never reach training, docs/LEAKAGE.md).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from foodkg import schema
from foodkg.graph.to_pyg import TEST_LABEL_SOURCE
from foodkg.levels import LEVELS, NUTRIENTS

SETS = ("arab_test", "arab_cv", "fndds_test")
SET_TITLES = {"arab_test": "30 Arab test dishes", "arab_cv": "Arab training dishes, 5-fold CV",
              "fndds_test": "FNDDS test foods"}
# (model, with_fndds, label), in drawing order; most-frequent is drawn as a line, not a bar
MODELS = (("rgcn", True, "M1 (R-GCN)"), ("rgcn", False, "M1, Arab only"), ("mlp", True, "MLP"))
MOST_FREQUENT = "Most frequent"
NUTRIENT_LABELS = {"fat": "fat", "saturated_fat": "sat. fat", "sugars": "sugars", "salt": "salt"}
MAX_BYTES = 300_000  # docs/DATA_CONTRACTS.md: report figures under 300 KB


def _num(v) -> float:
    return float("nan") if v is None else float(v)


def macro_f1_table(entries: Iterable[Mapping]) -> pd.DataFrame:
    """One row per (eval, nutrient, label): mean and std of macro-F1 over seeds, n_seeds.

    Models from ``MODELS``; ``MOST_FREQUENT`` from the entries' own most-frequent numbers (the
    same on every seed). A value that is None (single-class set) counts as missing.
    """
    rows = []
    entries = list(entries)
    for model, with_fndds, label in MODELS:
        for ev in SETS:
            mine = [e for e in entries if e.get("model") == model
                    and bool(e.get("with_fndds")) == with_fndds and e.get("eval") == ev]
            for n in NUTRIENTS:
                vals = [_num(e["macro_f1"].get(n)) for e in mine]
                vals = [v for v in vals if not math.isnan(v)]
                if vals:
                    rows.append({"eval": ev, "nutrient": n, "label": label,
                                 "mean": float(np.mean(vals)),
                                 "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                 "n_seeds": len(vals)})
    for ev in SETS:
        # the majority class comes from each run's training labels: with FNDDS (the main
        # setting) it differs from the Arab-only runs, so the line uses with-FNDDS runs only
        withmf = [e for e in entries if e.get("eval") == ev and "most_frequent" in e
                  and bool(e.get("with_fndds"))]
        for n in NUTRIENTS:
            vals = [_num(e["most_frequent"]["macro_f1"].get(n)) for e in withmf]
            vals = [v for v in vals if not math.isnan(v)]
            if vals:
                rows.append({"eval": ev, "nutrient": n, "label": MOST_FREQUENT,
                             "mean": vals[0], "std": 0.0, "n_seeds": len(vals)})
    return pd.DataFrame(rows, columns=["eval", "nutrient", "label", "mean", "std", "n_seeds"])


def truth_levels(edges: pd.DataFrame, split: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    """``dish, nutrient, level`` of the test dishes from their ``lu`` has_level edges."""
    tests = {schema.dish_id(s) for s in split["test"]}
    e = edges[(edges["relation"] == "has_level") & (edges["source"] == TEST_LABEL_SOURCE)
              & edges["head"].isin(tests) & (edges["status"] != "removed")]
    if e.empty:
        return pd.DataFrame(columns=["dish", "nutrient", "level"])
    parts = e["tail"].str.split(":", expand=True)
    return pd.DataFrame({"dish": e["head"].to_numpy(), "nutrient": parts[1].to_numpy(),
                         "level": parts[2].to_numpy()})


def confusion(preds: pd.DataFrame, truth: pd.DataFrame, nutrients: Sequence[str],
              model: str = "main_seed0") -> dict[str, np.ndarray]:
    """{nutrient: 3x3 counts}, rows = true level, columns = predicted level (``LEVELS`` order).
    Only dishes with both a truth row and a prediction of ``model`` count."""
    p = preds[preds["model"] == model]
    both = truth.merge(p[["dish", "nutrient", "predicted_level"]], on=["dish", "nutrient"])
    out = {}
    for n in nutrients:
        m = np.zeros((len(LEVELS), len(LEVELS)), dtype=int)
        sub = both[both["nutrient"] == n]
        for t, q in zip(sub["level"], sub["predicted_level"], strict=True):
            m[LEVELS.index(t), LEVELS.index(q)] += 1
        out[n] = m
    return out


def _save(fig, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    size = out.stat().st_size
    if size > MAX_BYTES:
        raise ValueError(f"{out} is {size} bytes; figures must stay under {MAX_BYTES}")
    return out


def plot_macro_f1(table: pd.DataFrame, out: Path) -> Path:
    """Figure 1: a panel per level set that has results, grouped bars per nutrient."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = [s for s in SETS if (table["eval"] == s).any()]
    if not sets:
        raise ValueError("no macro-F1 results to plot")
    labels = [lab for _, _, lab in MODELS if (table["label"] == lab).any()]
    colors = {"M1 (R-GCN)": "#1f5fa8", "M1, Arab only": "#7fa7d4", "MLP": "#9a9a9a"}
    fig, axes = plt.subplots(1, len(sets), figsize=(3.6 * len(sets), 3.4), sharey=True,
                             squeeze=False)
    width = 0.8 / max(len(labels), 1)
    for ax, s in zip(axes[0], sets, strict=True):
        t = table[table["eval"] == s]
        for k, lab in enumerate(labels):
            r = t[t["label"] == lab].set_index("nutrient")
            xs = [i + (k - (len(labels) - 1) / 2) * width
                  for i, n in enumerate(NUTRIENTS) if n in r.index]
            ns = [n for n in NUTRIENTS if n in r.index]
            ax.bar(xs, r.loc[ns, "mean"], width, yerr=r.loc[ns, "std"], capsize=2,
                   color=colors.get(lab, "#bbbbbb"), label=lab)
        mf = t[t["label"] == MOST_FREQUENT].set_index("nutrient")
        first = True
        for i, n in enumerate(NUTRIENTS):
            if n in mf.index:
                ax.hlines(mf.loc[n, "mean"], i - 0.45, i + 0.45, colors="black",
                          linestyles="dashed", linewidth=1, label=MOST_FREQUENT if first else None)
                first = False
        for i, n in enumerate(NUTRIENTS):
            if not ((t["nutrient"] == n) & (t["label"] != MOST_FREQUENT)).any():
                ax.text(i, 0.03, "no macro-F1\n(one class)", ha="center", fontsize=7,
                        color="#555555")
        ax.set_xticks(range(len(NUTRIENTS)), [NUTRIENT_LABELS[n] for n in NUTRIENTS])
        ax.set_title(SET_TITLES[s], fontsize=10)
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("macro-F1 (mean ± SD over seeds)")
    handles, names = axes[0][0].get_legend_handles_labels()
    seen = dict(zip(names, handles, strict=True))
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=len(seen), frameon=False,
               bbox_to_anchor=(0.5, -0.08))
    try:
        return _save(fig, out)
    finally:
        plt.close(fig)


def plot_confusion(mats: Mapping[str, np.ndarray], out: Path) -> Path:
    """Figure 2: one confusion matrix per nutrient (counts written in the cells)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not mats:
        raise ValueError("no confusion matrices to plot")
    fig, axes = plt.subplots(1, len(mats), figsize=(3.2 * len(mats), 3.2), squeeze=False,
                             layout="constrained")
    for k, (ax, (n, m)) in enumerate(zip(axes[0], mats.items(), strict=True)):
        ax.imshow(m, cmap="Blues", vmin=0, vmax=max(int(m.max()), 1))
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, str(m[i, j]), ha="center", va="center",
                        color="white" if m[i, j] > m.max() / 2 else "black")
        ax.set_xticks(range(len(LEVELS)), LEVELS)
        ax.set_yticks(range(len(LEVELS)), LEVELS)
        ax.set_xlabel("predicted")
        if k == 0:  # one y label: the second panel's would overlap the first
            ax.set_ylabel("true (LU)")
        ax.set_title(f"{NUTRIENT_LABELS[n]} (n = {int(m.sum())})", fontsize=10)
    try:
        return _save(fig, out)
    finally:
        plt.close(fig)
