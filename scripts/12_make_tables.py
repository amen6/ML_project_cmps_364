"""12: Score every run file and make every results table (CIs, McNemar, splits, safety, error
    breakdown).

Owner: Member 4. Due: Gate 3 (regenerate from a clean session, tag gate3-results).

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    m1_levels_json, m1_links_json, m1_errors_json
    run_file (all), test_questions, consistency, unanswerable
    retrieval_run (all), retrieval_misses (S16)
    ratings, ratings_key (the key is on Drive)
    graph_stats, triples_labeled (extraction quality: foodkg.extraction.quality.summarize)
    rules, aliases (traceability check; linking errors)
    configs/eval.yaml
Outputs (tables_dir, one .md + .csv each):
    rq1_levels, rq1_links, rq1_errors        M1 next to its baselines
    rq2_retrieval                            Recall@5 of the retrievers
    rq2_splits, rq2_misses                   Recall@5 by type and language; why M2 missed
    rq3_systems, rq3_splits, rq3_ablations   accuracy with CIs and McNemar; the oracle
    rq3_safety                               unsafe-answer rate, allergen split
    rq3_consistency_unanswerable, rq3_traceability
    error_breakdown                          one cause per wrong answer of ours
    extraction_quality, graph_stats
Notes:
  * Reads only result files: it never calls a model, so it runs in seconds on a laptop. It
    needs statsmodels once there are run files: pip install -e ".[eval]".
  * A table whose input is not there yet is skipped and says which file it needs; a system
    without a run file is a row of "pending".
  * m2_stand_in set (configs/eval.yaml): the systems that ran without M2's stage 2 are marked
    in every table. The script stops if the run files do not fit the setting.
  * The same inputs give exactly the same files.

Run from the repository root:
    python scripts/12_make_tables.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse
import csv
import json
import random

import numpy as np
import pandas as pd

from foodkg.config import load_config, path
from foodkg.eval import run_tables, tables, traceability
from foodkg.systems.runs import read_jsonl, run_name


def _json(name: str):
    return json.loads(path(name).read_text(encoding="utf-8"))


def _csv(name: str) -> list[dict]:
    with open(path(name), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_runs(cfg: dict, test_set: str) -> dict[str, dict[int, list[dict]]]:
    """system -> seed -> run-file lines, for every run file that exists."""
    out = {}
    for system in [*cfg["systems"], *cfg["ablations"], cfg["oracle"]]:
        for seed in cfg["seeds"]:
            f = path("run_file", system=run_name(system, test_set), seed=seed)
            if f.exists():
                out.setdefault(system, {})[seed] = read_jsonl(f)
    return out


def _misses() -> list[dict]:
    """retrieval_misses (S16), [] while it is not there (or before the path existed)."""
    try:
        f = path("retrieval_misses")
    except KeyError:
        return []
    return _csv("retrieval_misses") if f.exists() else []


def load_retrieval(cfg: dict) -> dict[str, dict[int, list[dict]]]:
    out = {}
    for variant in run_tables.VARIANT_NAMES:
        for seed in cfg["seeds"]:
            f = path("retrieval_run", variant=variant, seed=seed)
            if f.exists():
                out.setdefault(variant, {})[seed] = read_jsonl(f)
    return out


def dish_linker():
    from foodkg.qa.link import link
    from foodkg.qa.retrieve import default_aliases

    threshold = load_config("m2")["fuzzy_threshold"]
    return lambda text: link(text, default_aliases(), fuzzy_threshold=threshold)["dish"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    cfg = load_config("eval")
    out_dir = path("tables_dir")
    runs, retrieval = load_runs(cfg, "test"), load_retrieval(cfg)
    run_tables.check_stand_in(runs, cfg)
    skipped = []

    def make(name: str, inputs: tuple[str, ...], build, unless: str = "") -> None:
        """Write one table, or say why not: a missing input file, or the reason ``unless``."""
        missing = [str(path(i)) for i in inputs if not path(i).exists()]
        if missing or unless:
            skipped.append(f"{name}: " + (f"needs {', '.join(missing)}" if missing else unless))
            return
        t = build()
        if t.name != name:
            raise ValueError(f"table {t.name} was announced as {name}")
        for f in tables.write(t, out_dir):
            print(f"wrote {f} ({len(t.rows)} rows)")

    make("rq1_levels", ("m1_levels_json",), lambda: tables.levels_table(_json("m1_levels_json")))
    make("rq1_links", ("m1_links_json",), lambda: tables.links_table(_json("m1_links_json")))
    make("rq1_errors", ("m1_errors_json",), lambda: tables.errors_table(
        _json("m1_errors_json"), path("triples_labeled").exists()))
    make("rq2_retrieval", (), lambda: run_tables.retrieval_table(retrieval, cfg["top_k"]),
         unless="" if retrieval else "no retrieval_run file yet (Moussa, script 10)")

    no_runs = "" if runs else "no run file yet (script 11)"
    test = ("test_questions",)
    questions = read_jsonl(path("test_questions")) if path("test_questions").exists() else []
    make("rq2_splits", test,
         lambda: run_tables.retrieval_splits_table(retrieval, questions, cfg["top_k"]),
         unless="" if retrieval else "no retrieval_run file yet (Moussa, script 10)")
    misses = _misses()
    make("rq2_misses", (), lambda: run_tables.retrieval_misses_table(misses),
         unless="" if misses and all(m["confirmed_reason"] for m in misses)
         else "retrieval_misses is not there or not confirmed yet (Moussa, script 10 --misses)")
    make("rq3_systems", test, lambda: run_tables.systems_table(runs, questions, cfg), no_runs)
    make("rq3_splits", test, lambda: run_tables.splits_table(runs, questions, cfg), no_runs)
    make("rq3_ablations", test, lambda: run_tables.ablations_table(runs, questions, cfg), no_runs)
    make("rq3_safety", test, lambda: run_tables.safety_table(runs, questions, cfg), no_runs)

    cons, unans = load_runs(cfg, "consistency"), load_runs(cfg, "unanswerable")
    make("rq3_consistency_unanswerable", ("consistency", "unanswerable"),
         lambda: run_tables.robustness_table(
             cons, read_jsonl(path("consistency")), unans, read_jsonl(path("unanswerable")), cfg),
         "" if cons or unans else no_runs or "no consistency or unanswerable run yet (script 11)")

    rated = path("ratings").exists()
    hidden_key = rated and not path("ratings_key").exists()
    make("rq3_traceability", test,
         lambda: run_tables.traceability_table(
             runs, questions, _csv("rules"),
             traceability.summarize(_csv("ratings"), _csv("ratings_key")) if rated else None, cfg),
         no_runs or ("the ratings need ratings_key: mount Drive" if hidden_key else ""))

    why = no_runs
    if not why and cfg["primary_seed"] not in runs.get("ours", {}):
        why = "no run file of ours yet (script 11)"
    if not why and not any(q["gold_edge_ids"] for q in questions):
        why = "the questions have no gold_edge_ids yet (foodkg.eval.gold)"
    make("error_breakdown", test, lambda: run_tables.errors_breakdown_table(
        runs, questions, dish_linker(), cfg), why)

    def extraction():
        from foodkg.extraction.quality import summarize

        return run_tables.extraction_table(summarize(pd.read_csv(path("triples_labeled"))))

    make("extraction_quality", ("triples_labeled",), extraction)
    make("graph_stats", ("graph_stats",), lambda: run_tables.graph_table(_json("graph_stats")))
    for s in skipped:
        print(f"skipped {s}")


if __name__ == "__main__":
    main()
