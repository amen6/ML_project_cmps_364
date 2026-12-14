"""15: v2 (D65): validation set, choice of v2's switches on it, runs, and the test-set-2 tables.

Owner: Member 1. Logic: foodkg.systems.v2, foodkg.eval.valset. In order, in Colab (Drive):

    python scripts/15_v2.py --make-val            # data/val/questions.jsonl (training dishes)
    python scripts/15_v2.py --choose              # 16 configurations on validation only
    python scripts/15_v2.py --run test2 --run test # the chosen v2, M2 seeds 0-2
    python scripts/15_v2.py --compare val --compare test2 --compare test  # rule readers (D67)
    python scripts/15_v2.py --tables              # results/tables/test2_*.md, v2_test1*.md

The choice (results/v2/choice.json) is made on validation and frozen before any test run;
``--run`` refuses to start without it. The v1 systems on test set 2 come from script 11
(--test-set test2).
"""

import argparse
import itertools
import json
import random

import numpy as np
import pandas as pd

from foodkg import verdict
from foodkg.config import REPO_ROOT, load_config, path
from foodkg.data import arab
from foodkg.eval import bootstrap, score, stats, valset
from foodkg.graph.io import load_graph
from foodkg.qa.retrieve import default_aliases
from foodkg.systems import rule_readers, runs, v2
from foodkg.systems.graph_rag import make_ranker

CHOICE = REPO_ROOT / "results" / "v2" / "choice.json"
TABLES = REPO_ROOT / "results" / "tables"
TEXT = dict(dtype=str, keep_default_na=False)
V1_TEST2 = [("LLM only", "llm_only"), ("Text RAG", "text_rag"),
            ("Graph RAG, untrained retriever", "graph_rag_untrained"),
            ("Ours v1 (M1 + M2)", "ours")]                 # the reader: the language model


def rules():
    return pd.read_csv(path("rules"), **TEXT).to_dict("records")


def make_val() -> None:
    graph = load_graph("v0")
    qs = valset.build(graph, rules(), pd.read_csv(path("arab_recipes"), **TEXT),
                      pd.read_csv(path("arab_dishes"), **TEXT), default_aliases(),
                      arab.split()["train"])
    out = path("val_questions", mkdir=True)
    out.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs),
                   encoding="utf-8", newline="\n")
    counts = pd.DataFrame(qs).groupby(["type", "reference_verdict"]).size()
    print(counts.to_string())
    print(f"wrote {out}: {len(qs)} questions")


def accuracy(lines, questions) -> float:
    return score.accuracy(score.scored(lines, questions))


def choose() -> None:
    questions = runs.load_questions("val")
    base = default_aliases()
    variants = v2.arabic_variants(base)
    graphs, rankers, results = {}, {}, []
    for g, r, ar, comp in itertools.product(("repaired", "v0"), ("stage2", "stage1"),
                                            (False, True), (False, True)):
        cfg = v2.Config(g, r, ar, comp)
        graphs.setdefault(g, load_graph(g))
        rankers.setdefault(r, make_ranker(r, 0))
        lines = v2.run_lines(questions, graphs[g], rankers[r], rules(),
                             variants if ar else base, cfg, system="ours_v2", seed=0)
        acc = accuracy(lines, questions)
        changes = (g != "repaired") + (r != "stage2") + ar + comp
        results.append((acc, -changes, cfg))
        print(f"{cfg.name():55s} validation accuracy {acc:.3f}")
    acc, _, best = max(results, key=lambda x: (x[0], x[1]))
    CHOICE.parent.mkdir(parents=True, exist_ok=True)
    CHOICE.write_text(json.dumps({"config": best.__dict__, "validation_accuracy": acc,
                                  "n_validation": len(questions),
                                  "all": {c.name(): a for a, _, c in results}}, indent=1)
                      + "\n", encoding="utf-8", newline="\n")
    print(f"chosen: {best.name()} ({acc:.3f}); ties go to the fewest changes from v1. "
          f"Wrote {CHOICE}")


def run(test_set: str) -> None:
    if not CHOICE.exists():
        raise SystemExit("no results/v2/choice.json: run --choose (validation) first")
    cfg = v2.Config(**json.loads(CHOICE.read_text(encoding="utf-8"))["config"])
    questions = runs.load_questions(test_set)
    graph = load_graph(cfg.graph)
    aliases = v2.arabic_variants(default_aliases()) if cfg.arabic_variants else default_aliases()
    name = runs.run_name("ours_v2", test_set)
    for seed in load_config("m2")["checkpoints"]["seeds"]:
        lines = v2.run_lines(questions, graph, make_ranker(cfg.ranker, seed), rules(), aliases,
                             cfg, system=name, seed=seed)
        out = path("run_file", system=name, seed=seed, mkdir=True)
        runs.write_run(lines, out)
        print(f"wrote {out}: {len(lines)} answers, accuracy {accuracy(lines, questions):.3f}")


RULE_SYSTEMS = [("Text RAG + rule reader, top 5", "rules_text_top5"),
                ("Graph + rule reader, untrained retriever top 5", "rules_graph_untrained_top5"),
                ("Graph + rule reader, M2 top 5", "rules_graph_m2_top5"),
                ("Text RAG + rule reader, every passage of the dish", "rules_text_dish"),
                ("Graph + rule reader, every fact of the dish", "rules_graph_dish")]


def compare(test_set: str) -> None:
    """The rule-reader systems (foodkg.systems.rule_readers, D67) on one question set."""
    from foodkg.text_rag import index as text_index

    questions = runs.load_questions(test_set)
    aliases = default_aliases()
    threshold = load_config("m2")["fuzzy_threshold"]
    k = load_config("eval")["top_k"]
    idx = text_index.load()
    by_dish: dict[str, list[dict]] = {}
    for p in idx.passages:
        if p.get("dish"):
            by_dish.setdefault(p["dish"], []).append(p)
    readers = {
        "rules_text_top5": lambda q, e: idx.search(q["question"], k),
        "rules_text_dish": lambda q, e: by_dish.get(e.get("dish") or "", []),
    }
    for system, find in readers.items():
        name = runs.run_name(system, test_set)
        lines = rule_readers.text_lines(questions, find, aliases, rules(), system=name,
                                        fuzzy_threshold=threshold)
        _write(name, lines, questions)
    graph = load_graph("v0")
    for system, cfg, ranker in (
            ("rules_graph_untrained_top5", v2.Config("v0", "untrained"), "untrained"),
            ("rules_graph_m2_top5", v2.Config("v0", "stage2"), "stage2"),
            ("rules_graph_dish", v2.Config("v0", "stage2", ranked=False), "stage2")):
        name = runs.run_name(system, test_set)
        lines = v2.run_lines(questions, graph, make_ranker(ranker, 0), rules(), aliases, cfg,
                             system=name, seed=0, k=k)
        _write(name, lines, questions)


def _write(name: str, lines, questions) -> None:
    out = path("run_file", system=name, seed=0, mkdir=True)
    runs.write_run(lines, out)
    print(f"wrote {out}: {len(lines)} answers, accuracy {accuracy(lines, questions):.3f}")


def _table(name: str, title: str, rows: list[list[str]], header: list[str],
           notes: list[str]) -> None:
    pd.DataFrame(rows, columns=header).to_csv(TABLES / f"{name}.csv", index=False)
    md = [f"# {title}", "", "| " + " | ".join(header) + " |",
          "| " + " | ".join("---" for _ in header) + " |"]
    md += ["| " + " | ".join(r) + " |" for r in rows] + [""] + [f"- {n}" for n in notes]
    (TABLES / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {TABLES / name}.md ({len(rows)} rows)")


def _ci(rows) -> str:
    vals = [float(r["correct"]) for r in rows]
    lo, hi = bootstrap.ci(vals)
    return f"{np.mean(vals):.3f} [{lo:.3f}, {hi:.3f}]"


def _by_type(rows) -> list[str]:
    return [f"{score.accuracy([r for r in rows if r['type'] == t]):.3f}"
            for t in verdict.QUESTION_TYPES]


def _p(m: dict) -> str:
    return "< 0.001" if m["p"] < 0.001 else f"{m['p']:.3f}"


def tables() -> None:
    """Two blocks per test set, McNemar only within a block: the language model reads the facts
    (reference: ours v1), or the rule table reads them (reference: ours v2)."""
    seeds = load_config("m2")["checkpoints"]["seeds"]
    for test_set, label, name in (("test2", "test set 2", "test2_systems"),
                                  ("test", "test set 1", "v2_test1")):
        qs = runs.load_questions(test_set)

        def scored(system: str, seed: int = 0, test_set=test_set, qs=qs):
            f = path("run_file", system=runs.run_name(system, test_set), seed=seed)
            return score.scored(runs.read_jsonl(f), qs)

        v1 = scored("ours")
        v2_rows = {s: scored("ours_v2", s) for s in seeds}
        out, by_type = [], []
        for block, ref, members in (
                ("language model (Qwen)", v1, V1_TEST2[:-1]),
                ("rule table", v2_rows[seeds[0]], RULE_SYSTEMS)):
            for title, system in members:
                rows = scored(system)
                m = stats.mcnemar([r["correct"] for r in ref], [r["correct"] for r in rows])
                out.append([block, title, "0", _ci(rows), str(m["only_ours"]),
                            str(m["only_other"]), _p(m)])
                if block == "rule table":
                    by_type.append([title] + _by_type(rows))
            if block.startswith("language"):
                out.append([block, "Ours v1 (M1 + M2)", "0", _ci(v1), "–", "–", "–"])
        for s in seeds:
            out.append(["rule table", "Ours v2 (M2 top 5 + complete facts)", str(s),
                        _ci(v2_rows[s]), "–", "–", "–"])
        accs = [score.accuracy(v2_rows[s]) for s in seeds]
        out.append(["rule table", "Ours v2, mean ± SD over seeds", ", ".join(map(str, seeds)),
                    f"{np.mean(accs):.3f} ± {np.std(accs):.3f}", "–", "–", "–"])
        by_type.append(["Ours v2 (M2 top 5 + complete facts)"] + _by_type(v2_rows[seeds[0]]))
        note = ("Test set 2 was made and locked before v2 and the rule-reader systems ran (D64)."
                if test_set == "test2" else "Test set 1 shaped v2: these numbers are post-hoc.")
        _table(name, f"The systems on {label}, by the reader of the facts", out,
               ["Answer step", "System", "Seed", "Accuracy [95% CI]", "Only the reference right",
                "Only this one right", "McNemar p"],
               [f"{len(qs)} questions; exact match; 95% CI: bootstrap of the questions.",
                "McNemar's exact test within a block only: against ours v1 (language-model "
                "block) and against ours v2, seed 0 (rule-table block).",
                "Rule table: the verdict the facts give under the phase-1 rules (D65, D67). Text "
                "passages are generated from the same tables in fixed sentences: a best case "
                "for text.", note])
        _table(f"{name}_by_type", f"Rule-reader systems by question type on {label} (seed 0)",
               by_type, ["System", *verdict.QUESTION_TYPES], ["Accuracy per type, seed 0."])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--make-val", action="store_true")
    parser.add_argument("--choose", action="store_true")
    parser.add_argument("--run", action="append", choices=["test", "test2", "val"], default=[])
    parser.add_argument("--compare", action="append", choices=["test", "test2", "val"],
                        default=[])
    parser.add_argument("--tables", action="store_true")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.make_val:
        make_val()
    if args.choose:
        choose()
    for test_set in args.run:
        run(test_set)
    for test_set in args.compare:
        compare(test_set)
    if args.tables:
        tables()


if __name__ == "__main__":
    main()
