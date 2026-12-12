"""Report tables made from the run files (RQ2, RQ3, safety, traceability) and the graph's own
statistics. Same rules as ``foodkg.eval.tables`` (RQ1), whose ``Table`` they return.

    runs = {"ours": {0: [...], 1: [...]}, "text_rag": {0: [...]}}    # system -> seed -> lines

While ``m2_stand_in`` is set (configs/eval.yaml), the systems that ran without M2's stage 2 are
marked with a dagger and a footnote in every table; ``check_stand_in`` compares the setting
with the facts in the run files.

A system whose run file is not there yet keeps its row, filled with ``pending``, so a table is
never silently short. Systems are compared with ``ours`` seed 0 (configs/eval.yaml).

Owner: Member 4. Script: scripts/12_make_tables.py.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from foodkg import verdict
from foodkg.config import load_config
from foodkg.eval import errors, score, stats, traceability
from foodkg.eval.bootstrap import ci
from foodkg.eval.tables import NONE, PENDING, Table, mean_sd, num
from foodkg.systems.graph_rag import SPECS, ranker_of

Runs = Mapping[str, Mapping[int, Sequence[Mapping]]]

SYSTEM_NAMES = {
    "llm_only": "LLM only",
    "text_rag": "Text RAG",
    "graph_rag_untrained": "Graph RAG, untrained retriever",
    "ours": "Ours (M1 + M2)",
    "ours_before_repair": "Ours, graph before repair",
    "ours_m2_stage1_only": "Ours, M2 stage 1 only",
    "ours_predicted_levels": "Ours, M1's predicted levels",
    "oracle_gold_paths": "Oracle (gold paths given)",
}
SPLIT_NAMES = {"level": "Level", "allergen": "Allergen", "suitability": "Suitability",
               "two_constraint": "Two-constraint", "english": "English", "arabic": "Arabic"}
VARIANT_NAMES = {"bm25": "Keywords (BM25)", "untrained": "Untrained encoder",
                 "stage1": "M2 stage 1", "stage2": "M2 stage 1 + 2"}
_CFG = load_config("eval")
BOOTSTRAP_NOTE = (f"{_CFG['ci_level']:.0%} CI: {_CFG['bootstrap_resamples']:,} bootstrap "
                  "resamples of the questions.")


STAND_IN_NOTES = {
    "untrained": "† Stand-in, not a result of M2: the final M2 checkpoints were not ready, so the "
                 "untrained encoder ranks the paths. \"Ours\" is then the same system as graph RAG "
                 "with the untrained retriever: equal numbers say nothing about M2.",
    "stage1": "† Stand-in: M2 stage 2 (the fusion with M1's embeddings) was not ready, so M2 "
              "stage 1 ranks the paths.",
}


def _stands_in(system: str, cfg: Mapping) -> bool:
    return system in SPECS and ranker_of(system, cfg.get("m2_stand_in")) != SPECS[system].ranker


def _name(system: str, cfg: Mapping) -> str:
    return SYSTEM_NAMES[system] + (" †" if _stands_in(system, cfg) else "")


def _stand_in_note(cfg: Mapping) -> list[str]:
    return [STAND_IN_NOTES[cfg["m2_stand_in"]]] if cfg.get("m2_stand_in") else []


def check_stand_in(runs: Runs, cfg: Mapping) -> None:
    """Refuse tables that would name the wrong ranker: ours has the same facts as the untrained
    system on every question exactly when the untrained stand-in is set."""
    seed = cfg["primary_seed"]
    ours, untrained = (runs.get(s, {}).get(seed) for s in ("ours", "graph_rag_untrained"))
    if ours is None or untrained is None:
        return
    facts = [{x["qid"]: [f["edge_ids"] for f in x["facts"]] for x in r} for r in (ours, untrained)]
    if (facts[0] == facts[1]) != (cfg.get("m2_stand_in") == "untrained"):
        raise ValueError(
            f"m2_stand_in is {cfg.get('m2_stand_in')!r}, but the facts of ours and of "
            f"graph_rag_untrained are {'the same' if facts[0] == facts[1] else 'different'}: "
            "run ours and its ablations again with the setting of configs/eval.yaml")


def with_ci(values: Sequence[float]) -> str:
    """``0.540 [0.470, 0.610]``."""
    if not values:
        return NONE
    low, high = ci(values)
    return f"{num(sum(values) / len(values))} [{num(low)}, {num(high)}]"


def _p(p: float) -> str:
    return "< 0.001" if p < 0.001 else num(p)


def _correct(rows: Sequence[Mapping]) -> list[int]:
    return [int(r["correct"]) for r in rows]


def _scored(runs: Runs, system: str, seed: int, questions: Sequence[dict]) -> list[dict] | None:
    lines = runs.get(system, {}).get(seed)
    return None if lines is None else score.scored(lines, questions)


# --------------------------------------------------------------------------- RQ3


def _comparison(runs: Runs, questions: Sequence[dict], systems: Sequence[str], cfg: Mapping
                ) -> list[list[str]]:
    """System, seed, accuracy with CI, parse rate, McNemar's test against ours."""
    seed = cfg["primary_seed"]
    ours = _scored(runs, "ours", seed, questions)
    rows = []
    for s in systems:
        mine = _scored(runs, s, seed, questions)
        if mine is None:
            rows.append([_name(s, cfg), str(seed), *[PENDING] * 5])
            continue
        cells = [_name(s, cfg), str(seed), with_ci(_correct(mine)), num(score.parse_rate(mine))]
        if s == "ours":
            cells += [NONE] * 3
        elif ours is None:
            cells += [PENDING] * 3
        else:
            t = stats.mcnemar(_correct(ours), _correct(mine))
            cells += [str(t["only_ours"]), str(t["only_other"]), _p(t["p"])]
        rows.append(cells)
    return rows


_COMPARISON = ("System", "Seed", "Accuracy [95% CI]", "Answers parsed", "Only ours right",
               "Only this one right", "McNemar p")


def systems_table(runs: Runs, questions: Sequence[dict], cfg: Mapping) -> Table:
    """RQ3: the four systems on test set 1, and ours over its seeds."""
    rows = _comparison(runs, questions, cfg["systems"], cfg)
    # the untrained stand-in has no seeds: one run, no mean
    seeds = [] if cfg.get("m2_stand_in") == "untrained" else cfg["seeds"]
    have = [s for s in seeds if s in runs.get("ours", {})]
    for s in seeds:
        if s != cfg["primary_seed"]:
            mine = _scored(runs, "ours", s, questions)
            rows.append([_name("ours", cfg), str(s), *([PENDING] * 5 if mine is None else [
                with_ci(_correct(mine)), num(score.parse_rate(mine)), NONE, NONE, NONE])])
    if seeds:
        mark = " †" if _stands_in("ours", cfg) else ""
        rows.append([
            f"Ours, mean ± SD over seeds{mark}", ", ".join(map(str, seeds)),
            mean_sd([score.accuracy(_scored(runs, "ours", s, questions)) for s in have])
            if have == list(seeds) else PENDING, NONE, NONE, NONE, NONE])
    return Table(
        "rq3_systems", "RQ3: the four systems on the test questions", _COMPARISON, rows,
        [f"{len(questions)} questions. An answer that did not parse counts as wrong.",
         BOOTSTRAP_NOTE,
         f"McNemar's exact test against ours, seed {cfg['primary_seed']}; it uses only the "
         "questions one of the two systems got right and the other did not.",
         *_stand_in_note(cfg)])


def splits_table(runs: Runs, questions: Sequence[dict], cfg: Mapping) -> Table:
    """RQ3: accuracy per question type and language, every system and ablation."""
    rows = []
    for s in [*cfg["systems"], *cfg["ablations"], cfg["oracle"]]:
        mine = _scored(runs, s, cfg["primary_seed"], questions)
        rows.append([_name(s, cfg), *(
            PENDING if mine is None else with_ci(_correct(score.subset(mine, x)))
            for x in score.SPLITS)])
    sizes = Counter(q["type"] for q in questions) + Counter(
        {"en": "english", "ar": "arabic"}[q["lang"]] for q in questions)
    return Table(
        "rq3_splits", "RQ3: accuracy by question type and language",
        ["System", *(f"{SPLIT_NAMES[x]} (n = {sizes[x]})" for x in score.SPLITS)], rows,
        [f"Seed {cfg['primary_seed']}. {BOOTSTRAP_NOTE}",
         "A two-constraint answer is right only when both parts are right.",
         *_stand_in_note(cfg)])


def ablations_table(runs: Runs, questions: Sequence[dict], cfg: Mapping) -> Table:
    """The ablations and the oracle next to ours; accuracy also on the questions that have a
    gold path, the only ones the oracle gets facts for."""
    systems = ["ours", *cfg["ablations"], cfg["oracle"]]
    rows = _comparison(runs, questions, systems, cfg)
    gold = [q for q in questions if q["gold_edge_ids"]]
    ids = {q["qid"] for q in gold}
    for s, row in zip(systems, rows, strict=True):
        mine = _scored(runs, s, cfg["primary_seed"], questions)
        row.insert(3, PENDING if mine is None or not gold
                   else with_ci(_correct([r for r in mine if r["qid"] in ids])))
    columns = list(_COMPARISON)
    columns.insert(3, f"Accuracy, questions with gold paths (n = {len(gold)})")
    return Table(
        "rq3_ablations", "What each part adds: ablations and the oracle", columns, rows,
        [BOOTSTRAP_NOTE, "McNemar's exact test against ours with the same seed.",
         "The oracle gets the facts that decide the reference. A reference of \"does not "
         "contain\" or \"I don't know\" has no such fact, so the oracle gets an empty list there "
         "and its accuracy on all questions is not an upper bound; on the questions with gold "
         "paths it is.", *_stand_in_note(cfg)])


def safety_table(runs: Runs, questions: Sequence[dict], cfg: Mapping) -> Table:
    rows, sizes = [], set()
    for s in cfg["systems"]:
        mine = _scored(runs, s, cfg["primary_seed"], questions)
        if mine is None:
            rows.append([_name(s, cfg), *[PENDING] * 5])
            continue
        x = score.safety(mine)
        sizes.add((len(x["unsafe_flags"]), x["n"]))
        rows.append([_name(s, cfg), with_ci(x["unsafe_flags"]),
                     *(str(x["split"][c]) for c in score.SAFETY)])
    notes = [f"Seed {cfg['primary_seed']}. {BOOTSTRAP_NOTE}",
             "Unsafe: the dish contains the allergen and the answer is \"does not contain\". "
             "Cautious: \"may contain\". Other wrong: a false alarm, \"I don't know\" or an "
             "unreadable answer.", *_stand_in_note(cfg)]
    for contains, n in sorted(sizes):
        notes.insert(0, f"{n} allergen references (allergen questions and the allergen part of "
                        f"the two-constraint ones); {contains} are \"contains\".")
    return Table("rq3_safety", "Safety: allergen answers",
                 ["System", "Unsafe-answer rate [95% CI]", "Correct", "Cautious", "Unsafe",
                  "Other wrong"], rows, notes)


def robustness_table(consistency_runs: Runs, rewordings: Sequence[dict],
                     unanswerable_runs: Runs, unanswerable: Sequence[dict],
                     cfg: Mapping) -> Table:
    """Consistency over 3 rewordings, and "I don't know" on the unanswerable questions."""
    seed, rows = cfg["primary_seed"], []
    for s in cfg["systems"]:
        c, u = consistency_runs.get(s, {}).get(seed), unanswerable_runs.get(s, {}).get(seed)
        rows.append([
            _name(s, cfg),
            PENDING if c is None else with_ci(score.consistency(c, rewordings)),
            PENDING if u is None else with_ci(score.unanswerable(u, unanswerable))])
    bases = len({r["base_qid"] for r in rewordings})
    return Table(
        "rq3_consistency_unanswerable", "Consistency and unanswerable questions",
        ["System", f"Same verdict on 3 rewordings (n = {bases})",
         f"\"I don't know\" when unanswerable (n = {len(unanswerable)})"], rows,
        [f"Seed {seed}. {BOOTSTRAP_NOTE}",
         "Consistent does not mean right: the three verdicts only have to be the same.",
         *_stand_in_note(cfg)])


def traceability_table(runs: Runs, questions: Sequence[dict], rules: Sequence[Mapping],
                       human: Mapping | None, cfg: Mapping) -> Table:
    """Automatic check on every answer; human ratings of the blinded sample (None: pending)."""
    by_qid = {q["qid"]: q for q in questions}
    rows = []
    for s in cfg["systems"]:
        lines = runs.get(s, {}).get(cfg["primary_seed"])
        if s == "llm_only":
            auto = [NONE, NONE]                         # it has no facts to cite
        elif lines is None:
            auto = [PENDING, PENDING]
        else:
            checks = [traceability.check(x, by_qid[x["qid"]], rules) for x in lines]
            derived = [int(c["supported"]) for c in checks if c["supported"] is not None]
            auto = [with_ci([int(c["numbers_ok"]) for c in checks]), with_ci(derived)]
        if human is None:
            rated = [PENDING] * 4
        else:
            r = human["by_system"][s]
            rated = [str(r["n"]), *(num(r[v] / r["n"]) for v in traceability.SUPPORTED)]
        rows.append([_name(s, cfg), *auto, *rated])
    notes = [
        f"Seed {cfg['primary_seed']}. {BOOTSTRAP_NOTE}",
        "Verdict follows: foodkg.verdict applied to the cited facts alone gives the stated "
        "verdict. It does not say the verdict is right.",
        f"{NONE}: LLM only has no facts; text RAG cites free text, judged by people only.",
        *_stand_in_note(cfg)]
    if human is not None and human["double"]["n"]:
        d = human["double"]
        notes.append(f"{d['n']} answers were rated twice: agreement {num(d['agree'])}, "
                     f"Cohen's kappa {num(d['kappa'])}.")
    return Table("rq3_traceability", "Traceability: do the cited facts support the answer?",
                 ["System", "Cited numbers exist", "Verdict follows from the cited facts",
                  "Answers rated", "Supported: yes", "Supported: partly", "Supported: no"],
                 rows, notes)


def errors_breakdown_table(runs: Runs, questions: Sequence[dict], link_dish, cfg: Mapping
                           ) -> Table:
    seed = cfg["primary_seed"]
    run = runs["ours"][seed]
    rows = score.scored(run, questions)
    oracle = _scored(runs, cfg["oracle"], seed, questions) or []
    wrong = errors.breakdown(run, rows, questions, link_dish, oracle)
    by_cause = defaultdict(list)
    for w in wrong:
        by_cause[w["cause"]].append(w)
    out = []
    for c in errors.CAUSES:
        ws = by_cause[c]
        types = Counter(w["type"] for w in ws)
        out.append([
            c, str(len(ws)), num(len(ws) / len(wrong)) if wrong else NONE,
            *(str(types[t]) for t in verdict.QUESTION_TYPES),
            str(sum(bool(w["oracle_correct"]) for w in ws)) if oracle else PENDING])
    return Table(
        "error_breakdown", "Why ours is wrong: one cause per wrong answer",
        ["Cause", "Wrong answers", "Share", *(SPLIT_NAMES[t] for t in verdict.QUESTION_TYPES),
         "Oracle gets it right"], out,
        [f"{len(wrong)} wrong answers of {len(rows)} (ours, seed {seed}). The first cause that "
         "applies counts, in the order of the rows.",
         "Reference errors are found by people and fixed before scoring "
         "(data/test/README.md), so none is counted here automatically.",
         *(n.replace("† Stand-in", "Ours is a stand-in") for n in _stand_in_note(cfg))])


# --------------------------------------------------------------------------- RQ2


def retrieval_table(retrieval: Mapping[str, Mapping[int, Sequence[Mapping]]], k: int) -> Table:
    """Recall@k per ranker: the share of questions whose gold paths are all in the top k."""
    rows, sizes = [], set()
    for variant, name in VARIANT_NAMES.items():
        seeds = retrieval.get(variant, {})
        if not seeds:
            rows.append([name, NONE, PENDING, PENDING])
            continue
        shares, first = [], None
        for s in sorted(seeds):
            hits = []
            for x in seeds[s]:
                if x["gold_paths"]:
                    top = {tuple(r["edge_ids"]) for r in x["ranked"][:k]}
                    hits.append(int(all(tuple(g) in top for g in x["gold_paths"])))
            sizes.add((len(hits), len(seeds[s])))
            shares.append(sum(hits) / len(hits))
            first = hits if first is None else first
        rows.append([name, ", ".join(map(str, sorted(seeds))), mean_sd(shares), with_ci(first)])
    if len(sizes) > 1:
        raise ValueError(f"the retrieval runs cover different questions: {sorted(sizes)}")
    notes = [f"A hit needs every gold path of the question in the top {k}.",
             f"Mean ± SD over the seeds; the CI is for the first seed. {BOOTSTRAP_NOTE}"]
    for n, total in sizes:
        notes.insert(0, f"{n} of {total} questions have a gold path; the others are left out.")
    return Table("rq2_retrieval", f"RQ2: Recall@{k} of the retrievers",
                 ["Retriever", "Seeds", f"Recall@{k}", f"Recall@{k}, first seed [95% CI]"],
                 rows, notes)


def _split_of(q: Mapping, x: str) -> bool:
    return q["type"] == x or {"en": "english", "ar": "arabic"}[q["lang"]] == x


def retrieval_splits_table(retrieval: Mapping[str, Mapping[int, Sequence[Mapping]]],
                           questions: Sequence[dict], k: int) -> Table:
    """RQ2 (S16): Recall@k of each retriever by question type and language, mean ± SD over
    its seeds; questions without a gold path are left out."""
    by_qid = {q["qid"]: q for q in questions}
    rows, sizes = [], Counter()
    for variant, name in VARIANT_NAMES.items():
        seeds = retrieval.get(variant, {})
        if not seeds:
            rows.append([name, NONE, *(PENDING for _ in score.SPLITS)])
            continue
        cells = []
        for x in score.SPLITS:
            shares = []
            for s in sorted(seeds):
                hits = [int(all(tuple(g) in {tuple(r["edge_ids"]) for r in line["ranked"][:k]}
                                for g in line["gold_paths"]))
                        for line in seeds[s]
                        if line["gold_paths"] and _split_of(by_qid[line["qid"]], x)]
                shares.append(sum(hits) / len(hits) if hits else None)
                sizes[x] = len(hits)
            cells.append(mean_sd(shares))
        rows.append([name, ", ".join(map(str, sorted(seeds))), *cells])
    return Table(
        "rq2_splits", f"RQ2: Recall@{k} by question type and language",
        ["Retriever", "Seeds", *(SPLIT_NAMES[x] for x in score.SPLITS)], rows,
        ["Questions with a gold path: "
         + ", ".join(f"{SPLIT_NAMES[x]} {sizes[x]}" for x in score.SPLITS) + ".",
         f"A hit needs every gold path of the question in the top {k}. Mean ± SD over the seeds."])


# The reasons of retrieval_misses (Member 3's foodkg.m2.metrics.CONFIRMED_REASONS, S16).
MISS_REASONS = ("linking failed", "gold not among the candidates", "ranked 6-20",
                "ranked below 20", "graph lacks the fact")


def retrieval_misses_table(misses: Sequence[Mapping]) -> Table:
    """RQ2 (S16): why the sampled misses of M2 missed, by the reason a person confirmed."""
    bad = [m["qid"] for m in misses if m["confirmed_reason"] not in MISS_REASONS]
    if bad:
        raise ValueError(f"retrieval_misses: no valid confirmed_reason for {bad}")
    variants = [v for v in ("stage1", "stage2") if any(m["variant"] == v for m in misses)]
    count = Counter((m["variant"], m["confirmed_reason"]) for m in misses)
    rows = [[r, *(str(count[(v, r)]) for v in variants), str(sum(count[(v, r)] for v in variants))]
            for r in MISS_REASONS]
    seeds = sorted({str(m["seed"]) for m in misses})
    return Table(
        "rq2_misses", "RQ2: why M2 missed, on a sample of its misses",
        ["Reason", *(VARIANT_NAMES[v] for v in variants), "All"], rows,
        [f"{len(misses)} misses of the test questions (seed {', '.join(seeds)}), picked at "
         "random and shared between the variants; the reason is the first that applies, "
         "checked by a person."])


# --------------------------------------------------------------------------- the graph


def extraction_table(summary: Mapping) -> Table:
    """``foodkg.extraction.quality.summarize(triples_labeled)`` (Member 1) as a table."""
    rows = [["Labeled triples", str(summary["n"])], ["Precision", num(summary["precision"])]]
    for split, name in (("train", "training dishes"), ("test", "test dishes")):
        part = summary["by_split"][split]
        rows.append([f"Precision, {name} (n = {part['n']})", num(part["precision"])])
    rows += [[f"Wrong: {e.replace('_', ' ')}", str(n)]
             for e, n in summary["by_error_type"].items()]
    notes = ["Random LLM-extracted triples, labeled by hand against the recipe text."]
    if double := summary.get("double"):
        notes.append(f"{double['n']} triples were labeled by a second member, blind: agreement "
                     f"{num(double['agree'])}, Cohen's kappa {num(double['kappa'])}.")
    return Table("extraction_quality", "Extraction quality: Arab contains triples",
                 ["Measure", "Value"], rows, notes)


def graph_table(graph_stats: Mapping) -> Table:
    """``graph_stats.json`` (Member 1, script 04) as a table."""
    rows = [["Nodes", t, "", "", str(n)] for t, n in graph_stats["nodes"].items()]
    rows.append(["Nodes", "all", "", "", str(sum(graph_stats["nodes"].values()))])
    total = 0
    for relation, sources in graph_stats["edges"].items():
        for source, statuses in sources.items():
            for status, n in statuses.items():
                rows.append(["Edges", relation, source, status, str(n)])
                total += n
    rows.append(["Edges", "all", "", "", str(total)])
    return Table("graph_stats", "The knowledge graph (graph v0)",
                 ["Part", "Type", "Source", "Status", "Count"], rows,
                 [f"Ingredient mentions without a USDA link: {graph_stats['unlinked_mentions']}.",
                  "Arab dishes without any ingredient: "
                  f"{len(graph_stats['arab_dishes_without_contains'])}."])
