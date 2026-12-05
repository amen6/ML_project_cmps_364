"""07: Score every LLM-extracted triple out-of-fold, repair the graph, add may_contain edges, write
    level predictions.

Owner: Member 2. Logic: src/foodkg/m1/repair.py (and folds.py, train.py).

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    edges (load_graph("v0")), node_features, split, fndds_dishes, usda_links
    m1_cv_dir (the 5 rgcn folds of --seed, from 06 --mode cv: triple_scores, corruptions, models)
    m1_model (main R-GCN, --seed)
    triples_labeled (when Member 1's file exists; for reporting only, never tuning: rule 11)
    configs/m1.yaml (repair_threshold is written here; may_contain_top_k, may_contain_min_prob)
Outputs:
    m1_triple_scores       one score per extracted triple, from the model that did NOT train on it
                           (written by 06 --mode cv; checked here: every extracted triple scored)
    edges_repaired         all rows of edges (columns as edges) + status=removed for triples
                           below the threshold + M1's replacement contains and may_contain rows
                           (source m1, status predicted)
    m1_level_predictions   predicted levels for every Arab dish (main model seed 0: all 101;
                           CV folds: the 71 training dishes, each from the fold that hid it):
                           written by 06; checked here
    configs/m1.yaml        repair_threshold = the tau chosen on the corruptions (commit it)
    m1_errors_json         (when triples_labeled exists) eval "repair_triples_labeled": caught
                           (wrong triples removed), false_alarms (correct ones removed), and the
                           removed wrong triples with M1's replacements, printed for Member 1 to
                           mark right / wrong (fixed = the right ones; rule 12)
Notes:
  * Scores cover every LLM-extracted contains triple (training AND test dishes), each from the
    fold that did not train on it (docs/LEAKAGE.md rule 7). FNDDS triples are not scored.
  * Threshold = the one that maximizes F1 on injected corruptions (never on triples_labeled).
  * Repair never deletes a row: it sets status to removed.
  * Replacements are scored by the same fold model as the removed triple; may_contain by the
    main model (seed 0).

Run from the repository root (after 06 --mode main and the 5 x 06 --mode cv, same seed):
    python scripts/07_detect_repair.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse
import json

import pandas as pd
import torch

from foodkg import schema
from foodkg.config import CONFIG_DIR, load_config, path
from foodkg.graph import to_pyg
from foodkg.m1 import folds, repair, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--graph", default="v0", help="graph version for load_graph")
    args = parser.parse_args()
    train.set_seeds(args.seed)

    from foodkg.graph.io import load_graph  # Member 1's loader (PR #89)

    cfg = load_config("m1")
    k, split_seed = int(cfg["cv_folds"]), int(cfg["split_seed"])
    graph = load_graph(args.graph)  # live rows: what 06 trained and scored on
    all_edges = load_graph(args.graph, drop_removed=False).edges  # every row, for the output
    feats = torch.load(path("node_features"), weights_only=False)
    split = json.loads(path("split").read_text(encoding="utf-8"))
    fndds = None
    if path("fndds_dishes").exists():
        fndds = pd.read_parquet(path("fndds_dishes"), columns=["food_code", "split"])

    cv_dir = lambda f: path("m1_cv_dir", fold=f)  # noqa: E731
    col = folds.collect(cv_dir, "rgcn", args.seed, k)
    if col is None:
        raise SystemExit(f"run 06 --model rgcn --mode cv --fold 0..{k - 1} "
                         f"--seed {args.seed} first")
    ts, cor = col["triple_scores"], col["corruptions"]
    extracted = set(folds.extracted_triples(graph.edges)["edge_id"])
    missing = extracted - set(ts["edge_id"])
    print(f"out-of-fold scores: {len(ts)} triples ({len(missing)} extracted triples unscored); "
          f"{len(cor)} corruptions {cor['kind'].value_counts().to_dict()}")
    if missing:
        raise SystemExit(f"{len(missing)} extracted triples have no out-of-fold score: re-run CV")

    scores = pd.concat([ts["score"], cor["score"]]).to_numpy()
    wrong = [0] * len(ts) + [1] * len(cor)
    tau, f1 = repair.best_threshold(scores, wrong)
    repair.set_yaml_value(CONFIG_DIR / "m1.yaml", "repair_threshold", f"{tau:.6f}")
    print(f"threshold tau = {tau:.6f} (F1 {f1:.3f} on the corruptions); written to m1.yaml")

    tf = folds.triple_folds(graph.edges, k, split_seed)
    lf = folds.level_folds(split["train"], k, split_seed)
    in_dim = feats["x"].shape[1] + feats["usda"].shape[1]
    scorers = {}

    def fold_score(fold, dish, ings):
        if fold not in scorers:
            hide = {e for e, f in tf.items() if f == fold}
            m1 = to_pyg.build(graph, feats, split, fndds, cfg, hide_edges=hide,
                              hide_label_dishes={d for d, f in lf.items() if f == fold})
            net = train.load_best(folds.run_dir(cv_dir, fold, "rgcn", args.seed) / "model.pt",
                                  in_dim)
            scorers[fold] = train.pair_scorer(net, m1)
        return scorers[fold](dish, ings)

    main_m1 = to_pyg.build(graph, feats, split, fndds, cfg)
    usda_links = pd.read_csv(path("usda_links"), dtype=str, keep_default_na=False)
    cands = repair.link_candidates(usda_links, split)
    edges, removed, replaced = repair.repair(all_edges, ts, tau, cands, fold_score,
                                             set(main_m1.index))
    print(f"removed: {len(removed)} triples; replaced: {len(replaced)}")

    main_net = train.load_best(path("m1_model", seed=args.seed), in_dim)
    dishes = [schema.dish_id(s) for s in sorted(split["train"] + split["test"])]
    dishes = [d for d in dishes if d in main_m1.index]
    with_repl = pd.concat([edges, replaced], ignore_index=True)
    mc = repair.may_contain(with_repl, dishes, split, train.pair_scorer(main_net, main_m1),
                            int(cfg["may_contain_top_k"]), float(cfg["may_contain_min_prob"]))
    print(f"may_contain: {len(mc)} edges")

    out = pd.concat([edges, replaced, mc], ignore_index=True)[list(schema.EDGE_COLUMNS)]
    problems = [(r["edge_id"], p) for r in pd.concat([replaced, mc]).to_dict("records")
                for p in schema.validate_edge(r)]
    if problems:
        raise SystemExit(f"new edges fail validate_edge, e.g. {problems[:3]}")
    if out["edge_id"].duplicated().any():
        dup = out.loc[out["edge_id"].duplicated(), "edge_id"].tolist()[:5]
        raise SystemExit(f"duplicated edge ids: {dup}")
    file = path("edges_repaired", mkdir=True)
    out.to_csv(file, index=False, encoding="utf-8")
    print(f"wrote {file}: {len(out)} rows ({len(all_edges)} from edges, {len(replaced)} "
          f"replacements, {len(mc)} may_contain; {int((out['status'] == 'removed').sum())} "
          "removed)")

    labeled = path("triples_labeled")
    if labeled.exists():
        tl = pd.read_csv(labeled, dtype=str, keep_default_na=False)
        counts = repair.real_error_counts(tl, removed, replaced)
        entry = {"model": "rgcn", "seed": args.seed, "eval": "repair_triples_labeled",
                 "threshold": tau, **counts}
        train.upsert_json(path("m1_errors_json"), entry, ("model", "seed", "eval"))
        print(f"triples_labeled: caught {counts['caught']} of {counts['n_wrong']} wrong; "
              f"false alarms {counts['false_alarms']} of {counts['n_correct']} correct")
        print("removed wrong triples and M1's replacements (send to Member 1 to mark):")
        for r in counts["removed_wrong"]:
            print(f"  {r['edge_id']}  {r['dish']}  {r['tail']} -> {r['replacement']}  "
                  f"| {r['evidence']}")
    else:
        print(f"{labeled} not there yet: caught / false alarms come when Member 1's labels land")

    preds = path("m1_level_predictions")
    if preds.exists():
        print(f"{preds}: {pd.read_csv(preds)['model'].value_counts().to_dict()}")
    else:
        print(f"WARNING: {preds} is missing: run 06 --mode main --seed 0")


if __name__ == "__main__":
    main()
