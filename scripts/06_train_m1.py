"""06: Train M1 (R-GCN encoder + level head + DistMult link head) and its baselines.

Owner: Member 2. Logic: src/foodkg/graph/to_pyg.py, src/foodkg/m1/ (train.py, model.py,
baselines.py, metrics.py, folds.py).

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    nodes, edges (load_graph("v0")), node_features, split, fndds_dishes (its split column)
    configs/m1.yaml, configs/eval.yaml (single_class_on_arab_test); calc_values (--model
    calculator)
    triples_labeled (only for the AUC in m1_errors_json, when Member 1's file exists)
Outputs:
    m1_model (= m1_dir/model.pt) for --model rgcn --mode main; the baselines and the Arab-only
        run checkpoint to m1_dir/<model>_<mode>/model.pt
    m1_node_embeddings  {"node_ids", "emb"} of the main R-GCN run (per seed; M2 uses seed 0 only)
    m1_level_predictions  rows with model = main_seed0 for the 101 Arab dishes (main R-GCN run,
        seed 0); --mode cv (rgcn, seed 0) adds the cv_fold<k> rows; each keeps the other's rows
    m1_levels_json  one object per eval set: {"model", "with_fndds", "seed", "eval", "accuracy",
        "macro_f1", "n_labels", "class_counts", "most_frequent": {"accuracy", "macro_f1"}};
        a re-run replaces the object with the same model, with_fndds, seed and eval
    --mode cv --fold k (rgcn, mlp or most_frequent): m1_cv_dir/<model>_seed<seed>/ holds
        model.pt, levels.csv (cv_fold<k> rows of the fold's hidden training dishes),
        majority.json and, for rgcn, triple_scores.csv and corruptions.csv (folds.py). When all
        5 folds exist: the arab_cv entry in m1_levels_json; for rgcn seed 0 also
        m1_triple_scores (edge_id, fold, score: out of fold, rule 7) and m1_errors_json (AUC on
        corruptions, and on triples_labeled when it exists)
Notes:
  * Run the baselines FIRST (most-frequent, MLP, DistMult alone), then the R-GCN.
  * Level results on three sets (m1.yaml level_evals; docs/DECISIONS.md D8): arab_test (the 30
    LU dishes, the main result), arab_cv (5 folds over the 71 training dishes; --mode cv),
    fndds_test (the 10% FNDDS hold-out). Always reported with accuracy and
    macro-F1 next to most-frequent; sugars on arab_test is single-class: accuracy only.
  * --mode arab_only trains on the 71 Arab training dishes alone ("what FNDDS adds").
  * --mode links (rgcn or distmult; G10): hides link_holdout_fraction (20%) of the Arab contains
    edges with their reverses (split_seed), trains, and ranks each hidden ingredient among all
    ingredient nodes with the dish's other true ingredients filtered out: filtered MRR and
    Hits@10 in m1_links_json ({"model", "with_fndds", "seed", "eval": "arab_links", "mrr",
    "hits@10", "n_held_out", "n_candidates"}). Checkpoints in m1_dir/<model>_links/.
  * --mode grid (rgcn, seed 0; G8, src/foodkg/m1/grid.py): trains the 8 settings of m1.yaml
    grid (hidden x layers x lr) on the main graph, picks the best VALIDATION macro-F1 (rule 11;
    ties: first in grid order), writes hidden, layers and lr into configs/m1.yaml (commit it)
    and prints the row for docs/DECISIONS.md. Runs in m1_dir/rgcn_grid/<setting>/, the table in
    m1_dir/rgcn_grid/grid.json; --resume skips the epochs already done. Run it BEFORE main.
    --model distmult in the other modes trains the link head alone (no level results).
  * --model calculator (G13; needs calc_values, and the main seed-0 run for M1's numbers): the
    calculator_only rows of calc_values -> levels (salt from sodium) vs the LU levels of the
    same 20 test dishes; entries with eval "calculator" for calculator, rgcn (main_seed0) and
    most-frequent on exactly the same cells (cells the calculator cannot fill are left out).
  * LEAKAGE: dish levels are labels, never edges (schema.in_gnn_graph). The 30 test dishes'
    levels are hidden in EVERY run, CV included (rule 6); only metrics read them, through
    to_pyg.arab_test_labels. FNDDS weights and values are never inputs (rule 10).
  * LEAKAGE: M2 only ever gets embeddings from the main model (seed 0), never from a CV fold.
  * Checkpoint to Drive every 10 epochs; --resume continues from the last one.

Run from the repository root:
    python scripts/06_train_m1.py --mode grid --seed 0                   # G8, before main
    python scripts/06_train_m1.py --model rgcn --mode main --seed 0
    for k in 0 1 2 3 4; do python scripts/06_train_m1.py --mode cv --fold $k --seed 0; done
    python scripts/06_train_m1.py --model rgcn --mode links --seed 0     # and --model distmult
Details: scripts/README.md, src/foodkg/m1/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse
import datetime
import json

import numpy as np
import pandas as pd
import torch

from foodkg import schema
from foodkg.config import CONFIG_DIR, load_config, path
from foodkg.graph import to_pyg
from foodkg.levels import LEVELS, NUTRIENTS
from foodkg.m1 import baselines, folds, grid, train
from foodkg.m1.metrics import level_metrics, majority_classes

LEVEL_KEY = ("model", "with_fndds", "seed", "eval")


def _eval_sets(graph, split, m1, mode):
    """name -> (dish rows, true labels [n, 4])."""
    sets = {}
    rows, labels = to_pyg.arab_test_labels(graph, split, m1)
    sets["arab_test"] = (rows, labels)
    if mode != "arab_only":
        rows = m1.masks["fndds_test"].nonzero().flatten()
        if len(rows):
            sets["fndds_test"] = (rows, m1.y[rows])
    return sets


def _level_entry(model, with_fndds, seed, name, y_true, y_pred, y_mf, single):
    sc = single if name in ("arab_test", "calculator") else []
    m = level_metrics(y_true, y_pred, single_class=sc)
    mf = level_metrics(y_true, y_mf, single_class=sc)
    print(f"{name} ({model}): accuracy {m['accuracy']} | macro-F1 {m['macro_f1']}")
    print(f"  most-frequent: accuracy {mf['accuracy']} | macro-F1 {mf['macro_f1']}")
    return {"model": model, "with_fndds": with_fndds, "seed": seed, "eval": name, **m,
            "most_frequent": {"accuracy": mf["accuracy"], "macro_f1": mf["macro_f1"]}}


def _replace_rows(file, rows, drop) -> pd.DataFrame:
    """Write ``rows`` into the CSV ``file``, dropping its old rows where ``drop(df)`` is true."""
    if file.exists():
        old = pd.read_csv(file)
        rows = pd.concat([old[~drop(old)], rows], ignore_index=True)
    rows.to_csv(file, index=False)
    return rows


def _run_cv(args, cfg, single, graph, feats, split, fndds) -> None:
    """One fold: hide triple fold k and level fold k, train, score; join when all 5 exist."""
    k, fold, seed_split = int(cfg["cv_folds"]), args.fold, int(cfg["split_seed"])
    if fold is None or not 0 <= fold < k:
        raise SystemExit(f"--mode cv needs --fold 0..{k - 1}")
    if args.model == "distmult":
        raise SystemExit("--mode cv runs rgcn, mlp or most_frequent (distmult: links only)")
    tf = folds.triple_folds(graph.edges, k, seed_split)
    lf = folds.level_folds(split["train"], k, seed_split)
    hide = {e for e, f in tf.items() if f == fold}
    hide_labels = {d for d, f in lf.items() if f == fold}
    m1 = to_pyg.build(graph, feats, split, fndds, cfg, hide_edges=hide,
                      hide_label_dishes=hide_labels)
    print(f"fold {fold}: {len(hide)} of {len(tf)} extracted triples and {len(hide_labels)} of "
          f"{len(lf)} training dishes hidden")
    cv_dir = lambda f: path("m1_cv_dir", fold=f)  # noqa: E731
    out_dir = folds.run_dir(cv_dir, fold, args.model, args.seed)
    res = train.run(cfg, m1, model=args.model, seed=args.seed, out_dir=out_dir,
                    resume=args.resume, hide_edges=hide)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = train.prediction_rows(m1, res["probs"], f"cv_fold{fold}")
    rows = rows[rows["dish"].isin(hide_labels)]
    rows.to_csv(out_dir / "levels.csv", index=False)
    (out_dir / "majority.json").write_text(json.dumps(res["majority"]), encoding="utf-8")
    print(f"wrote {out_dir / 'levels.csv'}: {len(rows)} rows")

    if args.model == "rgcn":
        triples = folds.extracted_triples(graph.edges)
        triples = triples[triples["edge_id"].isin(hide)]
        scores = folds.link_scores(res["net"], m1.data, m1.index, list(triples["head"]),
                                   list(triples["tail"]))
        ts = pd.DataFrame({"edge_id": triples["edge_id"].to_numpy(), "fold": fold,
                           "score": scores})
        contains = graph.edges[graph.edges["relation"] == "contains"]
        dish_ings = contains.groupby("head")["tail"].agg(set).to_dict()
        ings = [n for n in m1.node_ids if n.startswith("ing:")]
        feat_pos = {n: i for i, n in enumerate(feats["node_ids"])}
        name_emb = feats["x"][[feat_pos[n] for n in ings]].numpy()
        cor = folds.corruptions(triples, dish_ings, ings, name_emb,
                                float(cfg["corruption_fraction"]), seed_split + fold)
        cor["fold"] = fold
        cor["score"] = folds.link_scores(res["net"], m1.data, m1.index, list(cor["dish"]),
                                         list(cor["tail"])) if len(cor) else []
        ts.to_csv(out_dir / "triple_scores.csv", index=False)
        cor.to_csv(out_dir / "corruptions.csv", index=False)
        print(f"wrote {out_dir / 'triple_scores.csv'}: {len(ts)} rows; "
              f"corruptions.csv: {len(cor)} rows {cor['kind'].value_counts().to_dict()}")

    col = folds.collect(cv_dir, args.model, args.seed, k)
    if col is None:
        print(f"fold {fold} done; the CV results are written once all {k} folds exist")
        return
    y_true, y_pred, y_mf = folds.cv_level_arrays(col, to_pyg.arab_training_labels(graph, split))
    entry = _level_entry(args.model, fndds is not None, args.seed, "arab_cv", y_true, y_pred,
                         y_mf, single)
    train.upsert_json(path("m1_levels_json"), entry, LEVEL_KEY)
    print(f"wrote {path('m1_levels_json')} (arab_cv, {len(y_true)} dishes)")
    if args.model == "rgcn" and args.seed == 0:
        ts_file = path("m1_triple_scores", mkdir=True)
        col["triple_scores"].to_csv(ts_file, index=False)
        print(f"wrote {ts_file}: {len(col['triple_scores'])} rows")
        pred_file = path("m1_level_predictions", mkdir=True)
        out = _replace_rows(pred_file, col["levels"],
                            lambda df: df["model"].astype(str).str.startswith("cv_fold"))
        print(f"wrote {pred_file}: {len(out)} rows ({len(col['levels'])} cv_fold rows)")
        labeled = path("triples_labeled")
        labeled = pd.read_csv(labeled, dtype=str) if labeled.exists() else None
        for e in folds.error_entries(col, args.seed, labeled):
            train.upsert_json(path("m1_errors_json"), e, ("model", "seed", "eval"))
            print(f"errors {e['eval']}: AUC {e['auc']} (wrong {e['n_wrong']}, "
                  f"correct {e['n_correct']})")


def _run_links(args, cfg, graph, feats, split, fndds) -> None:
    """G10: hide link_holdout_fraction of the Arab contains edges (with reverses), train, rank."""
    if args.model not in ("rgcn", "distmult"):
        raise SystemExit("--mode links runs rgcn or distmult")
    held = folds.link_holdout(graph.edges, float(cfg["link_holdout_fraction"]),
                              int(cfg["split_seed"]))
    m1 = to_pyg.build(graph, feats, split, fndds, cfg, hide_edges=held)
    out_dir = path("m1_dir", seed=args.seed) / f"{args.model}_links"
    res = train.run(cfg, m1, model=args.model, seed=args.seed, out_dir=out_dir,
                    resume=args.resume, hide_edges=held)
    r = folds.held_out_ranks(res["net"], m1, graph.edges, held)
    entry = {"model": args.model, "with_fndds": fndds is not None, "seed": args.seed,
             "eval": "arab_links", "mrr": r["mrr"], "hits@10": r["hits@10"], "n_held_out": r["n"],
             "n_candidates": sum(n.startswith("ing:") for n in m1.node_ids)}
    train.upsert_json(path("m1_links_json"), entry, LEVEL_KEY)
    print(f"links ({len(held)} held out): filtered MRR {r['mrr']:.4f}, Hits@10 "
          f"{r['hits@10']:.4f}; wrote {path('m1_links_json')}")


def _run_calculator(args, single, graph, split, m1, with_fndds) -> None:
    """G13: calculator levels of the 20 test dishes with a book recipe vs their LU levels, next
    to M1 (main_seed0 predictions) and most-frequent on exactly the same cells."""
    calc = baselines.calculator_levels(
        pd.read_csv(path("calc_values"), dtype=str, keep_default_na=False))
    tests = {schema.dish_id(s) for s in split["test"]}
    dishes = sorted(d for d in calc if d in tests)
    truth = to_pyg.dish_labels(graph, dishes, [to_pyg.TEST_LABEL_SOURCE])
    y_true = np.array([truth[d] for d in dishes], dtype=int).reshape(-1, len(NUTRIENTS))
    y_calc = np.array([calc[d] for d in dishes], dtype=int).reshape(-1, len(NUTRIENTS))
    no_value = int(((y_calc == -1) & (y_true >= 0)).sum())
    y_true[y_calc == -1] = -1  # a cell the calculator cannot fill is left out for every model
    y_mf = np.tile(majority_classes(m1.y[train.train_mask(m1)].numpy()), (len(dishes), 1))
    print(f"calculator: {len(dishes)} test dishes with a book recipe; {no_value} labeled cells "
          "without a calculator value (left out)")
    models = {"calculator": y_calc}
    pred_file = path("m1_level_predictions")
    if pred_file.exists():
        p = pd.read_csv(pred_file)
        p = p[p["model"] == "main_seed0"].set_index(["dish", "nutrient"])["predicted_level"]
        if all((d, n) in p.index for d in dishes for n in NUTRIENTS):
            models["rgcn"] = np.array([[LEVELS.index(p[(d, n)]) for n in NUTRIENTS]
                                       for d in dishes], dtype=int).reshape(-1, len(NUTRIENTS))
    if "rgcn" not in models:
        print("WARNING: no main_seed0 predictions for these dishes: run --mode main --seed 0")
    for model, y_pred in models.items():
        entry = _level_entry(model, with_fndds, args.seed, "calculator", y_true, y_pred, y_mf,
                             single)
        entry.update(n_dishes=len(dishes), cells_without_calculator_value=no_value)
        train.upsert_json(path("m1_levels_json"), entry, LEVEL_KEY)
    print(f"wrote {path('m1_levels_json')} (eval calculator: {', '.join(models)})")


def _run_grid(args, cfg, m1) -> None:
    """G8: the 8 settings on validation macro-F1; the best goes into m1.yaml."""
    if args.model != "rgcn" or args.seed != 0:
        raise SystemExit("--mode grid runs --model rgcn --seed 0 (playbook G8)")
    root = path("m1_dir", seed=args.seed) / "rgcn_grid"
    rows = grid.run_grid(
        cfg, lambda c, out: train.run(c, m1, model="rgcn", seed=args.seed, out_dir=out,
                                      resume=args.resume), root)
    best = grid.pick(rows)
    grid.write_log(root / "grid.json", rows, best, args.seed)
    grid.write_choice(CONFIG_DIR / "m1.yaml", best)
    print(f"wrote {root / 'grid.json'}: {len(rows)} settings")
    print(f"chosen {grid.setting_name(best)} (val macro-F1 {best['best_val_macro_f1']:.4f}); "
          "written to configs/m1.yaml (hidden, layers, lr): commit it")
    print("row for docs/DECISIONS.md (Later decisions):")
    print(grid.decisions_row(rows, best, datetime.date.today().isoformat()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--model", choices=["rgcn", "mlp", "distmult", "most_frequent", "calculator"],
        default="rgcn",
    )
    parser.add_argument("--mode", choices=["main", "cv", "arab_only", "links", "grid"],
                        default="main")
    parser.add_argument("--fold", type=int, default=None, help="CV fold 0-4 (with --mode cv)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--graph", default="v0", help="graph version for load_graph")
    args = parser.parse_args()
    train.set_seeds(args.seed)

    from foodkg.graph.io import load_graph  # Member 1's loader (PR #89)

    cfg = load_config("m1")
    single = load_config("eval").get("single_class_on_arab_test", [])
    graph = load_graph(args.graph)
    feats = torch.load(path("node_features"), weights_only=False)
    split = json.loads(path("split").read_text(encoding="utf-8"))
    if args.model == "calculator" and args.mode != "main":
        raise SystemExit("--model calculator runs with --mode main only")
    fndds = None
    if args.mode != "arab_only" and path("fndds_dishes").exists():
        fndds = pd.read_parquet(path("fndds_dishes"), columns=["food_code", "split"])
    if args.mode == "cv":
        _run_cv(args, cfg, single, graph, feats, split, fndds)
        return
    if args.mode == "links":
        _run_links(args, cfg, graph, feats, split, fndds)
        return
    m1 = to_pyg.build(graph, feats, split, fndds, cfg, drop_fndds=args.mode == "arab_only")
    if args.model == "calculator":
        _run_calculator(args, single, graph, split, m1, fndds is not None)
        return
    if args.mode == "grid":
        _run_grid(args, cfg, m1)
        return
    types = torch.bincount(m1.data.edge_type, minlength=len(to_pyg.REL)).tolist()
    per_type = dict(zip(to_pyg.REL, types, strict=True))
    print(f"graph: {len(m1.node_ids)} nodes; edges per type {per_type}")
    print(f"dishes: {len(m1.dish)}; labeled rows per mask: "
          + ", ".join(f"{k} {int((m1.y[v] >= 0).any(1).sum())}" for k, v in m1.masks.items()))

    main_run = args.model == "rgcn" and args.mode == "main"
    out_dir = path("m1_dir", seed=args.seed)
    if not main_run:
        out_dir = out_dir / f"{args.model}_{args.mode}"
    res = train.run(cfg, m1, model=args.model, seed=args.seed, out_dir=out_dir,
                    resume=args.resume)
    print(f"{args.model}: epochs run {res['epochs_run']}, best epoch {res['best_epoch']}, "
          f"best val macro-F1 {res['best_val_macro_f1']}")

    if res["probs"] is not None:
        majority = torch.tensor(res["majority"])
        pred = res["probs"].argmax(-1)
        out_file = path("m1_levels_json")
        for name, (rows, labels) in _eval_sets(graph, split, m1, args.mode).items():
            entry = _level_entry(args.model, fndds is not None, args.seed, name,
                                 labels.numpy(), pred[rows].numpy(),
                                 majority.expand(len(rows), -1).numpy(), single)
            train.upsert_json(out_file, entry, LEVEL_KEY)
        print(f"wrote {out_file}")

    if main_run:
        emb_file = path("m1_node_embeddings", seed=args.seed, mkdir=True)
        torch.save({"node_ids": m1.node_ids, "emb": res["emb"]}, emb_file)
        print(f"wrote {emb_file}: {len(m1.node_ids)} rows, dim {res['emb'].shape[1]}")
        if args.seed == 0:
            pred_file = path("m1_level_predictions", mkdir=True)
            rows = _replace_rows(pred_file, train.prediction_rows(m1, res["probs"], "main_seed0"),
                                 lambda df: df["model"] == "main_seed0")
            print(f"wrote {pred_file}: {len(rows)} rows "
                  f"({int((rows['model'] == 'main_seed0').sum())} main_seed0)")


if __name__ == "__main__":
    main()
