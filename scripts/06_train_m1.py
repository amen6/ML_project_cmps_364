"""06: Train M1 (R-GCN encoder + level head + DistMult link head) and its baselines.

Owner: Member 2. Logic: src/foodkg/graph/to_pyg.py, src/foodkg/m1/ (train.py, model.py,
baselines.py, metrics.py).

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    nodes, edges (load_graph("v0")), node_features, split, fndds_dishes (its split column)
    configs/m1.yaml, configs/eval.yaml (single_class_on_arab_test)
Outputs:
    m1_model (= m1_dir/model.pt) for --model rgcn --mode main; the baselines and the Arab-only
        run checkpoint to m1_dir/<model>_<mode>/model.pt
    m1_node_embeddings  {"node_ids", "emb"} of the main R-GCN run (per seed; M2 uses seed 0 only)
    m1_level_predictions  rows with model = main_seed0 for the 101 Arab dishes (main R-GCN run,
        seed 0); other rows of the file (cv_fold<k>, from script 07) are kept
    m1_levels_json  one object per eval set: {"model", "with_fndds", "seed", "eval", "accuracy",
        "macro_f1", "n_labels", "class_counts", "most_frequent": {"accuracy", "macro_f1"}};
        a re-run replaces the object with the same model, with_fndds, seed and eval
Notes:
  * Run the baselines FIRST (most-frequent, MLP, DistMult alone), then the R-GCN.
  * Level results on three sets (m1.yaml level_evals; docs/DECISIONS.md D8): arab_test (the 30
    LU dishes, the main result), arab_cv (5 folds over the 71 training dishes; --mode cv,
    written with G11), fndds_test (the 10% FNDDS hold-out). Always reported with accuracy and
    macro-F1 next to most-frequent; sugars on arab_test is single-class: accuracy only.
  * --mode arab_only trains on the 71 Arab training dishes alone ("what FNDDS adds").
  * --model distmult trains the link head alone; its MRR / Hits@10 come with G10 (m1_links_json).
  * LEAKAGE: dish levels are labels, never edges (schema.in_gnn_graph). The 30 test dishes'
    levels are hidden in EVERY run, CV included (rule 6); only metrics read them, through
    to_pyg.arab_test_labels. FNDDS weights and values are never inputs (rule 10).
  * LEAKAGE: M2 only ever gets embeddings from the main model (seed 0), never from a CV fold.
  * Checkpoint to Drive every 10 epochs; --resume continues from the last one.

Run from the repository root:
    python scripts/06_train_m1.py --model rgcn --mode main --seed 0
Details: scripts/README.md, src/foodkg/m1/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse
import json

import pandas as pd
import torch

from foodkg.config import load_config, path
from foodkg.graph import to_pyg
from foodkg.m1 import train
from foodkg.m1.metrics import level_metrics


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--model", choices=["rgcn", "mlp", "distmult", "most_frequent"], default="rgcn"
    )
    parser.add_argument("--mode", choices=["main", "cv", "arab_only"], default="main")
    parser.add_argument("--fold", type=int, default=None, help="CV fold 0-4 (with --mode cv)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--graph", default="v0", help="graph version for load_graph")
    args = parser.parse_args()
    if args.mode == "cv":
        raise NotImplementedError("--mode cv comes with G11 (src/foodkg/m1/folds.py)")
    train.set_seeds(args.seed)

    from foodkg.graph.io import load_graph  # Member 1's loader (PR #89)

    cfg = load_config("m1")
    single = load_config("eval").get("single_class_on_arab_test", [])
    graph = load_graph(args.graph)
    feats = torch.load(path("node_features"), weights_only=False)
    split = json.loads(path("split").read_text(encoding="utf-8"))
    fndds = None
    if args.mode != "arab_only" and path("fndds_dishes").exists():
        fndds = pd.read_parquet(path("fndds_dishes"), columns=["food_code", "split"])
    m1 = to_pyg.build(graph, feats, split, fndds, cfg, drop_fndds=args.mode == "arab_only")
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
            sc = single if name == "arab_test" else []
            m = level_metrics(labels.numpy(), pred[rows].numpy(), single_class=sc)
            mf = level_metrics(labels.numpy(), majority.expand(len(rows), -1).numpy(),
                               single_class=sc)
            entry = {"model": args.model, "with_fndds": args.mode != "arab_only",
                     "seed": args.seed, "eval": name, **m,
                     "most_frequent": {"accuracy": mf["accuracy"], "macro_f1": mf["macro_f1"]}}
            train.upsert_json(out_file, entry, ("model", "with_fndds", "seed", "eval"))
            print(f"{name}: accuracy {m['accuracy']} | macro-F1 {m['macro_f1']}")
            print(f"  most-frequent: accuracy {mf['accuracy']} | macro-F1 {mf['macro_f1']}")
        print(f"wrote {out_file}")

    if main_run:
        emb_file = path("m1_node_embeddings", seed=args.seed, mkdir=True)
        torch.save({"node_ids": m1.node_ids, "emb": res["emb"]}, emb_file)
        print(f"wrote {emb_file}: {len(m1.node_ids)} rows, dim {res['emb'].shape[1]}")
        if args.seed == 0:
            rows = train.prediction_rows(m1, res["probs"], "main_seed0")
            pred_file = path("m1_level_predictions", mkdir=True)
            if pred_file.exists():
                old = pd.read_csv(pred_file)
                rows = pd.concat([old[old["model"] != "main_seed0"], rows], ignore_index=True)
            rows.to_csv(pred_file, index=False)
            print(f"wrote {pred_file}: {len(rows)} rows "
                  f"({int((rows['model'] == 'main_seed0').sum())} main_seed0)")


if __name__ == "__main__":
    main()
