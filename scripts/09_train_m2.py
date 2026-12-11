"""09: Train M2: stage 1 fine-tunes e5-small (MNRL); stage 2 adds M1's embeddings with a small MLP.

Owner: Member 3. Due: Gate 2 (stage 1), Gate 3 (stage 2, seeds 0-2).
Status: stage 1 done (S12); stage 2 done (S13).

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    m2_train, m2_val                         (script 08)
    nodes + edges_repaired (--graph repaired, the default; the graph 08 used)
    m1_node_embeddings (seed 0, main model)  stage 2 only
    configs/m2.yaml                          encoder, batch_size, lr, epochs, warmup_fraction,
                                             hard_negatives
Outputs:
    m2_encoder (stage 1)  the fine-tuned sentence-transformers folder, one per seed
    m2_fusion (stage 2)   {"state_dict", "config"} of the fusion MLP, one per seed
    Prints the counts and Recall@5 on m2_val (all, and by question type) for BM25, the
    untrained encoder, stage 1 (and stage 2 with --stage 2). Writes no result file.
How (foodkg.m2.train):
  * one example per (question, gold path) with 3 hard negatives (the untrained encoder's
    top non-gold candidates); questions with no gold path are skipped;
  * MultipleNegativesRankingLoss, no duplicate text in a batch; a few minutes on a T4.
  * Stage 2 needs the stage-1 encoder of the same seed: the encoder is frozen; score =
    cosine + MLP([question vector; mean M1 embedding of the path's nodes]); softmax
    cross-entropy over each question's candidates, gold paths as targets (m2.yaml stage2).
    M1 embeddings: the main run, seed 0, for every M2 seed (LEAKAGE rule 9).
Notes:
  * Stage 1 alone is the 'without M1 embeddings' ablation: no extra run needed.

Run from the repository root (Colab, T4):
    python scripts/09_train_m2.py --stage 1 --seed 0
    python scripts/09_train_m2.py --stage 2 --seed 0
Details: scripts/README.md and src/foodkg/m2/README.md.
"""

import argparse
import random

import numpy as np


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--graph", choices=["repaired", "v0"], default="repaired")
    args = parser.parse_args()
    set_seeds(args.seed)

    from foodkg.m2.train import run_stage1, run_stage2

    if args.stage == 1:
        out = run_stage1(args.graph, args.seed)
        c = out["counts"]
        print(f"m2_train: {c['questions']} questions, {c['no_gold']} without a gold path, "
              f"{c['no_negative']} without a negative -> {c['examples']} examples")
        print(f"wrote m2_encoder (seed {args.seed}): {out['encoder']}")
    else:
        out = run_stage2(args.graph, args.seed)
        c = out["counts"]
        print(f"m2_train: {c['questions']} questions, {c['no_gold']} without a gold path, "
              f"{c['gold_not_candidate']} with a gold path not among the candidates "
              f"-> {c['used']} used")
        print(out["m1_nodes"])
        print(f"wrote m2_fusion (seed {args.seed}): {out['fusion']}")
    print(f"Recall@5 on m2_val ({out['val_questions']} questions; "
          "questions without a gold path left out):")
    types = [t for t in out["recall"]["bm25"] if t != "all"]
    print(f"  {'ranker':10} {'all':>14} " + " ".join(f"{t:>16}" for t in types))
    for name, r in out["recall"].items():
        cells = [f"{r[t]['recall']:.3f} ({r[t]['n']})" if r[t]["recall"] is not None
                 else "-" for t in ["all", *types]]
        print(f"  {name:10} {cells[0]:>14} " + " ".join(f"{x:>16}" for x in cells[1:]))


if __name__ == "__main__":
    main()
