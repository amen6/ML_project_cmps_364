"""08: Generate M2 training questions with gold paths, from TRAINING dishes only.

Owner: Member 3. Due: Gate 2.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    nodes + edges_repaired (--graph repaired, the default) or nodes + edges (--graph v0)
    split, aliases, arab_dishes
    configs/m2.yaml   paraphrases_en/ar, fills_per_paraphrase, val_dish_fraction, split_seed
    foodkg.llm        Qwen2.5-7B (T4 GPU) for the paraphrases; cached in llm_cache, so a
                      rerun does not call the model again
Outputs:
    m2_train, m2_val  one JSON line per question (docs/DATA_CONTRACTS.md §7): qid, question,
                      lang, type, template_id, dish, nutrient, condition, allergen, verdict,
                      gold_paths (lists of edge ids), candidate_paths (null: recomputed at
                      training time with graph.paths.candidate_paths)
How (foodkg.m2.gen_questions):
  * The 50 templates (m2/templates.py) are paraphrased 20x EN + 20x AR by the LLM, THEN the
    names are filled in code with training dishes only.
  * Verdict and gold paths come from graph.paths.reference (foodkg.verdict rules, the same
    as the test references).
  * Split by dish: val_dish_fraction of the training dishes -> m2_val.
  * LEAKAGE: fails (LeakageError) if any test dish id or name appears in a question.

Run from the repository root (Colab, T4):
    python scripts/08_gen_m2_data.py --seed 0                 # on the repaired graph
    python scripts/08_gen_m2_data.py --seed 0 --graph v0
Details: scripts/README.md and src/foodkg/m2/README.md.
"""

import argparse
import random

import numpy as np

from foodkg.m2.gen_questions import run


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
    parser.add_argument("--graph", choices=["repaired", "v0"], default="repaired")
    args = parser.parse_args()
    set_seeds(args.seed)
    counts = run(args.graph, args.seed)
    print(f"graph {args.graph}, seed {args.seed}")
    print(f"wrote m2_train: {counts.pop('m2_train')} rows, m2_val: {counts.pop('m2_val')} rows")
    for k, v in counts.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
