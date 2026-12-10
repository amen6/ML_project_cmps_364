"""11: Run the four systems, the ablations and the oracle on the test sets.

Owner: Member 4. Due: Gate 2 (all systems live), Gate 3 (all runs).

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    test_questions, consistency, unanswerable, dev_questions (--test-set dev)
    nodes + edges / edges_repaired (graph systems)
    m1_level_predictions (--levels predicted)
    text_rag_index, passages (text_rag; make the index with python -m foodkg.text_rag.index)
    M2 checkpoints (configs/m2.yaml: checkpoints)
    configs/llm.yaml, configs/eval.yaml
Outputs:
    run_file   one JSON line per question: qid, system, verdict, reason, cited, facts, raw output
Notes:
  * Every system: same LLM, same prompt, same JSON format, exactly 5 facts (except LLM only).
  * run_file system name: the system + _dev / _consistency / _unanswerable for those sets.
  * Which graph, ranker and levels each system uses: src/foodkg/systems/README.md
    (foodkg.systems.graph_rag.SPECS). --graph, --levels and --ranker change them on the dev
    questions only, so a file with a system's name always holds that system.
  * M2 late: m2_stand_in in configs/eval.yaml names the ranker that replaces stage 2 (playbook,
    "If late"). The untrained encoder has no seeds, so it runs with --seed 0 only.
  * The systems that use M2 run on a test set only when configs/m2.yaml says
    checkpoints.final: true, with one of its seeds and its prompt version.
  * Stopped by Colab? Run the same command again: every answered question is in the LLM cache
    on Drive, so it goes on where it stopped (this is what --resume does elsewhere).

Run from the repository root:
    python scripts/11_run_systems.py --system graph_rag_untrained --test-set dev \\
        --graph toy --ranker bm25
    python scripts/11_run_systems.py --system ours --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse
import random

import numpy as np

from foodkg.config import load_config, path
from foodkg.qa.prompt import PROMPT_VERSION
from foodkg.systems import graph_rag, llm_only, runs, text_rag

SYSTEMS = ["llm_only", "text_rag", *graph_rag.SPECS]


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


def check_checkpoints(ranker: str, test_set: str, seed: int) -> None:
    """Systems with a trained retriever touch a test set only with the final M2 checkpoints."""
    if ranker not in ("stage1", "stage2") or test_set == "dev":
        return
    ckpt = load_config("m2").get("checkpoints") or {}
    if not ckpt.get("final"):
        raise SystemExit("configs/m2.yaml has no final M2 checkpoints yet (Moussa, S14): "
                         "use --test-set dev until they are merged")
    if seed not in ckpt["seeds"]:
        raise SystemExit(f"seed {seed} is not one of the final M2 seeds {ckpt['seeds']}")
    if ckpt["prompt_version"] != PROMPT_VERSION:
        raise SystemExit(f"prompt version {PROMPT_VERSION} is not the final "
                         f"{ckpt['prompt_version']} of configs/m2.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--system", required=True, choices=SYSTEMS)
    parser.add_argument(
        "--graph", choices=["toy", "v0", "repaired"], default=None,
        help="default: the system's own graph (src/foodkg/systems/README.md)",
    )
    parser.add_argument("--levels", choices=["graph", "predicted"], default=None,
                        help="default: the system's own levels")
    parser.add_argument("--ranker", choices=["bm25", "untrained", "stage1", "stage2"],
                        default=None, help="default: the system's own ranker")
    parser.add_argument(
        "--test-set", choices=list(runs.TEST_SETS), default="test"
    )
    args = parser.parse_args()
    if args.test_set != "dev" and (args.graph or args.levels or args.ranker):
        parser.error("--graph, --levels and --ranker are for --test-set dev only")
    set_seeds(args.seed)

    spec = graph_rag.SPECS.get(args.system)
    if spec is None and (args.graph or args.levels or args.ranker):
        parser.error(f"{args.system} uses no graph, levels or ranker")
    stand_in = load_config("eval")["m2_stand_in"]
    ranker = (args.ranker or graph_rag.ranker_of(args.system, stand_in)) if spec else None
    if ranker and not args.ranker and ranker != spec.ranker:
        if ranker == "untrained" and args.seed != 0:
            parser.error("the untrained stand-in has no seeds: --seed 0 only")
        print(f"NOTE: {args.system} runs with the stand-in ranker {ranker!r}, not M2 stage 1 + 2")
    if ranker:
        check_checkpoints(ranker, args.test_set, args.seed)

    questions_file = path(runs.TEST_SETS[args.test_set])
    if not questions_file.exists():
        raise SystemExit(f"{questions_file} is not there (hidden or not merged yet)")
    questions = runs.load_questions(args.test_set)
    name = runs.run_name(args.system, args.test_set)
    k = load_config("eval")["top_k"]

    if args.system == "llm_only":
        lines = llm_only.run(questions, system=name, seed=args.seed)
    elif args.system == "text_rag":
        from foodkg.text_rag import index

        lines = text_rag.run(questions, index.load(), k=k, system=name, seed=args.seed)
    elif ranker == "gold":
        lines = graph_rag.run_oracle(
            questions, args.graph or spec.graph, system=name, seed=args.seed)
    else:
        lines = graph_rag.run(
            questions, args.graph or spec.graph, graph_rag.make_ranker(ranker, args.seed),
            args.levels or spec.levels, k, system=name, seed=args.seed)

    out = path("run_file", system=name, seed=args.seed, mkdir=True)
    runs.write_run(lines, out)
    parsed = sum(x["parse_ok"] for x in lines)
    no_facts = sum(not x["facts"] for x in lines)
    print(f"wrote {out}: {len(lines)} answers, {parsed} parsed, {no_facts} without facts")


if __name__ == "__main__":
    main()
