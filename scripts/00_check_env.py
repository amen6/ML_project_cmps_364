"""00: Check that this machine is ready: Python, the foodkg package, configs, GPU and data folder.

Owner: Member 4. Everyone runs it first in every new Colab or Kaggle session.

Run from the repository root:
    python scripts/00_check_env.py            # report only
    python scripts/00_check_env.py --strict   # exit with an error if something required is missing

It never downloads or writes anything. It prints one line per check:
    OK    the check passed
    WARN  optional or not needed yet (e.g. a file a later step will create)
    FAIL  required and missing: fix it before running anything else
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys

OPTIONAL_LIBS = (
    ("torch", "Members 2, 3 (training) and anyone running the LLM"),
    ("torch_geometric", "Member 2 (M1)"),
    ("transformers", "anyone running the LLM"),
    ("sentence_transformers", "Members 2, 3 (embeddings, M2)"),
    ("bitsandbytes", "4-bit LLM on a T4"),
    ("rank_bm25", "Member 3 (BM25 baseline)"),
    ("gradio", "Member 1 (demo, phase 3)"),
)
FIELDS = ("{seed}", "{fold}", "{system}", "{variant}")


class Report:
    def __init__(self) -> None:
        self.failures = 0

    def line(self, status: str, message: str) -> None:
        if status == "FAIL":
            self.failures += 1
        print(f"{status:<5} {message}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strict", action="store_true", help="exit 1 if any check FAILs")
    args = parser.parse_args()
    r = Report()

    # Python
    v = sys.version_info
    r.line("OK" if v >= (3, 10) else "FAIL", f"Python {v.major}.{v.minor} (need 3.10+)")

    # Our package and configs
    try:
        from foodkg import config
    except ImportError:
        r.line("FAIL", "cannot import foodkg: run `pip install -e .` from the repository root")
        sys.exit(1)
    r.line("OK", f"foodkg found, repository at {config.REPO_ROOT}")
    for name in ("paths", "m1", "m2", "llm", "eval"):
        try:
            config.load_config(name)
            r.line("OK", f"configs/{name}.yaml loads")
        except Exception as err:  # report any config problem, whatever it is
            r.line("FAIL", f"configs/{name}.yaml: {err}")

    # Optional heavy libraries (which ones you need depends on your role)
    for lib, who in OPTIONAL_LIBS:
        found = importlib.util.find_spec(lib) is not None
        state = "installed" if found else "missing"
        r.line("OK" if found else "WARN", f"{lib:<22} {state}  (needed by: {who})")

    # GPU
    if importlib.util.find_spec("torch") is not None:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            r.line("OK", f"GPU {props.name}, {props.total_memory / 1e9:.1f} GB")
        else:
            r.line("WARN", "no GPU: fine for data work, not for training or the LLM")

    # Data folder
    root = config.data_root()
    source = "FOODKG_DATA_ROOT" if os.environ.get(config.DATA_ROOT_ENV) else "configs/paths.yaml"
    if root.is_dir():
        r.line("OK", f"data root {root} (from {source})")
    else:
        r.line(
            "FAIL",
            f"data root {root} not found (from {source}). On Colab: mount Drive and add a "
            "shortcut to P12-data in My Drive. Locally: set FOODKG_DATA_ROOT (docs/COLAB.md).",
        )

    # Which named files exist yet (WARN = a later step creates it)
    for key, template in config.load_config("paths")["paths"].items():
        if any(f in template for f in FIELDS):
            continue
        p = config.path(key)
        state = "exists " if p.exists() else "not yet"
        r.line("OK" if p.exists() else "WARN", f"{key:<24} {state}  {p}")

    print(f"\n{r.failures} required check(s) failed.")
    if args.strict and r.failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
