"""Load settings from configs/*.yaml and resolve every file path in one place.

Why this exists: YAML does not fill in ``${...}`` placeholders by itself, and we run the
same code on Colab (data on Google Drive) and on laptops (data anywhere). So no script
hard-codes a path. Every file has a name in ``configs/paths.yaml`` and you ask for it here:

    from foodkg.config import load_config, path

    edges = path("edges")                       # .../P12-data/graph/edges.csv
    ckpt = path("m1_model", seed=0)             # .../artifacts/m1/seed0/model.pt
    out = path("run_file", system="ours", seed=0, mkdir=True)
    m1 = load_config("m1")                      # dict from configs/m1.yaml

Where the big data lives:
    * Default: ``data_root`` in configs/paths.yaml (the shared Drive folder on Colab).
    * Override: set the environment variable FOODKG_DATA_ROOT, for example
      ``export FOODKG_DATA_ROOT=~/p12-data`` on a laptop.

Owner: Member 4. Every member uses it; change it through a shared/ PR.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# src/foodkg/config.py -> parents[0]=foodkg, [1]=src, [2]=repository root.
# This only works with an editable install (pip install -e .), which is what we always use.
REPO_ROOT = Path(os.environ.get("FOODKG_REPO_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_DIR = REPO_ROOT / "configs"
DATA_ROOT_ENV = "FOODKG_DATA_ROOT"


def load_config(name: str) -> dict[str, Any]:
    """Return configs/<name>.yaml as a dict, e.g. load_config("m1")."""
    cfg_path = CONFIG_DIR / f"{name}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"{cfg_path} not found. Run from a clone installed with `pip install -e .`, "
            "or set FOODKG_REPO_ROOT to the repository folder."
        )
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def data_root() -> Path:
    """Folder that holds large and generated files (raw downloads, graph, checkpoints)."""
    env = os.environ.get(DATA_ROOT_ENV)
    root = env if env else load_config("paths")["data_root"]
    return Path(root).expanduser()


def path(key: str, mkdir: bool = False, **fields: Any) -> Path:
    """Absolute path of the file or folder named ``key`` in configs/paths.yaml.

    ``fields`` fill placeholders such as {seed}, {fold}, {system} or {variant}.
    ``mkdir=True`` creates the parent folder, so you can write to the path straight away.
    """
    table = load_config("paths")["paths"]
    if key not in table:
        known = ", ".join(sorted(table))
        raise KeyError(f"unknown path name {key!r}. Known names: {known}")
    template = table[key]
    try:
        resolved = template.format(repo=REPO_ROOT, data=data_root(), **fields)
    except KeyError as missing:
        raise KeyError(f"path {key!r} needs the field {missing} (template: {template})") from None
    p = Path(resolved)
    if mkdir:
        p.parent.mkdir(parents=True, exist_ok=True)
    return p
