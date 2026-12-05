"""The 8-setting grid of G8 (script 06 --mode grid). Owner: Member 2.

Every combination of ``grid`` in configs/m1.yaml (hidden x layers x lr, in that order) trains
the R-GCN once (seed 0) and is scored by its best **validation** macro-F1 (the 10% FNDDS
validation foods + the 10 Arab validation dishes; never a test dish, the FNDDS test split or
triples_labeled: LEAKAGE rule 11). The best setting is written into the top-level ``hidden``,
``layers`` and ``lr`` of m1.yaml; ties go to the first setting in grid order.

The training function is passed in, so this module needs no torch.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Mapping
from pathlib import Path

from foodkg.m1.repair import set_yaml_value

KEYS = ("hidden", "layers", "lr")


def settings(grid: Mapping[str, list]) -> list[dict]:
    """All combinations of the grid, hidden outermost, lr innermost (8 for the plan grid)."""
    missing = [k for k in KEYS if k not in grid]
    if missing:
        raise KeyError(f"grid lacks {missing}")
    return [dict(zip(KEYS, (int(h), int(n), float(lr)), strict=True))
            for h, n, lr in itertools.product(grid["hidden"], grid["layers"], grid["lr"])]


def setting_name(s: Mapping) -> str:
    """Folder name of one setting, e.g. ``h64_l1_lr0.001``."""
    return f"h{s['hidden']}_l{s['layers']}_lr{s['lr']}"


def run_grid(
    cfg: Mapping,
    train_fn: Callable[[dict, Path], dict],
    root: Path | None,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Train every setting with ``train_fn(cfg_with_setting, out_dir)`` (out_dir =
    ``root/<setting_name>``, or None) and return one row per setting: the setting plus
    ``best_val_macro_f1``, ``best_epoch`` and ``epochs_run`` from train.run's result."""
    rows, todo = [], settings(cfg["grid"])
    for s in todo:
        name = setting_name(s)
        log(f"grid {len(rows) + 1}/{len(todo)}: {name}")
        res = train_fn({**cfg, **s}, None if root is None else Path(root) / name)
        if res.get("best_val_macro_f1") is None:
            raise ValueError(f"{name}: no validation macro-F1 (no validation labels?)")
        row = {**s, "best_val_macro_f1": float(res["best_val_macro_f1"]),
               "best_epoch": res.get("best_epoch"), "epochs_run": res.get("epochs_run")}
        log(f"  val macro-F1 {row['best_val_macro_f1']:.4f} (best epoch {row['best_epoch']}, "
            f"{row['epochs_run']} epochs)")
        rows.append(row)
    return rows


def pick(rows: list[dict]) -> dict:
    """The row with the highest validation macro-F1; the first in grid order on a tie."""
    if not rows:
        raise ValueError("empty grid")
    best = rows[0]
    for r in rows[1:]:
        if r["best_val_macro_f1"] > best["best_val_macro_f1"]:
            best = r
    return best


def write_choice(yaml_file: Path, best: Mapping) -> None:
    """Write the chosen hidden, layers and lr into the top-level keys of m1.yaml (comments kept;
    the indented ``grid:`` lists are not touched)."""
    for k in KEYS:
        set_yaml_value(yaml_file, k, best[k])


def write_log(file: Path, rows: list[dict], best: Mapping, seed: int) -> None:
    """The whole grid as JSON (kept next to the grid runs on Drive)."""
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"seed": seed, "chosen": setting_name(best),
                                "metric": "val_macro_f1", "settings": rows}, indent=1),
                    encoding="utf-8")


def decisions_row(rows: list[dict], best: Mapping, date: str) -> str:
    """A ready-to-paste row for docs/DECISIONS.md "Later decisions" (playbook G8)."""
    scores = ", ".join(f"{setting_name(r)} {r['best_val_macro_f1']:.3f}" for r in rows)
    return (f"| {date} | | M1 setting from the 8-setting grid: hidden {best['hidden']}, layers "
            f"{best['layers']}, lr {best['lr']} | best validation macro-F1 (seed 0; FNDDS val + "
            f"10 Arab val dishes): {scores} | 2 |")
