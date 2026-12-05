"""foodkg.m1.grid with a fake training function (no torch needed)."""

import json
import shutil

import pytest
import yaml

from foodkg.config import CONFIG_DIR
from foodkg.m1 import grid

GRID = {"hidden": [64, 128], "layers": [1, 2], "lr": [0.001, 0.0003]}


def test_settings_are_the_8_in_grid_order():
    s = grid.settings(GRID)
    assert len(s) == 8
    assert s[0] == {"hidden": 64, "layers": 1, "lr": 0.001}
    assert s[1] == {"hidden": 64, "layers": 1, "lr": 0.0003}
    assert s[-1] == {"hidden": 128, "layers": 2, "lr": 0.0003}
    assert grid.setting_name(s[1]) == "h64_l1_lr0.0003"
    with pytest.raises(KeyError):
        grid.settings({"hidden": [64]})


def test_the_real_config_grid_has_8_settings():
    cfg = yaml.safe_load((CONFIG_DIR / "m1.yaml").read_text(encoding="utf-8"))
    assert len(grid.settings(cfg["grid"])) == 8


def test_run_grid_passes_each_setting_and_picks_best_validation(tmp_path):
    seen = []

    def fake_train(cfg, out_dir):
        seen.append((cfg["hidden"], cfg["layers"], cfg["lr"], out_dir.name, cfg["dropout"]))
        f1 = 0.5 if (cfg["hidden"], cfg["layers"], cfg["lr"]) == (128, 1, 0.001) else 0.3
        return {"best_val_macro_f1": f1, "best_epoch": 7, "epochs_run": 27}

    rows = grid.run_grid({"grid": GRID, "dropout": 0.2, "hidden": 128}, fake_train, tmp_path,
                         log=lambda m: None)
    assert len(rows) == 8 and len(seen) == 8
    assert seen[0] == (64, 1, 0.001, "h64_l1_lr0.001", 0.2)  # other settings are kept
    best = grid.pick(rows)
    assert (best["hidden"], best["layers"], best["lr"]) == (128, 1, 0.001)
    assert best["best_epoch"] == 7 and best["epochs_run"] == 27


def test_pick_tie_goes_to_first_in_grid_order():
    rows = [{**s, "best_val_macro_f1": 0.4} for s in grid.settings(GRID)]
    assert grid.pick(rows) == rows[0]
    with pytest.raises(ValueError):
        grid.pick([])


def test_no_validation_labels_is_an_error():
    with pytest.raises(ValueError):
        grid.run_grid({"grid": GRID}, lambda c, o: {"best_val_macro_f1": None}, None,
                      log=lambda m: None)


def test_write_choice_changes_only_the_top_level_keys(tmp_path):
    f = tmp_path / "m1.yaml"
    shutil.copy(CONFIG_DIR / "m1.yaml", f)
    before = yaml.safe_load(f.read_text(encoding="utf-8"))
    grid.write_choice(f, {"hidden": 64, "layers": 1, "lr": 0.0003})
    after = yaml.safe_load(f.read_text(encoding="utf-8"))
    assert (after["hidden"], after["layers"], after["lr"]) == (64, 1, 0.0003)
    assert after["grid"] == before["grid"]
    assert {k: v for k, v in after.items() if k not in grid.KEYS} == \
        {k: v for k, v in before.items() if k not in grid.KEYS}
    assert "hidden: 64          # [plan]" in f.read_text(encoding="utf-8")  # comment kept


def test_write_log_and_decisions_row(tmp_path):
    rows = [{**s, "best_val_macro_f1": 0.1 * i, "best_epoch": i, "epochs_run": 20 + i}
            for i, s in enumerate(grid.settings(GRID))]
    best = grid.pick(rows)
    grid.write_log(tmp_path / "g" / "grid.json", rows, best, 0)
    saved = json.loads((tmp_path / "g" / "grid.json").read_text(encoding="utf-8"))
    assert saved["chosen"] == "h128_l2_lr0.0003" and len(saved["settings"]) == 8
    row = grid.decisions_row(rows, best, "2026-12-05")
    assert row.startswith("| 2026-12-05 |") and "hidden 128, layers 2, lr 0.0003" in row
    assert row.count("h64_l1_lr0.001 0.000") == 1
