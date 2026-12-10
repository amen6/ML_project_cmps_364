"""RQ1 tables on small invented result entries (never the real results)."""

import copy

import pytest

from foodkg.eval import tables
from foodkg.levels import NUTRIENTS


def _per(v):
    return dict.fromkeys(NUTRIENTS, v)


def _level(model="rgcn", seed=0, ev="arab_test", fndds=True, acc=0.5, f1=0.4, base=0.9):
    return {
        "model": model, "with_fndds": fndds, "seed": seed, "eval": ev,
        "accuracy": _per(acc), "macro_f1": _per(f1), "n_labels": _per(10),
        "most_frequent": {"accuracy": _per(base), "macro_f1": _per(0.3)},
    }


def _cell(t, row, column):
    return t.rows[row][list(t.columns).index(column)]


def test_levels_mean_sd_and_baseline():
    t = tables.levels_table([_level(seed=0, acc=0.4), _level(seed=1, acc=0.6)])
    assert [r[1] for r in t.rows] == ["M1 (R-GCN)", "Most frequent level"]
    assert _cell(t, 0, "Seeds") == "0, 1"
    assert _cell(t, 0, "Fat acc.") == "0.500 ± 0.141"          # sample SD, as in m1.figures
    assert _cell(t, 1, "Fat acc.") == "0.900"                  # no spread: it has no seeds
    assert _cell(t, 1, "Fat macro-F1") == "0.300"


def test_levels_one_class_nutrient_has_no_macro_f1_on_the_arab_test_set():
    t = tables.levels_table([_level(), _level(ev="fndds_test")])
    arab, fndds = t.rows[0], t.rows[2]
    col = list(t.columns).index("Sugars macro-F1")
    assert arab[col] == tables.NONE and fndds[col] == "0.400"
    assert arab[col - 1] == "0.500"                            # accuracy is still there


def test_levels_shows_with_and_without_fndds_and_the_calculator():
    t = tables.levels_table([
        _level(), _level(fndds=False, acc=0.2), _level(model="mlp"),
        _level(model="calculator", ev="calculator"), _level(ev="calculator"),
    ])
    assert [(r[1], r[2]) for r in t.rows] == [
        ("M1 (R-GCN)", "yes"), ("M1 (R-GCN)", "no"), ("MLP (no graph)", "yes"),
        ("Most frequent level", "yes / no"),
        ("M1 (R-GCN)", "yes"), ("USDA calculator", "n/a"), ("Most frequent level", "yes"),
    ]


def test_levels_refuses_duplicates_and_disagreeing_baselines():
    with pytest.raises(ValueError, match="two entries"):
        tables.levels_table([_level(), _level()])
    with pytest.raises(ValueError, match="disagree"):
        tables.levels_table([_level(), _level(seed=1, base=0.1)])
    no_base = _level()
    del no_base["most_frequent"]
    with pytest.raises(ValueError, match="no most-frequent"):
        tables.levels_table([no_base])


def _link(model, seed, mrr):
    return {"model": model, "with_fndds": True, "seed": seed, "eval": "arab_links", "mrr": mrr,
            "hits@10": 0.5, "n_held_out": 8, "n_candidates": 20}


def test_links_next_to_distmult():
    t = tables.links_table([_link("distmult", 0, 0.1), _link("rgcn", 0, 0.2),
                            _link("rgcn", 1, 0.4)])
    assert [r[0] for r in t.rows] == ["M1 (R-GCN)", "DistMult alone"]
    assert t.rows[0][3] == "0.300 ± 0.141" and t.rows[1][3] == "0.100"
    other = _link("distmult", 1, 0.1) | {"n_held_out": 9}
    with pytest.raises(ValueError, match="different edge sets"):
        tables.links_table([_link("rgcn", 0, 0.2), other])


CORRUPTIONS = {"model": "rgcn", "seed": 0, "eval": "corruptions", "auc": 0.61, "n_wrong": 8,
               "n_correct": 80, "by_kind": {"random": 0.7, "similar": 0.5}}


def test_errors_pending_until_the_labels_land():
    t = tables.errors_table([CORRUPTIONS], labeled_exists=False)
    assert [r[3] for r in t.rows] == ["0.610", "0.700", "0.500"] + [tables.PENDING] * 4
    assert "triples_labeled.csv is not there" in t.notes[-1]


def test_errors_with_real_labels():
    auc = {"model": "rgcn", "seed": 0, "eval": "triples_labeled", "auc": 0.66, "n_wrong": 6,
           "n_correct": 14}
    repair = {"model": "rgcn", "seed": 0, "eval": "repair_triples_labeled", "n_wrong": 6,
              "n_correct": 14, "caught": 3, "false_alarms": 2, "fixed": None}
    t = tables.errors_table([CORRUPTIONS, auc, repair], labeled_exists=True)
    assert [r[3] for r in t.rows[3:]] == ["0.660", "3 of 6", "2 of 14", tables.PENDING]
    t = tables.errors_table([CORRUPTIONS, auc, repair | {"fixed": 1}], labeled_exists=True)
    assert t.rows[-1][3] == "1 of 3" and not any("Pending" in n for n in t.notes)


def test_same_input_gives_identical_files(tmp_path):
    entries = [_level(seed=1), _level(seed=0), _level(ev="fndds_test")]
    a = tables.write(tables.levels_table(entries), tmp_path / "a")
    b = tables.write(tables.levels_table(copy.deepcopy(entries[::-1])), tmp_path / "b")
    assert [f.name for f in a] == ["rq1_levels.md", "rq1_levels.csv"]
    assert [f.read_bytes() for f in a] == [f.read_bytes() for f in b]
    assert b"\r" not in a[0].read_bytes()


def test_markdown_escapes_the_two_constraint_separator():
    t = tables.Table("x", "X", ["a"], [["limit | contains"]])
    assert "limit \\| contains" in tables.to_markdown(t)
    with pytest.raises(ValueError, match="does not fit"):
        tables.Table("x", "X", ["a", "b"], [["1"]])
