"""foodkg.extraction.quality on small invented frames (no real data, no data/test/ file)."""

import pandas as pd
import pytest

from foodkg.extraction import quality


def edges(n_llm=300):
    rows = [{"edge_id": f"e_{i:012x}", "head": f"dish:arab:d{i % 7}", "relation": "contains",
             "tail": f"ing:{1000 + i}", "source": "llm", "source_ref": f"book:{i % 7} line {i}",
             "evidence": f"ev {i}", "status": "extracted"} for i in range(n_llm)]
    rows.append({"edge_id": "e_fndds", "head": "dish:fndds:58100100", "relation": "contains",
                 "tail": "ing:1", "source": "fndds", "source_ref": "x", "evidence": "",
                 "status": "verified"})
    rows.append({"edge_id": "e_lvl", "head": "dish:arab:d1", "relation": "has_level",
                 "tail": "level:fat:low", "source": "aub", "source_ref": "x", "evidence": "",
                 "status": "verified"})
    return pd.DataFrame(rows)


def test_sample_is_200_llm_contains_edges_and_reproducible():
    s = quality.sample_triples(edges())
    assert len(s) == 200 and set(s["source"]) == {"llm"} and set(s["relation"]) == {"contains"}
    assert list(s["edge_id"]) == list(quality.sample_triples(edges())["edge_id"])
    assert len(quality.sample_triples(edges(30))) == 30   # fewer than n: all of them


def test_triples_sheet_rows():
    s = quality.sample_triples(edges(60), n=60)
    nodes = pd.DataFrame({"node_id": ["dish:arab:d0", "ing:1000"], "name": ["Dish zero", "Salt"]})
    links = pd.DataFrame([{"recipe_id": "book:0", "line_no": "0", "ndb": "1000",
                           "mention": "salt"}])
    sheet = quality.triples_sheet(s, nodes, links, n_double=50)
    assert list(sheet.columns) == list(quality.SHEET_COLUMNS) and len(sheet) == 60
    assert (sheet["double_label"] == "yes").sum() == 50
    row = sheet[sheet["edge_id"] == "e_000000000000"].iloc[0]
    assert (row["dish"], row["usda_description"], row["mention"]) == ("Dish zero", "Salt", "salt")
    assert set(sheet["label"]) == {""}


def test_summarize_and_check():
    labeled = pd.DataFrame([
        {"edge_id": "a", "head": "dish:arab:tr", "tail": "ing:1", "mention": "m", "evidence": "e",
         "label": "correct", "error_type": "", "labeler": "M1", "notes": ""},
        {"edge_id": "b", "head": "dish:arab:tr", "tail": "ing:2", "mention": "m", "evidence": "e",
         "label": "wrong", "error_type": "wrong_usda_match", "labeler": "M1", "notes": ""},
        {"edge_id": "c", "head": "dish:arab:te", "tail": "ing:3", "mention": "m", "evidence": "e",
         "label": "correct", "error_type": "", "labeler": "M1", "notes": ""},
        {"edge_id": "d", "head": "dish:arab:te", "tail": "ing:4", "mention": "m", "evidence": "e",
         "label": "correct", "error_type": "", "labeler": "M1", "notes": ""},
    ])
    assert quality.check_labeled(labeled) == []
    s = quality.summarize(labeled, {"train": ["tr"], "test": ["te"]})
    assert s["n"] == 4 and s["precision"] == 0.75
    assert s["by_error_type"]["wrong_usda_match"] == 1 and s["by_error_type"]["missed"] == 0
    assert s["by_split"] == {"train": {"n": 2, "precision": 0.5},
                             "test": {"n": 2, "precision": 1.0}}
    bad = labeled.assign(label=["correct", "wrong", "maybe", "correct"],
                         error_type=["", "", "", "other"])
    problems = "\n".join(quality.check_labeled(bad))
    assert "row 3: wrong needs an error_type" in problems
    assert "row 4: label 'maybe'" in problems and "row 5: a correct triple" in problems


def _sheet():
    s = quality.sample_triples(edges(60), n=60)
    nodes = pd.DataFrame({"node_id": ["dish:arab:d0"], "name": ["Dish zero"]})
    links = pd.DataFrame([{"recipe_id": "book:0", "line_no": "0", "ndb": "1000",
                           "mention": "salt"}])
    return quality.triples_sheet(s, nodes, links, n_double=10)


def _by(frame, who, wrong=()):
    out = frame.assign(label="Correct ", labeler=who)
    out.loc[list(wrong), ["label", "error_type"]] = ["wrong", "wrong_usda_match"]
    return out


def test_second_labels_are_blind_and_give_the_agreement():
    sheet = _sheet()
    first = _by(sheet, "M4", [0, 1, 2])
    blind = quality.double_sheet(first)
    assert len(blind) == 10 and "double_label" not in blind
    for c in ("label", "error_type", "labeler", "notes"):
        assert set(blind[c]) == {""}                       # nothing of the first labels left
    first.loc[5, "evidence"] = "typed over by accident"
    labeled = quality.import_labels(sheet, first.iloc[::-1], _by(blind, "M3", [0]))
    assert list(labeled.columns) == [*quality.LABELED_COLUMNS, *quality.SECOND_COLUMNS]
    assert labeled["evidence"].equals(sheet["evidence"])   # only labels come from the export
    assert quality.check_labeled(labeled) == []
    s = quality.summarize(labeled, {"train": [], "test": []})
    assert s["n"] == 60 and s["precision"] == 0.95 and s["double"]["n"] == 10
    one, two = labeled[labeled["label_2"] != ""][["label", "label_2"]].T.to_numpy()
    assert s["double"]["agree"] == (one == two).mean()
    same = labeled.assign(labeler_2=labeled["labeler"])
    assert len([p for p in quality.check_labeled(same) if "another member" in p]) == 60


def test_without_second_labels_and_with_missing_rows():
    sheet = _sheet()
    labeled = quality.import_labels(sheet, _by(sheet, "M4"))
    assert list(labeled.columns) == list(quality.LABELED_COLUMNS)
    assert quality.summarize(labeled, {"train": [], "test": []})["double"] is None
    with pytest.raises(ValueError, match="1 rows missing"):
        quality.import_labels(sheet, _by(sheet, "M4").iloc[1:])
    empty = quality.check_labeled(quality.import_labels(sheet, sheet))
    assert len(empty) == 120                               # an unlabeled row is never filled in


def test_replacements_sheet_and_the_fixed_count():
    removed = [{"edge_id": "a", "dish": "dish:arab:d0", "tail": "ing:1", "evidence": "1 egg",
                "replacement": "ing:2", "replacement_score": 0.9},
               {"edge_id": "b", "dish": "dish:arab:d0", "tail": "ing:1", "evidence": "milk",
                "replacement": None, "replacement_score": None}]
    nodes = pd.DataFrame({"node_id": ["dish:arab:d0", "ing:1", "ing:2"],
                          "name": ["Dish zero", "Egg, omelet", "Egg, raw"]})
    labeled = pd.DataFrame({"edge_id": ["a", "b"], "mention": ["egg", "milk"]})
    sheet = quality.replacements_sheet(removed, nodes, labeled)
    assert len(sheet) == 1 and "0.9" not in sheet.to_csv()
    row = sheet.iloc[0]
    assert (row["wrong_ingredient"], row["replacement_description"], row["mark"]) == \
        ("Egg, omelet", "Egg, raw", "")
    with pytest.raises(ValueError, match="every row needs mark"):
        quality.count_fixed(sheet, removed)
    assert quality.count_fixed(sheet.assign(mark="Right", checked_by="M4"), removed) == 1
