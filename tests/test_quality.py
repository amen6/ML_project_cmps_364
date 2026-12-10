"""foodkg.extraction.quality on small invented frames (no real data, no data/test/ file)."""

import pandas as pd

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
