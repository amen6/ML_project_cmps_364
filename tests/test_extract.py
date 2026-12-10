"""foodkg.extraction.extract with a fake LLM (llm.set_fake): no GPU, no real data."""

import json
import re

import pandas as pd
import pytest

from foodkg import llm
from foodkg.extraction import extract, prompt

COLUMNS = ["dish_slug", "book_no", "recipe_source", "recipe_ref", "line_no", "grams",
           "ingredient_text", "sub_recipe_book_no", "typed_by", "checked_by"]


def sheet():
    ref = "AUB 1970 Sec. IVa no. 5"
    rows = [
        ["x", "5", "aub_book", ref, "1", "500", "Lamb, cubed", "", "claude", "M1"],
        ["x", "5", "aub_book", ref, "2", "900", "Cooked rice (9)", "9", "claude", "M1"],
        ["x", "5", "aub_book", ref, "3", "", "Pepper", "", "claude", "M1"],
        ["y", "", "lu_table1", "F1000Res 2020;9:1254 Table 1", "1", "",
         "Chickpeas, garlic cloves, lemon juice, Tahini, olive oil, salt", "", "M1", "M3"],
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def fake_answer(prompt_text: str) -> str:
    """A well-behaved model: one entry per book line, or the LU items split on commas."""
    if "Each line below" in prompt_text:
        lines = re.findall(r"^line (\d+): (.+?)(?:  \(\d+ g\))?$", prompt_text, re.M)
        return json.dumps({"ingredients": [
            {"line_no": int(n), "mention": t.split(",")[0].lower(), "optional": False,
             "evidence": t} for n, t in lines]})
    listing = prompt_text.split("printed in a scientific paper):\n", 1)[1].split("\n", 1)[0]
    return json.dumps({"ingredients": [
        {"mention": w.strip().lower(), "optional": False, "evidence": w.strip()}
        for w in listing.split(",")]})


@pytest.fixture(autouse=True)
def no_real_llm():
    yield
    llm.set_fake(None)


def test_recipes_from_sheet():
    recipes = extract.recipes_from_sheet(sheet(), {"book:5": "Leeks and rice"})
    assert [r["recipe_id"] for r in recipes] == ["book:5", "lu:y"]
    book, lu = recipes
    assert book["name"] == "Leeks and rice" and len(book["lines"]) == 3
    assert book["lines"][0]["grams"] == 500 and book["lines"][2]["grams"] is None
    assert book["lines"][1]["sub_recipe_book_no"] == "9"
    assert lu["text"].startswith("Chickpeas")


def test_book_recipe_one_mention_per_line_and_sub_recipe_in_code():
    seen = []
    llm.set_fake(lambda p: (seen.append(p), fake_answer(p))[1])
    rec = extract.run(extract.recipes_from_sheet(sheet()), log=lambda m: None)[0]
    assert rec["recipe_id"] == "book:5" and rec["prompt_version"] == prompt.PROMPT_VERSION
    assert [i["line_no"] for i in rec["ingredients"]] == [1, 2, 3]
    lamb, rice, pepper = rec["ingredients"]
    assert lamb["mention"] == "lamb" and lamb["grams"] == 500 and lamb["evidence"] == "Lamb, cubed"
    assert rice["sub_recipe_book_no"] == 9 and rice["grams"] == 900  # built in code
    assert pepper["grams"] is None
    assert "Cooked rice" not in seen[0]  # the sub-recipe line is never sent to the LLM
    assert extract.problems(rec, extract.recipes_from_sheet(sheet())[0]) == []


def test_lu_list_mentions_are_on_line_one():
    llm.set_fake(fake_answer)
    rec = extract.run(extract.recipes_from_sheet(sheet()), log=lambda m: None)[1]
    assert rec["recipe_id"] == "lu:y" and len(rec["ingredients"]) == 6
    assert {i["line_no"] for i in rec["ingredients"]} == {1}
    assert all(i["grams"] is None for i in rec["ingredients"])
    assert rec["ingredients"][3]["mention"] == "tahini"


def test_made_up_evidence_is_caught_and_retried():
    calls = []

    def model(p):
        calls.append(p)
        if "Your previous answer had these problems" in p:
            return fake_answer(p.split("\n\nYour previous answer")[0])
        return json.dumps({"ingredients": [
            {"mention": "chickpeas", "optional": False, "evidence": "boiled chickpeas"}]})

    llm.set_fake(model)
    recipe = extract.recipes_from_sheet(sheet())[1]
    first = extract.to_record(recipe, json.loads(model(extract.prompt_for(recipe))))
    assert any("not in the text" in p for p in extract.problems(first, recipe))
    calls.clear()
    rec = extract.run([recipe], log=lambda m: None)[0]
    assert len(calls) == 2 and len(rec["ingredients"]) == 6
    assert extract.problems(rec, recipe) == []


def test_still_wrong_after_retry_is_kept_and_logged():
    llm.set_fake(lambda p: json.dumps({"ingredients": [
        {"line_no": 1, "mention": "lamb", "optional": False, "evidence": "Lamb, cubed"}]}))
    logs = []
    recipe = extract.recipes_from_sheet(sheet())[0]
    rec = extract.run([recipe], log=logs.append)[0]
    assert [i["line_no"] for i in rec["ingredients"]] == [1, 2]   # line 3 missing, kept as is
    assert any("line 3 is missing" in m for m in logs)


def test_extra_line_and_empty_mention_are_problems():
    recipe = extract.recipes_from_sheet(sheet())[0]
    answer = {"ingredients": [
        {"line_no": 1, "mention": "", "evidence": "Lamb, cubed"},
        {"line_no": 3, "mention": "pepper", "evidence": "Pepper"},
        {"line_no": 7, "mention": "salt", "evidence": "Salt"}]}
    found = extract.problems(extract.to_record(recipe, answer), recipe)
    assert "line 1: empty mention" in found
    assert "line 7 does not exist in this recipe" in found


def test_unparseable_answer_gives_an_empty_record():
    llm.set_fake(lambda p: "sorry, no JSON here")
    recipe = extract.recipes_from_sheet(sheet())[1]
    rec = extract.run([recipe], log=lambda m: None)[0]
    assert rec["ingredients"] == []
