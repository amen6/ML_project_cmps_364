"""foodkg.eval.testset2: the sampler, the references, and the committed test set 2."""

import json
import random

import pandas as pd
import pytest

from foodkg import verdict
from foodkg.config import REPO_ROOT, path
from foodkg.data import arab
from foodkg.eval import testset2

TEST2 = REPO_ROOT / "data" / "test2" / "questions.jsonl"
TEST1 = REPO_ROOT / "data" / "test" / "questions.jsonl"


def test_balanced_sample_keeps_every_verdict_under_the_cap():
    items = [{"reference_verdict": "a"}] * 30 + [{"reference_verdict": "b"}] * 5
    got = testset2.balanced_sample(items, 20, random.Random(0))
    counts = pd.Series([g["reference_verdict"] for g in got]).value_counts()
    assert counts.max() <= int(0.6 * len(got)) and len(got) == 12  # 7 a + 5 b, shrunk


def test_condition_reference_is_the_worst_rule_that_fires():
    rules = [{"rule_id": "r1", "condition": "x", "nutrient": "salt", "level": "medium",
              "relation": "limit_for"},
             {"rule_id": "r2", "condition": "x", "nutrient": "salt", "level": "high",
              "relation": "avoid_for"}]
    assert testset2.reference_condition({"salt": "high"}, rules, "x")[0] == "avoid"
    assert testset2.reference_condition({"salt": "medium"}, rules, "x")[0] == "limit"
    assert testset2.reference_condition({"salt": "low"}, rules, "x") == (
        "fine", "no rule for this condition fires")


@pytest.mark.skipif(not (TEST1.exists() and TEST2.exists()), reason="test files hidden")
def test_test2_is_new_valid_and_reproducible():
    text = dict(dtype=str, keep_default_na=False)
    q1 = [json.loads(line) for line in open(TEST1, encoding="utf-8")]
    q2 = [json.loads(line) for line in open(TEST2, encoding="utf-8")]
    old = {(q["type"], q["dish"], q["nutrient"], q["condition"], q["allergen"]) for q in q1}
    assert not [q for q in q2 if (q["type"], q["dish"], q["nutrient"], q["condition"],
                                  q["allergen"]) in old]
    nutrients = pd.read_csv(path("arab_dish_nutrients"), **text)
    rules = pd.read_csv(path("rules"), **text).to_dict("records")
    table = pd.read_csv(REPO_ROOT / "data" / "test" / "allergen_table.csv", **text)
    dishes = arab.split()["test"]
    lv = testset2.lu_levels(nutrients, dishes)
    assert testset2.check_against_test1(q1, lv, rules, table) == []
    again = testset2.build(q1, nutrients, rules, table, pd.read_csv(path("aliases"), **text),
                           dishes, 40, 2026)
    assert again == q2                                       # the committed file, exactly
    assert {q["type"] for q in q2} == set(verdict.QUESTION_TYPES)
