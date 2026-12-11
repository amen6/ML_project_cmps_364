"""demo/app.py on the toy graph with a fake LLM (no model, no gradio, no test question)."""

import importlib.util
import json
import sys

import pandas as pd
import pytest

from foodkg import llm
from foodkg.config import REPO_ROOT, path
from foodkg.data import arab
from foodkg.graph.io import load_graph
from foodkg.qa.link import link

spec = importlib.util.spec_from_file_location("demo_app", REPO_ROOT / "demo" / "app.py")
app = importlib.util.module_from_spec(spec)
sys.modules["demo_app"] = app           # dataclasses look the module up
spec.loader.exec_module(app)

ALIASES = pd.read_csv(path("aliases"))
TOY_ALIASES = pd.DataFrame(
    [("dish:arab:tabbouleh", "tabbouleh"), ("dish:arab:hummus", "hummus"),
     ("dish:arab:hummus", "حمص"), ("allergen:sesame", "sesame"), ("allergen:sesame", "سمسم"),
     ("allergen:gluten", "gluten"), ("cond:diabetes", "diabetes"), ("cond:diabetes", "السكري")],
    columns=["node_id", "alias"]).assign(lang="")


class AllergenFirst:
    def rank(self, question, paths):
        return sorted(((p, float("group" in p["text"])) for p in paths), key=lambda x: -x[1])


@pytest.fixture
def demo():
    rules = pd.DataFrame({"rule_id": ["r01"], "guideline": ["WHO sugars"]})
    return app.Demo(load_graph("toy"), AllergenFirst(), TOY_ALIASES, rules)


@pytest.fixture
def prompts():
    seen = []

    def fake(prompt):
        seen.append(prompt)
        return json.dumps({"verdict": "Contains", "reason": "Tahini [1].", "cited": [1, 2]})

    llm.set_fake(fake)
    yield seen
    llm.set_fake(None)


def test_an_answer_shows_only_the_cited_facts_with_their_sources(demo, prompts):
    verdict, sentence, rows = demo.ask("Does hummus contain sesame?")
    assert (verdict, sentence) == ("contains", "Tahini [1].")
    assert [r[0] for r in rows] == ["1", "2"]
    assert rows[0][2] == ("Recipe, read by the LLM: toy recipe 2; "
                          "Allergen map, by hand (EU Annex II groups)")
    assert '"may contain", "does not contain"' in prompts[0]


def test_predicted_facts_get_the_badge(demo, prompts):
    g = demo.graph
    mc = g.edges["relation"] == "may_contain"
    g.edges.loc[mc, "tail"] = "ing:900001"                       # bulgur: gluten, M1's guess
    rows = demo.ask("Does hummus contain gluten?")[2]
    badge = {r[1]: r[3] for r in rows}
    assert all((b == "PREDICTED") == ("(predicted)" in text) for text, b in badge.items())
    assert "PREDICTED" in badge.values()
    assert any("Predicted by M1" in r[2] for r in rows)


def test_the_dropdowns_fill_in_what_the_question_does_not_name(demo, prompts):
    q = demo.full_question("Can I eat hummus?", "cond:diabetes", "allergen:sesame")
    assert q == "Can I eat hummus? (for someone with diabetes with an allergy to sesame)"
    assert demo.full_question("Is hummus ok for diabetes?", "cond:diabetes", "") == \
        "Is hummus ok for diabetes?"
    ar = link(demo.full_question("هل آكل حمص؟", "cond:diabetes", "allergen:sesame"), TOY_ALIASES)
    assert app.question_type(ar) == "two_constraint"


def test_nothing_asked_calls_no_llm(demo, prompts):
    assert demo.ask("  ")[2] == [] and demo.ask("Tell me about hummus")[0] == ""
    assert prompts == []


@pytest.mark.parametrize(("question", "qtype"), list(zip(
    app.EXAMPLES, ("level", "allergen", "suitability", "two_constraint"), strict=True)))
def test_examples_are_about_training_dishes(question, qtype):
    found = link(question, ALIASES)
    assert found["dish"].removeprefix("dish:arab:") in arab.split()["train"]
    assert app.question_type(found) == qtype


def test_every_dropdown_choice_is_found_by_the_linker():
    """The names the demo adds to a question come from aliases.csv, in both languages."""
    first_ar = ALIASES[ALIASES["lang"] == "ar"].drop_duplicates("node_id").set_index(
        "node_id")["alias"]
    for kind, choices in (("condition", app.CONDITION_CHOICES), ("allergen",
                                                                 app.ALLERGEN_CHOICES)):
        for _, node in choices[1:]:
            en = node.split(":")[1].replace("_", " ")
            assert link(f"kafta ({en})", ALIASES)[kind] == node
            assert link(f"كفتة ({first_ar[node]})", ALIASES)[kind] == node


def test_ui_builds(demo):
    pytest.importorskip("gradio")
    assert app.build_ui(demo) is not None
