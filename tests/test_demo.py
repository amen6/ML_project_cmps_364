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


def test_verdict_badges_are_coloured_per_part():
    two = app.verdict_html("Limit | contains")
    assert two.count("<span") == 2 and app.AMBER in two and app.RED in two
    assert app.GREEN in app.verdict_html("fine") and app.verdict_html("") == ""
    assert app.GREY in app.verdict_html("I don't know")


def test_the_answer_graph_highlights_the_cited_facts(demo, prompts):
    r = demo.ask_full("Does hummus contain sesame?")
    svg = demo.answer_graph(r)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert svg.count('stroke="#ff7a1a"') >= 2                  # the two cited paths
    assert "Hummus" in svg or "hummus" in svg
    result, graph, facts = demo.ask_ui("Does hummus contain sesame?")
    assert app.RED in result and "Tahini [1]." in result and svg in graph
    assert facts.count("<tr>") == 3                              # header + 2 cited facts


def test_explore_shows_a_dish_neighbourhood(demo):
    view = demo.explore("dish:arab:hummus")
    assert "<td>contains</td>" in view and "<td>in group</td>" in view
    assert view.count("<rect") >= 3
    assert demo.explore("") == ""
    assert ("dish:arab:hummus" in [n for _, n in demo.arab_dishes()])


def test_graph_names_are_escaped(demo):
    g = demo.graph
    g.nodes.loc["dish:arab:hummus", "name"] = "Hummus <b>&</b>"
    svg = app.graph_svg(g, app.dish_edge_ids(g, "dish:arab:hummus"))
    assert "<b>" not in svg and "&lt;b&gt;" in svg


def test_candidates_spread_over_types_languages_and_dishes():
    pool = [{"question": f"q{i}", "type": t, "lang": lang, "dish": f"d{i % 7}"}
            for i, (t, lang) in enumerate([(t, lang) for t in ("level", "allergen",
                                           "suitability", "two_constraint")
                                           for lang in ("en", "ar")] * 5)]
    got = app.pick_candidates(pool, 16, seed=1)
    assert len(got) == 16
    cells = {(q["type"], q["lang"]) for q in got}
    assert len(cells) == 8
    assert len({q["dish"] for q in got[:7]}) == 7                # new dishes first


def test_answered_right_needs_the_reference_and_its_cited_facts(demo, prompts):
    rules = demo.rules.assign(condition="", nutrient="", level="", relation="").to_dict("records")
    q = {"type": "allergen", "dish": "dish:arab:hummus", "nutrient": None, "condition": None,
         "allergen": "allergen:sesame", "verdict": "contains"}
    assert app.answered_right(demo.ask_full("Does hummus contain sesame?"), q, rules)
    assert not app.answered_right(demo.ask_full("Does hummus contain sesame?"),
                                  {**q, "verdict": "does not contain"}, rules)


def test_tested_examples_are_about_training_dishes():
    """demo/examples.json (made in Colab with --make-examples): training dishes only."""
    tested = app.load_examples()
    if not tested:
        pytest.skip("demo/examples.json not made yet")
    train = set(arab.split()["train"])
    for q in tested:
        found = link(q["question"], ALIASES)
        assert found["dish"].removeprefix("dish:arab:") in train, q["question"]
        assert app.question_type(found) == q["type"], q["question"]


def test_explore_marks_what_m1_removed_and_added(demo):
    g = demo.graph
    e = g.edges
    first = e.index[(e["head"] == "dish:arab:hummus") & (e["relation"] == "contains")][0]
    removed = e.loc[[first]].assign(status="removed", tail="ing:900003",
                                    edge_id="e_removed0001")
    added = e.loc[[first]].assign(source="m1", status="predicted", tail="ing:900001",
                                  edge_id="e_added000001")
    full = app.Graph(g.nodes, pd.concat([e, removed, added], ignore_index=True))
    d = app.Demo(g, demo.ranker, demo.aliases, demo.rules, full=full)
    view = d.explore("dish:arab:hummus")
    assert "removed by M1" in view and 'text-decoration="line-through"' in view
    assert "M1 guess" in view and "stroke-dasharray" in view


def test_the_facts_overrule_a_misread_verdict(demo):
    """The fake model says "does not contain" while the facts say "contains": the badge shows
    the facts' verdict and the check says the model disagrees."""
    llm.set_fake(lambda p: json.dumps({"verdict": "does not contain", "reason": "No sesame.",
                                       "cited": [1]}))
    try:
        r = demo.ask_full("Does hummus contain sesame?")
        assert r["facts_verdict"] == "contains" and r["agrees"] is False
        assert r["shown"] == "contains" and r["verdict"] == "does not contain"
        badge = demo.ask_ui("Does hummus contain sesame?")[0]
        assert app.RED in badge and "the facts in the graph give" in badge
    finally:
        llm.set_fake(None)


def test_a_right_answer_gets_the_check_mark(demo, prompts):
    r = demo.ask_full("Does hummus contain sesame?")
    assert r["agrees"] is True and "agrees with the facts" in app.check_html(r)


def test_cards_escape_text_but_keep_pills():
    html_ = app.table_html(["A"], [["x < y" + app.pill("M1 guess")]])
    assert "x &lt; y" in html_ and "<span" in html_
    assert app.card("t", "") == "" and "fk-card" in app.card("t", "<b>x</b>")
    assert "Random tested" in app.result_html({"verdict": "", "reason": "", "shown": ""})
