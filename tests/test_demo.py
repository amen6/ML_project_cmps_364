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
SESAME = {"question": "Does hummus contain sesame?", "type": "allergen", "lang": "en",
          "dish": "dish:arab:hummus", "verdict": "contains"}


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
    card = demo.ask_ui("Does hummus contain gluten?")            # M1's fact is marked on screen
    assert "🤖 M1 prediction" in card and "fk-guess" in card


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


def test_the_placeholders_are_the_examples():
    """The question box cycles through EXAMPLES only (training dishes, LEAKAGE rule 20)."""
    assert app.TIPS == list(app.EXAMPLES)
    assert all(json.dumps(q, ensure_ascii=False) in app.JS for q in app.EXAMPLES)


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


def test_theme_survives_the_analytics_check_of_launch():
    gr = pytest.importorskip("gradio")
    from gradio import utils

    mine = app.theme().to_dict()            # what launch() does in Colab, where analytics are on
    assert not any(mine == built_in.to_dict() for built_in in utils.BUILT_IN_THEMES.values())
    assert isinstance(app.theme(), gr.themes.Soft)


def test_verdict_stickers_are_coloured_per_part():
    two = app.verdict_html("Limit | contains", ["🩸 Diabetes", "🥯 Sesame"])
    assert two.count('class="fk-stk ') == 2 and app.AMBER in two and app.RED in two
    assert "🩸 Diabetes" in two and "🥯 Sesame" in two
    assert app.GREEN in app.verdict_html("fine") and app.verdict_html("") == ""
    assert app.GREY in app.verdict_html("I don't know")
    assert "fk-stk-face" in two and app.CONFETTI in app.verdict_html("low")   # good: confetti
    assert app.CONFETTI not in two


def test_topics_name_what_each_part_is_about():
    ent = {"nutrient": "saturated_fat", "condition": "cond:high_blood_pressure",
           "allergen": "allergen:tree_nuts"}
    assert app.topics({"type": "level", "entities": ent}) == ["🥓 Saturated fat"]
    assert app.topics({"type": "two_constraint", "entities": ent}) == [
        "💓 High blood pressure", "🌰 Tree nuts"]
    assert app.topics({"type": None, "entities": {}}) == []


def test_the_answer_graph_highlights_the_cited_facts(demo, prompts):
    r = demo.ask_full("Does hummus contain sesame?")
    svg = demo.answer_graph(r)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert svg.count(f'stroke="{app.HOT}"') >= 2                 # the two cited paths
    assert "Hummus" in svg or "hummus" in svg
    card = demo.ask_ui("Does hummus contain sesame?")
    assert app.RED in card and 'Tahini <b class="fk-cite">1</b>.' in card and svg in card
    assert card.count('<li class="fk-fact') == len(r["paths"])   # the five facts given
    assert card.count('<li class="fk-fact fk-on"') == 2          # the two cited ones lit
    assert "🏷️ Allergen map" in card and "📖 Recipe · toy recipe 2" in card
    assert "🍽️ hummus · <span dir=\"rtl\">حمص</span>" in card    # the dish, both names


def test_graph_names_are_escaped(demo):
    g = demo.graph
    g.nodes.loc["dish:arab:hummus", "name"] = "Hummus <b>&</b>"
    ids = g.edges.loc[g.edges["head"] == "dish:arab:hummus", "edge_id"]
    svg = app.graph_svg(g, ids)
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


def test_the_graph_marks_what_m1_removed_and_added(demo):
    g = demo.graph
    e = g.edges
    first = e.index[(e["head"] == "dish:arab:hummus") & (e["relation"] == "contains")][0]
    removed = e.loc[[first]].assign(status="removed", tail="ing:900003",
                                    edge_id="e_removed0001")
    added = e.loc[[first]].assign(source="m1", status="predicted", tail="ing:900001",
                                  edge_id="e_added000001")
    full = app.Graph(g.nodes, pd.concat([e, removed, added], ignore_index=True))
    svg = app.graph_svg(full, [e.loc[first, "edge_id"], "e_removed0001", "e_added000001"])
    assert "removed by M1" in svg and 'text-decoration="line-through"' in svg
    assert "M1 guess" in svg and "stroke-dasharray" in svg


def test_the_facts_overrule_a_misread_verdict(demo):
    """The fake model says "does not contain" while the facts say "contains": the sticker shows
    the facts' verdict and the check says the model disagrees."""
    llm.set_fake(lambda p: json.dumps({"verdict": "does not contain", "reason": "No sesame.",
                                       "cited": [1]}))
    try:
        r = demo.ask_full("Does hummus contain sesame?")
        assert r["facts_verdict"] == "contains" and r["agrees"] is False
        assert r["shown"] == "contains" and r["verdict"] == "does not contain"
        card = demo.ask_ui("Does hummus contain sesame?")
        assert app.RED in card and "the graph facts give" in card
    finally:
        llm.set_fake(None)


def test_a_right_answer_gets_the_check_mark(demo, prompts):
    r = demo.ask_full("Does hummus contain sesame?")
    assert r["agrees"] is True and "The graph agrees" in app.check_html(r)


def test_the_card_for_each_kind_of_question(demo, prompts):
    assert demo.ask_ui("") == demo.result_html(demo.ask_full(""))
    assert "Type a question first" in demo.ask_ui("   ")
    assert demo.ask_ui("Tell me about hummus") == app.HINT        # nothing asked: a hint
    card = demo.ask_ui("Is pizza high in fat?")                    # no dish: I don't know
    assert card == app.NOT_FOUND and app.GREY in card and "not in our graph" in card
    assert prompts == []                       # no graph facts: the LLM is not even asked
    assert demo.ask_full("Is pizza high in fat?")["shown"] == "I don't know"
    assert app.EMPTY.count("roll the dice") == 1


def test_an_error_shows_a_friendly_card(demo):
    class Broken:
        def rank(self, question, paths):
            raise RuntimeError("GPU fell over")

    broken = app.Demo(demo.graph, Broken(), TOY_ALIASES, demo.rules)
    assert broken.ask_ui("Does hummus contain sesame?") == app.OOPS


def test_answers_are_remembered_and_the_dice_gets_only_right_ones(demo, prompts):
    demo.warm_up([SESAME, {**SESAME, "question": "Is there sesame in hummus?",
                           "verdict": "does not contain"}])
    assert demo.tested == [SESAME]                                 # the wrong one is left out
    assert len(prompts) == 2
    demo.ask_ui(SESAME["question"])                                # remembered: no new call
    assert len(prompts) == 2
    assert {demo.pick() for _ in range(3)} == {SESAME["question"]}


def test_the_dice_shows_every_question_before_repeating(demo):
    demo.tested = [{"question": f"q{i}"} for i in range(5)]
    assert sorted(demo.pick() for _ in range(5)) == [f"q{i}" for i in range(5)]
    assert app.Demo(demo.graph, demo.ranker, TOY_ALIASES, demo.rules).pick() in app.EXAMPLES


def test_sentences_get_citation_bubbles_and_stay_escaped():
    s = app.sentence_html("Salt <high> [1] and [2, 3].")
    assert "&lt;high&gt;" in s and s.count('class="fk-cite"') == 3
    assert ' dir=rtl' in app.sentence_html("الكفتة غنية بالملح [1].")
    assert app.sentence_html("肾功能问题可能影响乳制品的处理能力。") == ""   # Qwen's drift


def test_a_remembered_answer_never_waits_for_the_pipeline(demo, prompts):
    first = demo.ask_ui(SESAME["question"])
    with demo._lock:                                   # as if the LLM were writing another
        assert demo.ask_ui(SESAME["question"]) == first
    assert len(prompts) == 1


def test_the_thinking_card_counts_seconds():
    assert 'class="fk-timer"' in app.thinking_html() and "fkT" in app.JS


# --------------------------------------------------------------------------- the QR code
def test_reed_solomon_matches_the_textbook_example():
    """HELLO WORLD, version 1-M: the error-correction codewords of the QR standard tutorial."""
    data = [32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236, 17, 236, 17]
    assert app._rs_remainder(data, 10) == [196, 35, 39, 119, 235, 215, 231, 226, 93, 23]


def test_qr_data_codewords_follow_the_standard():
    ver, words = app._qr_codewords(b"a")
    assert ver == 1 and words[:16] == [64, 22, 16] + [236, 17] * 6 + [236]   # mode, count, data
    assert len(words) == 26                                        # 16 data + 10 ECC
    assert app._qr_codewords(b"https://c5b4457b0f6c07328c.gradio.live/")[0] == 3
    with pytest.raises(ValueError):
        app._qr_codewords(b"x" * 107)


def _format_bits(m):
    """The 15 format bits around the top-left finder, read back: down column 8 (rows 0-5, 7,
    8), then along row 8 (columns 7, 5, 4, 3, 2, 1, 0)."""
    cells = [(y, 8) for y in (0, 1, 2, 3, 4, 5, 7, 8)] + [(8, x) for x in (7, 5, 4, 3, 2, 1, 0)]
    return sum(m[y][x] << i for i, (y, x) in enumerate(cells))


@pytest.mark.parametrize("url", ["http://127.0.0.1:7860/",
                                 "https://c5b4457b0f6c07328c.gradio.live/"])
def test_qr_has_finders_timing_and_valid_format_bits(url):
    m = [[int(v) for v in row] for row in app.qr_matrix(url)]
    n = len(m)
    finder = [[1] * 7, [1, 0, 0, 0, 0, 0, 1]] + [[1, 0, 1, 1, 1, 0, 1]] * 3 + [
        [1, 0, 0, 0, 0, 0, 1], [1] * 7]
    for x0, y0 in ((0, 0), (n - 7, 0), (0, n - 7)):
        assert [row[x0:x0 + 7] for row in m[y0:y0 + 7]] == finder
    assert [m[6][i] for i in range(8, n - 8)] == [(i + 1) % 2 for i in range(8, n - 8)]
    bits = _format_bits(m) ^ 0x5412
    data, rem = bits >> 10, bits >> 10
    for _ in range(10):
        rem = (rem << 1) ^ ((rem >> 9) * 0x537)
    assert bits == (data << 10 | rem)                              # BCH check holds
    assert data >> 3 == 0                                          # error correction level M
    assert m == [[int(v) for v in row] for row in app.qr_matrix(url, data & 7)]


def test_qr_card_only_for_a_link():
    assert app.qr_card("") == "" and app.qr_card("about:blank") == ""
    assert app.qr_card("https://" + "x" * 120) == ""               # too long: no card
    card = app.qr_card("https://c5b4457b0f6c07328c.gradio.live/")
    assert card.startswith('<div class="fk-qr"><svg') and "Scan me" in card


@pytest.fixture
def demo2():
    """The demo with v2 beside v1 (v2's graph: the toy graph, complete facts)."""
    rules = pd.DataFrame({"rule_id": ["r01"], "guideline": ["WHO sugars"], "condition": [""],
                          "nutrient": [""], "level": [""], "relation": [""]})
    g = load_graph("toy")
    return app.Demo(g, AllergenFirst(), TOY_ALIASES, rules, v2_graph=g,
                    v2_cfg=app.v2sys.Config(complete_facts=True))


def test_v2_answers_beside_v1(demo2, prompts):
    r = demo2.ask_full("Does hummus contain sesame?")
    assert r["v2"]["verdict"] == "contains" and r["v2"]["facts"]
    card = demo2.result_html(r)
    assert "v1 · the language model" in card and "v2 · the rule table" in card
    assert "v1 and v2 agree" in card and "What v2 read" in card


def test_the_card_says_when_v1_and_v2_differ(demo2):
    llm.set_fake(lambda p: json.dumps({"verdict": "does not contain", "reason": "No.",
                                       "cited": [1]}))
    try:
        card = demo2.result_html(demo2.ask_full("Does hummus contain sesame?"))
        assert "They differ" in card
    finally:
        llm.set_fake(None)


def test_the_v1_vs_v2_dice_keeps_only_questions_v1_misses(demo2):
    llm.set_fake(lambda p: json.dumps({"verdict": "does not contain", "reason": "No.",
                                       "cited": [1]}))
    try:
        demo2.find_slips([{"question": "Does hummus contain sesame?", "type": "allergen",
                           "reference_verdict": "contains"},
                          {"question": "Does hummus contain gluten?", "type": "allergen",
                           "reference_verdict": "does not contain"}])
    finally:
        llm.set_fake(None)
    assert [q["question"] for q in demo2.slips] == ["Does hummus contain sesame?"]
    assert demo2.pick_slip() == "Does hummus contain sesame?"


def test_slip_pool_is_clean_training_dish_questions():
    pool = app.slip_pool()
    if not pool:
        pytest.skip("data/val/questions.jsonl not there")
    train = set(arab.split()["train"])
    assert all(q["dish"].removeprefix("dish:arab:") in train for q in pool)
    assert all(not any(c.isdigit() for c in q["question"]) for q in pool)
    assert {q["type"] for q in pool} <= {"suitability", "two_constraint"}


def test_without_a_gpu_v2_still_answers(demo2, monkeypatch):
    def offline(*_a, **_k):
        raise app.LLMOffline("no GPU")

    monkeypatch.setattr(llm, "_run_backend", offline)
    monkeypatch.setattr(llm, "_cache_read", lambda key: None)        # nothing cached
    llm.set_fake(None)
    r = demo2.ask_full("Does hummus contain sesame?")
    assert r["offline"] and r["v2"]["verdict"] == "contains"
    card = demo2.result_html(r)
    assert "Offline in this session" in card and "v2 · the rule table" in card
