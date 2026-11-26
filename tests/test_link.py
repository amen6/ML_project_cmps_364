"""Tests for foodkg.qa.normalize and foodkg.qa.link (Member 3, S5).

Uses the real aliases.csv (a hand-made input in the repository, not data from Drive) plus a
tiny hand-made alias table for the matching rules.
"""

import pandas as pd
import pytest

from foodkg.config import path
from foodkg.qa.link import NUTRIENT_WORDS, link
from foodkg.qa.normalize import normalize


@pytest.fixture(scope="module")
def aliases():
    return pd.read_csv(path("aliases"))


# ---------------------------------------------------------------- normalize


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Tabbouleh", "tabbouleh"),
        ("تبولة", "تبوله"),  # ة -> ه
        ("التَّبُّولَةُ", "التبوله"),  # diacritics and shadda dropped
        ("فلافـــل", "فلافل"),  # tatweel dropped
        ("أرضي إبريق آمن ٱلـ", "ارضي ابريق امن ال"),  # alef forms -> ا
        ("مستشفى", "مستشفي"),  # ى -> ي
        ("مؤمن", "مومن"),  # ؤ -> و
        ("مسائل", "مسايل"),  # ئ -> ي
        ("حَمّصٌ", "حمص"),  # tanween
        ("Is it OK?", "is it ok"),
        ("هل هو صحي؟ نعم، طبعاً!", "هل هو صحي نعم طبعا"),  # Arabic punctuation
        ("Himmos b'tehineh", "himmos b tehineh"),
        ("  kibbeh-bil   saniyeh  ", "kibbeh bil saniyeh"),
        ("", ""),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_normalize_is_idempotent():
    for s in ["هل التَّبولة مناسبة؟", "Kibbeh, bil-saniyeh!", "مُجَدَّرَة"]:
        assert normalize(normalize(s)) == normalize(s)


# ---------------------------------------------------------------- tricky dish names


@pytest.mark.parametrize(
    "question, dish",
    [
        ("Is tabouli OK for me?", "tabbouleh"),
        ("هل التبوله صحية؟", "tabbouleh"),
        ("tabbouleh", "tabbouleh"),
        ("Does houmous have sesame?", "hummus_bi_tahini"),
        ("hommos", "hummus_bi_tahini"),
        ("الحمص بالطحينه", "hummus_bi_tahini"),
        ("مجدره", "mujaddara"),
        ("mjadra", "mujaddara"),
        ("MUJADARA?", "mujaddara"),
        ("is kibbeh bil sanieh fatty", "kibbeh_bil_saniyeh"),
        ("ورق عنب", "warak_enab"),
        ("waraq inab", "warak_enab"),
        ("fatayer sabanekh", "fatayer_sabanekh"),
        ("هل فتة الحمص فيها حليب", "fatteh_hummus"),  # longer alias beats حمص
        ("كبة بطاطا", "kibbet_batata"),  # longer alias beats كبة
        ("شاورما دجاج", "shawarma_djej"),  # longer alias beats شاورما
        ("فَلافِل", "falafel"),
        ("baba ghanoush", "baba_ghanouj"),
        ("loubia bil zet", "loubieh_bi_zeit"),
        ("is foul mudamas salty", "foul_mudammas"),  # misspelled: fuzzy match
    ],
)
def test_tricky_dish_names(aliases, question, dish):
    assert link(question, aliases)["dish"] == f"dish:arab:{dish}"


def test_fuzzy_match_reports_its_score(aliases):
    r = link("is foul mudamas salty", aliases)
    (alias, node, score) = [m for m in r["matches"] if m[1] == r["dish"]][0]
    assert 90 <= score < 100


# ---------------------------------------------------------------- conditions, allergens, nutrients


def test_diabetes_in_arabic_is_a_condition_not_a_nutrient(aliases):
    r = link("مرضى السكري", aliases)
    assert r["condition"] == "cond:diabetes"
    assert r["nutrient"] is None


def test_blood_sugar_is_diabetes_not_the_sugar_nutrient(aliases):
    r = link("is it good for my blood sugar", aliases)
    assert r["condition"] == "cond:diabetes"
    assert r["nutrient"] is None


def test_salty_is_salt(aliases):
    assert link("is it salty", aliases)["nutrient"] == "salt"


@pytest.mark.parametrize(
    "question, nutrient",
    [
        ("how much saturated fat is in falafel", "saturated_fat"),
        ("هل الدهون المشبعة عالية في الفلافل", "saturated_fat"),
        ("is falafel high in fat", "fat"),
        ("كم الدهون في الفلافل", "fat"),
        ("does baklava have a lot of sugar", "sugars"),
        ("هل فيها سكر", "sugars"),
        ("is it salty", "salt"),
        ("كمية الملح", "salt"),
    ],
)
def test_nutrients(aliases, question, nutrient):
    assert link(question, aliases)["nutrient"] == nutrient


def test_full_question(aliases):
    r = link("هل التبولة مناسبة لمرضى السكري؟", aliases)
    assert r["dish"] == "dish:arab:tabbouleh"
    assert r["condition"] == "cond:diabetes"
    assert r["allergen"] is None
    assert r["nutrient"] is None
    assert all(score == 100 for _, _, score in r["matches"])


def test_allergen(aliases):
    r = link("does hummus contain sesame", aliases)
    assert r["dish"] == "dish:arab:hummus_bi_tahini"
    assert r["allergen"] == "allergen:sesame"


def test_shellfish_is_crustaceans(aliases):
    assert link("I am allergic to shellfish", aliases)["allergen"] == "allergen:crustaceans"


@pytest.mark.parametrize(
    "question, key, node",
    [
        ("ورق عنب للقلب", "condition", "cond:heart_disease"),  # ل + القلب
        ("شاورما دجاج للضغط", "condition", "cond:high_blood_pressure"),
        ("هل هو مناسب لمريض قلب", "condition", "cond:heart_disease"),  # prefix on 1st word
        ("هل هو مناسب لورق عنب", "dish", "dish:arab:warak_enab"),
        ("بالسمسم", "allergen", "allergen:sesame"),  # ب + السمسم
        ("وفلافل", "dish", "dish:arab:falafel"),
    ],
)
def test_arabic_attached_prefixes(aliases, question, key, node):
    assert link(question, aliases)[key] == node


@pytest.mark.parametrize(
    "question, nutrient", [("بالملح", "salt"), ("للدهون", "fat"), ("بالسكر", "sugars")]
)
def test_arabic_prefixes_on_nutrient_words(aliases, question, nutrient):
    assert link(question, aliases)["nutrient"] == nutrient


@pytest.mark.parametrize(
    "question, dish",
    [("بامية", "bamieh_bi_zeit"), ("فلافل", "falafel"), ("كبة", "kibbeh_bil_saniyeh")],
)
def test_words_starting_with_a_prefix_letter_still_match_as_written(aliases, question, dish):
    assert link(question, aliases)["dish"] == f"dish:arab:{dish}"


@pytest.mark.parametrize(
    "question", ["رز بحليب", "Potato egg salad", "سمك مشوي مع صلصة حرة", "Sugar cookies"]
)
def test_words_of_the_dish_name_are_not_reused(aliases, question):
    r = link(question, aliases)
    assert r["dish"] is not None
    assert r["allergen"] is None and r["condition"] is None and r["nutrient"] is None


def test_allergen_outside_the_dish_name_still_links(aliases):
    r = link("does potato egg salad contain sesame", aliases)
    assert r["dish"] == "dish:arab:salatet_batata_bi_bayd"
    assert r["allergen"] == "allergen:sesame"


@pytest.mark.parametrize("question", ["what is the weather today", "hello", "is it salty", ""])
def test_no_dish_gives_none(aliases, question):
    assert link(question, aliases)["dish"] is None


# ---------------------------------------------------------------- matching rules (tiny table)


TINY = pd.DataFrame(
    [
        ("dish:arab:kibbeh_bil_saniyeh", "kibbeh", "en"),
        ("dish:arab:kibbet_batata", "potato kibbeh", "en"),
        ("cond:diabetes", "blood sugar", "en"),
        ("allergen:tree_nuts", "nuts", "en"),
        ("allergen:peanuts", "peanuts", "en"),
    ],
    columns=["node_id", "alias", "lang"],
)


def test_longest_alias_wins():
    assert link("is potato kibbeh ok", TINY)["dish"] == "dish:arab:kibbet_batata"
    assert link("is kibbeh ok", TINY)["dish"] == "dish:arab:kibbeh_bil_saniyeh"


def test_alias_must_match_whole_tokens():
    # "nuts" is inside "peanuts" but is not a token of the question
    assert link("does it have peanuts", TINY)["allergen"] == "allergen:peanuts"


def test_fuzzy_only_when_no_exact_dish():
    r = link("kibbeh or potato kibbe", TINY)  # exact "kibbeh" found: no fuzzy pass
    assert r["dish"] == "dish:arab:kibbeh_bil_saniyeh"
    assert [m[2] for m in r["matches"]] == [100.0]


def test_fuzzy_threshold():
    assert link("potato kibeh", TINY, fuzzy_threshold=90)["dish"] == "dish:arab:kibbet_batata"
    assert link("potato kibeh", TINY, fuzzy_threshold=100)["dish"] is None


def test_nutrient_words_cover_every_nutrient():
    from foodkg.levels import NUTRIENTS

    assert set(NUTRIENT_WORDS) == set(NUTRIENTS)
