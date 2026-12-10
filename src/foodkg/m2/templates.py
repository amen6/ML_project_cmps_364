"""The 50 question templates M2's training questions are made from.

    from foodkg.m2.templates import TEMPLATES, slots
    TEMPLATES[0]   # Template(template_id="lvl_01", type="level", text="How much {nutrient} ...")

12 level, 12 allergen, 13 suitability and 13 two-constraint templates (playbook S9). Slots:
``{dish}`` (every type), ``{nutrient}`` (level), ``{allergen}`` (allergen), ``{condition}``
(suitability) and ``{condition}`` + ``{allergen}`` (two-constraint). ``gen_questions.py``
paraphrases each one with the LLM (EN and AR), then fills the slots in code with training
dishes only.

The templates were written from the four question types alone, without looking at any test or
dev question (LEAKAGE rule 20).

Owner: Member 3. See README.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SLOT = re.compile(r"\{([a-z_]+)\}")

# Slots each question type needs.
TYPE_SLOTS: dict[str, frozenset[str]] = {
    "level": frozenset({"dish", "nutrient"}),
    "allergen": frozenset({"dish", "allergen"}),
    "suitability": frozenset({"dish", "condition"}),
    "two_constraint": frozenset({"dish", "condition", "allergen"}),
}
ID_PREFIX = {"level": "lvl", "allergen": "alg", "suitability": "suit", "two_constraint": "two"}


@dataclass(frozen=True)
class Template:
    template_id: str
    type: str
    text: str


def slots(text: str) -> list[str]:
    """Slot names in ``text``, in order, with repeats (``"{dish} {dish}"`` -> two)."""
    return SLOT.findall(text)


_TEXTS: dict[str, tuple[str, ...]] = {
    "level": (
        "How much {nutrient} is in {dish}?",
        "Is {dish} high in {nutrient}?",
        "Is {dish} low in {nutrient}?",
        "What is the {nutrient} level of {dish}?",
        "Does {dish} have a lot of {nutrient}?",
        "Is the {nutrient} content of {dish} low, medium or high?",
        "Would you say {dish} is rich in {nutrient}?",
        "How high is {dish} in {nutrient}?",
        "Is there much {nutrient} in {dish}?",
        "Rate the {nutrient} in {dish}: low, medium or high?",
        "I'm watching my {nutrient}. How much does {dish} have?",
        "Does {dish} contain only a little {nutrient}?",
    ),
    "allergen": (
        "Does {dish} contain {allergen}?",
        "Is there any {allergen} in {dish}?",
        "I am allergic to {allergen}. Can I eat {dish}?",
        "Is {dish} safe for someone with a {allergen} allergy?",
        "Is {dish} free of {allergen}?",
        "My child has a {allergen} allergy. Is {dish} OK for them?",
        "Does {dish} have {allergen} in it?",
        "Can {dish} cause a reaction in people allergic to {allergen}?",
        "Do any of the ingredients of {dish} contain {allergen}?",
        "Should someone who avoids {allergen} stay away from {dish}?",
        "Is {dish} made with {allergen}?",
        "Will I find {allergen} in {dish}?",
    ),
    "suitability": (
        "Is {dish} suitable for {condition}?",
        "Can someone with {condition} eat {dish}?",
        "Is {dish} a good choice with {condition}?",
        "I have {condition}. Is {dish} OK for me?",
        "Should people with {condition} avoid {dish}?",
        "Should people with {condition} limit {dish}?",
        "Is {dish} healthy for {condition}?",
        "My father has {condition}. Can he have {dish}?",
        "Is it fine to eat {dish} with {condition}?",
        "How often can a person with {condition} eat {dish}?",
        "Is {dish} bad for {condition}?",
        "Would a doctor tell someone with {condition} to avoid {dish}?",
        "Can I include {dish} in my diet if I have {condition}?",
    ),
    "two_constraint": (
        "I have {condition} and a {allergen} allergy. Can I eat {dish}?",
        "Is {dish} suitable for {condition} and free of {allergen}?",
        "Can someone with {condition} who is allergic to {allergen} eat {dish}?",
        "Is {dish} OK for {condition}, and does it contain {allergen}?",
        "My mother has {condition} and cannot eat {allergen}. Is {dish} safe for her?",
        "Does {dish} contain {allergen}, and is it fine with {condition}?",
        "Is {dish} a good choice for a person with {condition} and a {allergen} allergy?",
        "With {condition} and an allergy to {allergen}, should I avoid {dish}?",
        "Check {dish} for me: is it OK with {condition}, and does it have {allergen}?",
        "Is {dish} safe for {condition} and for people allergic to {allergen}?",
        "I'm allergic to {allergen} and I have {condition}. Is {dish} a problem?",
        "Can {dish} be eaten by someone with {condition} who avoids {allergen}?",
        "For {condition} and a {allergen} allergy, is {dish} fine to eat?",
    ),
}

TEMPLATES: tuple[Template, ...] = tuple(
    Template(f"{ID_PREFIX[qtype]}_{i:02d}", qtype, text)
    for qtype, texts in _TEXTS.items()
    for i, text in enumerate(texts, start=1)
)

# English and Arabic words for each nutrient, used to fill {nutrient}.
NUTRIENT_NAMES: dict[str, dict[str, tuple[str, ...]]] = {
    "fat": {"en": ("fat", "total fat"), "ar": ("الدهون", "الدهن")},
    "saturated_fat": {"en": ("saturated fat",), "ar": ("الدهون المشبعة",)},
    "sugars": {"en": ("sugar", "sugars"), "ar": ("السكر", "السكريات")},
    "salt": {"en": ("salt",), "ar": ("الملح",)},
}
