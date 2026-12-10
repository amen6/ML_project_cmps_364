"""The extraction prompts (playbook J13). Two kinds of recipe, two prompts; both ask for JSON only.

- book recipe: the lines are already one ingredient each, with grams typed from the photos. The
  LLM only names the food on each line; ``line_no`` and grams stay with the code (grams come from
  the sheet, never from the LLM). Lines that call another book recipe are not sent at all.
- LU list: free text (F1000Res 2020;9:1254 Table 1). The LLM splits it into ingredient mentions
  following the LU conventions of docs/DATA_CONTRACTS.md §3; every mention is on line 1.

Bump PROMPT_VERSION whenever a prompt changes: it is written into every arab_extracted record,
and the LLM disk cache keys on the prompt text, so a new version is a new run.
Owner: Member 1.
"""

from __future__ import annotations

PROMPT_VERSION = "v2"   # v2: no grams on book lines; no food examples in the LU prompt

SYSTEM = (
    "You extract ingredients from recipes for a food composition database. "
    "Answer with one JSON object and nothing else."
)

_NAMING = (
    "For each ingredient give `mention`: the plain name of the food as a food composition "
    "table would list it. Keep words that change the food itself (dried, cooked, canned, "
    "ground, juice, paste, oil, whole, sauce, fresh), drop preparation words (chopped, cubed, "
    "sliced, minced, shredded, cut, crushed, melted, heated, boiling, washed, to taste) and "
    "amounts."
)
# Food examples only for book recipes, where the LLM names one given line at a time. In v1 the
# LU prompt had them too, and Qwen added "tahini" and "laban" to LU lists that do not name them.
_BOOK_EXAMPLES = (
    " Examples: \"Lamb, cubed\" -> \"lamb\"; \"Onions, chopped\" -> \"onion\"; "
    "\"Tomato Juice\" -> \"tomato juice\"; \"Dry chickpeas\" -> \"dried chickpeas\"; "
    "\"Tehineh\" -> \"tahini\"; \"Burghol\" -> \"bulgur\"; \"Laban\" -> \"yogurt\"."
)


def book_prompt(dish: str, lines: list[dict]) -> str:
    """Prompt for a book recipe. ``lines``: dicts with line_no, grams and ingredient_text (the
    lines that call another recipe are left out by the caller)."""
    shown = "\n".join(f"line {ln['line_no']}: {ln['ingredient_text']}" for ln in lines)
    return (
        f"Recipe: {dish}\n"
        f"Each line below is exactly one ingredient, printed in a 1970 Lebanese cookbook.\n\n"
        f"{shown}\n\n"
        f"{_NAMING}{_BOOK_EXAMPLES}\n"
        "Give exactly one entry per line, in the same order. Use the line numbers exactly as "
        "shown above, even where a number is skipped. `evidence` is the text after "
        "\"line N: \" copied exactly, character for character. `optional` is true only if the "
        "line says it is optional.\n\n"
        'Answer: {"ingredients": [{"line_no": 1, "mention": "...", "optional": false, '
        '"evidence": "..."}]}'
    )


def lu_prompt(dish: str, text: str) -> str:
    """Prompt for a Lebanese University ingredient list (one free-text list per test dish)."""
    return (
        f"Dish: {dish}\n"
        f"Ingredient list (as printed in a scientific paper):\n{text}\n\n"
        "Split this list into its ingredients. Rules:\n"
        "- Give only foods that are written in this list. Never add a food that is not "
        "written in it, even one the dish usually has.\n"
        "- Every item the list names is an ingredient, including the ingredients of a sauce "
        "or side the list names.\n"
        "- \"A and/or B\" or \"A or B\" gives both A and B.\n"
        "- \"optional X\" or \"X (optional)\" gives X with `optional` true; every other "
        "ingredient has `optional` false.\n"
        "- \"salt and pepper\" gives salt and black pepper.\n"
        "- A dish with parts (dough, stuffing, sauce) lists the ingredients of every part.\n"
        "- A part the list does not spell out stays one ingredient.\n"
        "- An ingredient named twice is given once.\n"
        f"{_NAMING}\n"
        "`evidence` is the exact words of the list the ingredient comes from, copied character "
        "for character (a few words, not the whole list).\n\n"
        'Answer: {"ingredients": [{"mention": "...", "optional": false, "evidence": "..."}]}'
    )


def retry_suffix(problems: list[str]) -> str:
    """Added to the prompt for the one retry of a record that came back with problems."""
    listed = "\n".join(f"- {p}" for p in problems)
    return (
        "\n\nYour previous answer had these problems:\n"
        f"{listed}\n"
        "Answer again, fixing them. Return only the JSON object."
    )


def link_prompt(mention: str, context: str, candidates: list[tuple[int, str, float]]) -> str:
    """Prompt for USDA linking (J14): pick one of up to 10 USDA foods, or 0 for none."""
    shown = "\n".join(f"{i}. {desc}" for i, (_, desc, _) in enumerate(candidates, start=1))
    return (
        f"Ingredient: {mention}\n"
        f"From the recipe (Lebanese home cooking): {context}\n\n"
        f"Which USDA food is this ingredient?\n{shown}\n\n"
        "Choose the food itself, in the form a home cook buys it: raw, plain and unsalted, "
        "unless the recipe says it is cooked, canned, dried or salted. Never choose a dish, a "
        "product made from the food, or a different food that only shares a word with it. "
        "A spice named alone (pepper, cinnamon, cumin) is the ground dried spice. "
        "Answer 0 if none of them is this food.\n"
        'Answer: {"choice": <number from 0 to ' + str(len(candidates)) + ">}"
    )
