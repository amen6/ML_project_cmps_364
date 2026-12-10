"""M2 training questions: paraphrase the templates with the LLM, fill names in code, add the
verdict and gold paths from the graph, split by dish.

    from foodkg.m2 import gen_questions as gq
    paras = gq.paraphrase(TEMPLATES, n_en=20, n_ar=20)          # foodkg.llm, cached
    train, val = gq.generate(graph, paras, split, aliases, dishes, seed=0)

Steps (playbook S9):
1. **Paraphrase** each template ``n_en`` times in English and ``n_ar`` times in Arabic with
   ``foodkg.llm`` (PROMPTS: the playbook's sentence, then rules naming the placeholders and
   one example, because the sentence alone did not work with Qwen). Lines that lost or
   changed a slot, duplicates, Arabic lines with
   no Arabic letter and English lines with an Arabic letter are dropped.
2. **Fill** the slots in code, ``per_paraphrase`` questions per paraphrase. ``{dish}``: a
   training dish (``split["train"]`` only) and one of its names in the question's language
   (``aliases`` + ``arab_dishes``; English also takes the ``translit`` aliases).
   ``{condition}``, ``{allergen}``: a node from ``aliases`` and one of its names in that
   language (``{allergen}``: half the time one the dish has, ``allergen_hit_fraction``).
   ``{nutrient}``: ``templates.NUTRIENT_NAMES``.
3. **Verdict and gold paths** with ``graph.paths.reference`` (``foodkg.verdict`` rules, the
   same as the test references). Questions whose verdict is "I don't know" are kept, with no
   gold path, like the allergen "does not contain" ones.
4. **Split by dish:** ``val_dishes`` picks ``val_dish_fraction`` of the training dishes with
   ``split_seed``; their questions go to ``val``, the rest to ``train``.
5. **Leakage (rule 2): fail loudly.** ``LeakageError`` if a question's dish is a test dish,
   if the filled dish name is a test dish's name, or if the question with the filled dish
   name taken out still names a test dish (exact alias match with ``qa.link``, Arabic
   prefixes included). The filled name itself is not searched for test names, because some
   training dishes contain one ("Potato kibbeh" contains "kibbeh").

Owner: Member 3. See README.md.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from foodkg import llm, schema
from foodkg.graph.paths import reference
from foodkg.m2.templates import NUTRIENT_NAMES, TYPE_SLOTS, Template, slots
from foodkg.qa.link import link
from foodkg.qa.normalize import normalize

# The playbook's sentence first, then rules and one example: with the sentence alone, Qwen
# 2.5-7B put braces around other words, translated the placeholders into Arabic ({dish} ->
# {الطبق}) and repeated lines (first run, Dec 10: 282 of ~2,000 lines usable, no Arabic).
PROMPTS = {
    "en": (
        "Rewrite this question in {n} different natural ways that a person might type. "
        "Keep every word in curly braces exactly as it is. One per line.\n\n"
        "Rules:\n"
        "- The placeholders are {slots}. Copy each one exactly, in English letters, with its "
        "curly braces.\n"
        "- Do not put curly braces around any other word.\n"
        "- Number the lines 1 to {n}. Write only the questions.\n\n"
        "Example for the question \"Is {{dish}} spicy?\":\n"
        "1. Does {{dish}} taste spicy?\n"
        "2. How hot is {{dish}}?\n\n"
        "Question: {question}"
    ),
    "ar": (
        "Rewrite this question in {n} different natural ways that a person might type in "
        "Arabic (everyday Lebanese or Modern Standard Arabic). Keep every word in curly "
        "braces exactly as it is. One per line.\n\n"
        "Rules:\n"
        "- The placeholders are {slots}. Copy each one exactly, in English letters, with its "
        "curly braces, inside the Arabic sentence. Never translate them.\n"
        "- Do not put curly braces around any other word.\n"
        "- Write everything else in Arabic.\n"
        "- Number the lines 1 to {n}. Write only the questions.\n\n"
        "Example for the question \"Is {{dish}} spicy?\":\n"
        "1. هل {{dish}} حار؟\n"
        "2. قديش {{dish}} حار؟\n\n"
        "Question: {question}"
    ),
}
# 20 lines of about 25 (EN) to 40 (AR) tokens each; the llm.yaml default (200) cuts them.
PARAPHRASE_TOKENS = 1024

_ARABIC = re.compile("[؀-ۿ]")
_BULLET = re.compile(r"^\s*(?:\d+\s*[.):\-]|[-*•])\s*")


class LeakageError(ValueError):
    """A test dish reached a training question (LEAKAGE rule 2)."""


# --------------------------------------------------------------------- 1. paraphrase


def paraphrase_prompt(template: Template, lang: str, n: int) -> str:
    names = ["{" + s + "}" for s in slots(template.text)]
    listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return PROMPTS[lang].format(n=n, slots=listed, question=template.text)


def parse_paraphrases(output: str, template: Template, lang: str, n: int) -> list[str]:
    """The usable lines of one LLM output, at most ``n``, in order."""
    want = sorted(TYPE_SLOTS[template.type])
    kept: list[str] = []
    seen: set[str] = set()
    for line in output.splitlines():
        text = _BULLET.sub("", line).strip().strip('"“”').strip()
        if not text or sorted(slots(text)) != want:
            continue
        if text.count("{") != len(want) or text.count("}") != len(want):
            continue
        if (lang == "ar") != bool(_ARABIC.search(text)):
            continue
        key = normalize(text)
        if key in seen:
            continue
        seen.add(key)
        kept.append(text)
        if len(kept) == n:
            break
    return kept


def paraphrase(templates: Sequence[Template], n_en: int, n_ar: int) -> list[dict]:
    """``[{"template_id", "type", "lang", "text"}, ...]`` for every template and language."""
    jobs = [(t, lang, n) for t in templates for lang, n in (("en", n_en), ("ar", n_ar)) if n > 0]
    outputs = llm.generate(
        [paraphrase_prompt(t, lang, n) for t, lang, n in jobs], max_new_tokens=PARAPHRASE_TOKENS
    )
    paras = []
    for (t, lang, n), out in zip(jobs, outputs, strict=True):
        for text in parse_paraphrases(out, t, lang, n):
            paras.append({"template_id": t.template_id, "type": t.type, "lang": lang,
                          "text": text})
    return paras


# --------------------------------------------------------------------- 2. names


def _add(names: dict, node: str, lang: str, name) -> None:
    if isinstance(name, str) and name.strip():
        bucket = names.setdefault(node, {"en": [], "ar": []})[lang]
        if name.strip() not in bucket:
            bucket.append(name.strip())


def node_names(aliases: pd.DataFrame, dishes: pd.DataFrame) -> dict[str, dict[str, list]]:
    """node_id -> {"en": [...], "ar": [...]}: aliases (translit counts as English) and, for
    dishes, ``name_en`` / ``name_ar`` of ``arab_dishes``."""
    names: dict[str, dict[str, list]] = {}
    for r in dishes.itertuples(index=False):
        _add(names, schema.dish_id(r.dish_slug), "en", r.name_en)
        _add(names, schema.dish_id(r.dish_slug), "ar", r.name_ar)
    for r in aliases.itertuples(index=False):
        _add(names, r.node_id, "ar" if r.lang == "ar" else "en", r.alias)
    return names


def val_dishes(train_ids: Iterable[str], fraction: float, seed: int) -> set[str]:
    """``fraction`` of the training dishes (at least one if fraction > 0), seeded."""
    ids = sorted(set(train_ids))
    if fraction <= 0 or not ids:
        return set()
    k = min(len(ids) - 1, max(1, round(fraction * len(ids))))
    return set(random.Random(seed).sample(ids, k))


# --------------------------------------------------------------------- 5. leakage


class _TestDishes:
    """What a training question must never contain: test dish ids and names."""

    def __init__(self, test_ids: set[str], aliases: pd.DataFrame, names: dict) -> None:
        self.ids = test_ids
        rows = [(i, n, lang) for i in test_ids for lang in ("en", "ar")
                for n in names.get(i, {}).get(lang, [])]
        self.aliases = pd.DataFrame(rows, columns=["node_id", "alias", "lang"])
        self.norms = {normalize(n) for _, n, _ in rows}
        self._checked: set[str] = set()

    def named_in(self, text: str) -> str | None:
        """The test dish ``text`` names (exact alias, with Arabic prefixes), or None."""
        if self.aliases.empty:
            return None
        return link(text, self.aliases, fuzzy_threshold=101)["dish"]  # 101: exact only

    def check(self, q: dict, filled_name: str) -> None:
        if q["dish"] in self.ids:
            raise LeakageError(f"test dish {q['dish']} in a training question: {q['question']}")
        if normalize(filled_name) in self.norms:
            raise LeakageError(f"{filled_name!r} is the name of a test dish: {q['question']}")
        rest = q["question"].replace(filled_name, " ")
        if rest not in self._checked:
            hit = self.named_in(rest)
            if hit:
                raise LeakageError(f"test dish {hit} named in a training question: "
                                   f"{q['question']}")
            self._checked.add(rest)


def check_no_test_dish(questions: Iterable[dict], test_ids: set[str]) -> None:
    """Last check on the output: no question is about a test dish."""
    bad = sorted({q["dish"] for q in questions if q["dish"] in test_ids})
    if bad:
        raise LeakageError(f"test dishes in the M2 training data: {bad}")


# --------------------------------------------------------------------- 2-4. generate


def dish_allergens(graph) -> dict[str, set[str]]:
    """dish -> allergen groups it has in the graph: contains or may_contain an ingredient
    that is in_group the allergen (removed edges skipped)."""
    e = graph.edges[graph.edges["status"] != "removed"]
    ing = e.loc[e["relation"].isin(["contains", "may_contain"]), ["head", "tail"]]
    grp = e.loc[e["relation"] == "in_group", ["head", "tail"]]
    grp = grp.rename(columns={"head": "tail", "tail": "allergen"})
    out: dict[str, set[str]] = {}
    for dish, allergen in ing.merge(grp, on="tail")[["head", "allergen"]].itertuples(
            index=False):
        out.setdefault(dish, set()).add(allergen)
    return out


def generate(
    graph,
    paraphrases: Sequence[dict],
    split: dict,
    aliases: pd.DataFrame,
    dishes: pd.DataFrame,
    *,
    per_paraphrase: int,
    val_dish_fraction: float,
    split_seed: int,
    allergen_hit_fraction: float,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """(train, val) question records (DATA_CONTRACTS §7) from the paraphrases.

    Every question is about a training dish; ``qid`` = ``g`` + 5 digits, train first.
    ``{allergen}``: with probability ``allergen_hit_fraction``, an allergen the dish has in
    the graph (``dish_allergens``), otherwise any allergen. With any allergen alone, about
    92% of the answers were "does not contain", which has no gold path to learn from.
    """
    train_ids = sorted(schema.dish_id(s) for s in split["train"])
    test_ids = {schema.dish_id(s) for s in split["test"]}
    if set(train_ids) & test_ids:
        raise LeakageError(f"dishes in both train and test: {sorted(set(train_ids) & test_ids)}")
    names = node_names(aliases, dishes)
    for d in train_ids:
        for lang in ("en", "ar"):
            if not names.get(d, {}).get(lang):
                raise ValueError(f"training dish {d} has no {lang} name in aliases/arab_dishes")
    conditions = sorted(n for n in names if n.startswith("cond:"))
    allergens = sorted(n for n in names if n.startswith("allergen:"))
    nutrients = sorted(NUTRIENT_NAMES)
    guard = _TestDishes(test_ids, aliases, names)
    has_allergen = dish_allergens(graph)

    for p in paraphrases:  # the LLM may have added a dish of its own
        hit = guard.named_in(re.sub(r"\{[a-z_]+\}", " ", p["text"]))
        if hit:
            raise LeakageError(f"test dish {hit} in paraphrase {p['template_id']}: {p['text']}")

    rng = random.Random(seed)

    def pick(nodes: list[str], lang: str) -> tuple[str, str]:
        node = rng.choice([n for n in nodes if names[n][lang]])
        return node, rng.choice(names[node][lang])

    questions: list[dict] = []
    seen: set[str] = set()
    for p in paraphrases:
        lang, need = p["lang"], TYPE_SLOTS[p["type"]]
        for _ in range(per_paraphrase):
            dish = rng.choice(train_ids)
            dish_name = rng.choice(names[dish][lang])
            fill = {"dish": dish_name}
            q = {"type": p["type"], "dish": dish, "nutrient": None, "condition": None,
                 "allergen": None}
            if "nutrient" in need:
                q["nutrient"] = rng.choice(nutrients)
                fill["nutrient"] = rng.choice(NUTRIENT_NAMES[q["nutrient"]][lang])
            if "condition" in need:
                q["condition"], fill["condition"] = pick(conditions, lang)
            if "allergen" in need:
                hits = [a for a in sorted(has_allergen.get(dish, ())) if names.get(a, {}).get(lang)]
                if hits and rng.random() < allergen_hit_fraction:
                    q["allergen"], fill["allergen"] = pick(hits, lang)
                else:
                    q["allergen"], fill["allergen"] = pick(allergens, lang)
            text = p["text"]
            for slot, value in fill.items():
                text = text.replace("{" + slot + "}", value)
            if text in seen:
                continue
            seen.add(text)
            record = {"qid": None, "question": text, "lang": lang, "type": p["type"],
                      "template_id": p["template_id"], **q}
            guard.check(record, dish_name)
            v, gold = reference(graph, q)
            record["verdict"] = v
            record["gold_paths"] = [g["edge_ids"] for g in gold]
            record["candidate_paths"] = None
            questions.append(record)

    held = val_dishes(train_ids, val_dish_fraction, split_seed)
    train = [q for q in questions if q["dish"] not in held]
    val = [q for q in questions if q["dish"] in held]
    for i, q in enumerate(train + val):
        q["qid"] = f"g{i:05d}"
    check_no_test_dish(train + val, test_ids)
    return train, val


def run(graph_version: str, seed: int) -> dict[str, int]:
    """Script 08: paraphrase, generate, write ``m2_train`` and ``m2_val``. Returns row counts."""
    from foodkg.config import load_config, path
    from foodkg.graph.io import load_graph
    from foodkg.m2.templates import TEMPLATES

    cfg = load_config("m2")
    graph = load_graph(graph_version)  # before the LLM: a missing file fails in seconds
    split = json.loads(Path(path("split")).read_text(encoding="utf-8"))
    aliases = pd.read_csv(path("aliases"), dtype=str, keep_default_na=False)
    dishes = pd.read_csv(path("arab_dishes"), dtype=str, keep_default_na=False)
    paras = paraphrase(TEMPLATES, cfg["paraphrases_en"], cfg["paraphrases_ar"])
    llm.unload()
    train, val = generate(
        graph, paras, split, aliases, dishes,
        per_paraphrase=cfg["fills_per_paraphrase"], val_dish_fraction=cfg["val_dish_fraction"],
        split_seed=cfg["split_seed"], allergen_hit_fraction=cfg["allergen_hit_fraction"],
        seed=seed,
    )
    return {
        "paraphrases": len(paras),
        "m2_train": write_jsonl(train, path("m2_train")),
        "m2_val": write_jsonl(val, path("m2_val")),
        "train_dishes": len({q["dish"] for q in train}),
        "val_dishes": len({q["dish"] for q in val}),
        **{f"{t}": sum(q["type"] == t for q in train + val) for t in TYPE_SLOTS},
        **{f"lang_{lg}": sum(q["lang"] == lg for q in train + val) for lg in ("en", "ar")},
        "no_gold_path": sum(not q["gold_paths"] for q in train + val),
        "allergen_contains": sum(q["type"] == "allergen" and q["verdict"] != "does not contain"
                                 and bool(q["gold_paths"]) for q in train + val),
    }


def write_jsonl(rows: Iterable[dict], file: Path) -> int:
    """One JSON object per line (UTF-8, Arabic kept as is). Returns the row count."""
    file.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(file, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n
