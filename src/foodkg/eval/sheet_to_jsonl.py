"""Turn the CSV exports of the sheet "P12 test questions" into the test-set files, computing
every reference from the sources (never from our graph or the LLM, LEAKAGE rule 3).

    python -m foodkg.eval.sheet_to_jsonl --sheet-dir ~/Downloads/p12_sheet          # test set
    python -m foodkg.eval.sheet_to_jsonl --sheet-dir ~/Downloads/p12_dev --dev     # dev set

``--sheet-dir`` holds one CSV per tab (File > Download > CSV, one tab at a time), named after
the tab: ``questions.csv``, ``consistency.csv``, ``unanswerable.csv``, ``allergen_table.csv``.
Test set: writes ``test_questions``, ``consistency``, ``unanswerable`` and
``test_allergen_table`` (DATA_CONTRACTS §2). ``--dev``: only ``questions.csv`` (``d01``-``d20``,
training dishes) and the allergen table of those dishes; writes ``dev_questions``.

References (docs/VERDICT_GUIDE.md):
    level           ``levels.level_of`` on the label value (``arab.label_values``: LU for test
                    dishes, salt from sodium; book fat + ``calc_values`` for training dishes)
    suitability     ``verdict.condition_verdict`` on the dish's four levels with rules.csv
    allergen        the allergen table (one hand reading per dish and group)
    two_constraint  ``verdict.two_constraint_verdict(<suitability>, <allergen>)``
    unanswerable    ``I don't know`` (checked: the dish is not one of our 101, or the nutrient
                    is not one of ours)

Every field is checked; all problems are collected and raised together (``SheetError``), so
one run lists everything to fix in the sheet. The balance of the result (verdict shares per
type, D14) is printed, never enforced.

Owner: Member 4. Tests use invented questions about training dishes only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from foodkg import levels, schema, verdict
from foodkg.config import load_config, path
from foodkg.data import arab

QUESTION_COLUMNS = ("qid", "question", "lang", "type", "dish", "nutrient", "condition", "allergen")
CONSISTENCY_COLUMNS = ("qid", "base_qid", "question", "lang")
ALLERGEN_COLUMNS = ("dish_slug", "allergen", "verdict", "evidence", "notes")
LANGS = ("en", "ar")
ALLERGEN_REFERENCES = ("contains", "does not contain", verdict.UNKNOWN)
# D12: ingredient lists cannot show these two groups, so no question and no table row.
NO_QUESTION_ALLERGENS = ("sulphites", "lupin")
TABLE_ALLERGENS = tuple(a for a in schema.ALLERGENS if a not in NO_QUESTION_ALLERGENS)

RELATION_VERDICT = {"limit_for": "limit", "avoid_for": "avoid"}

TEST_QID = re.compile(r"^q\d{3}$")
DEV_QID = re.compile(r"^d\d{2}$")
UNANSWERABLE_QID = re.compile(r"^u\d{3}$")
CONSISTENCY_QID = re.compile(r"^c(\d{3})_v([123])$")


class SheetError(ValueError):
    """Every problem found in the sheet, one per line."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__(f"{len(problems)} problem(s) in the sheet:\n" + "\n".join(problems))


# --------------------------------------------------------------------------- reading


def read_tab(file: Path, columns: Iterable[str]) -> list[dict[str, str]]:
    """Rows of one exported tab, stripped; blank rows dropped. Missing columns -> SheetError."""
    with open(file, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = [h.strip() for h in (reader.fieldnames or [])]
        missing = [c for c in columns if c not in header]
        if missing:
            raise SheetError([f"{file.name}: missing column(s) {missing}; header is {header}"])
        rows = []
        for raw in reader:
            row = {(k or "").strip(): (v or "").strip() for k, v in raw.items()}
            if any(row.get(c) for c in columns):
                rows.append(row)
    return rows


def _blank(value: str | None) -> bool:
    return value is None or value.strip() in ("", "-", "—", "none", "null", "None")


def dish_slug(value: str) -> str:
    """Accept ``dish:arab:falafel`` or ``falafel``; return the slug."""
    value = value.strip()
    return value.split(":", 2)[2] if value.startswith("dish:arab:") else value


# --------------------------------------------------------------------------- sources


class Sources:
    """Everything a reference is computed from, loaded once."""

    def __init__(
        self,
        allergen_rows: list[dict[str, str]],
        *,
        calc_values: pd.DataFrame | None = None,
        rules: list[dict[str, str]] | None = None,
        nutrients: pd.DataFrame | None = None,
        splits: dict[str, list[str]] | None = None,
        dishes: Iterable[str] | None = None,
    ):
        self.splits = arab.split() if splits is None else splits
        nutrients = arab.published() if nutrients is None else nutrients
        labels = arab.label_values(calc_values, nutrients, self.splits)
        self.rules = _read_rules() if rules is None else rules
        self.known_dishes = set(
            arab.dishes()["dish_slug"] if dishes is None else dishes
        ) | set(self.splits["test"]) | set(self.splits["train"])
        self.values: dict[str, dict[str, float | None]] = {}
        self.value_source: dict[str, dict[str, str]] = {}
        for r in labels.to_dict("records"):
            slug = r["dish_slug"]
            self.values[slug] = {
                n: None if pd.isna(r[n]) else float(r[n]) for n in levels.NUTRIENTS
            }
            self.value_source[slug] = {n: r[f"{n}_source"] for n in levels.NUTRIENTS}
        self.source_ref = {
            (r["dish_slug"], r["source"]): r["source_ref"]
            for r in nutrients[nutrients["use"] == "label"].to_dict("records")
        }
        self.sodium_mg = {
            r["dish_slug"]: r["sodium_mg_100g"]
            for r in nutrients[(nutrients["use"] == "label") & (nutrients["source"] == "lu")]
            .to_dict("records")
        }
        self.allergens = {(r["dish_slug"], r["allergen"]): r for r in allergen_rows}

    def levels_of(self, slug: str) -> dict[str, str | None]:
        return {n: levels.level_of(n, self.values[slug][n]) for n in levels.NUTRIENTS}

    def nutrient_source(self, slug: str, nutrient: str) -> str:
        src = self.value_source[slug][nutrient]
        if src == "calc":
            return "calc_values (AUB 1970 recipe, ingredient calculator)"
        return self.source_ref.get((slug, src), src)


def _read_rules() -> list[dict[str, str]]:
    with open(path("rules"), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _cutoff_note(nutrient: str, level: str) -> str:
    low, high = levels.CUTOFFS[nutrient]
    if level == "low":
        return f"low is {low:g} g or less"
    if level == "high":
        return f"high is above {high:g} g"
    return f"medium is above {low:g} g and up to {high:g} g"


# --------------------------------------------------------------------------- references


def level_reference(src: Sources, slug: str, nutrient: str) -> tuple[str, str, str]:
    value = src.values[slug][nutrient]
    source = src.nutrient_source(slug, nutrient)
    if value is None:
        return verdict.UNKNOWN, f"no {nutrient} value per 100 g in the sources", source
    level = levels.level_of(nutrient, value)
    name = nutrient.replace("_", " ")
    if nutrient == "salt" and src.value_source[slug]["salt"] == "lu":
        reason = f"{_num(src.sodium_mg.get(slug))} mg sodium = {value:.2f} g salt per 100 g"
    else:
        reason = f"{value:g} g {name} per 100 g"
    return level, f"{reason}; {_cutoff_note(nutrient, level)}", source


def suitability_reference(src: Sources, slug: str, condition: str) -> tuple[str, str, str]:
    dish_levels = src.levels_of(slug)
    rows = [r for r in src.rules if r["condition"] == condition]
    ref = verdict.condition_verdict(dish_levels, rows)
    cond = condition.replace("_", " ")
    fired = [r for r in rows if dish_levels.get(r["nutrient"]) == r["level"]]
    if ref == verdict.UNKNOWN:
        missing = sorted({r["nutrient"] for r in rows if dish_levels.get(r["nutrient"]) is None})
        reason = f"no level for {', '.join(missing)}, which a rule for {cond} needs"
    elif fired:
        worst = [r for r in fired if RELATION_VERDICT[r["relation"]] == ref]
        reason = "; ".join(
            f"{r['nutrient'].replace('_', ' ')}: {r['level']} → {ref} for {cond} "
            f"(rule {r['rule_id']})"
            for r in worst
        )
    else:
        shown = ", ".join(f"{n.replace('_', ' ')} {dish_levels[n]}" for n in levels.NUTRIENTS)
        reason = f"no rule for {cond} fires ({shown})"
    nutrients_used = sorted({r["nutrient"] for r in rows})
    refs = sorted({src.nutrient_source(slug, n) for n in nutrients_used})
    rule_ids = ", ".join(r["rule_id"] for r in (fired or rows))
    return ref, reason, f"rules.csv {rule_ids}; " + "; ".join(refs)


def allergen_reference(src: Sources, slug: str, allergen: str) -> tuple[str, str, str]:
    row = src.allergens[(slug, allergen)]
    evidence = row.get("evidence", "")
    reason = f"{allergen.replace('_', ' ')}: {row['verdict']}"
    if evidence:
        reason += f" ({evidence})"
    return row["verdict"], reason, f"allergen table ({slug}, {allergen})"


def _num(value: Any) -> str:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{f:g}" if not math.isnan(f) else ""


# --------------------------------------------------------------------------- converting


def convert_questions(rows: list[dict[str, str]], src: Sources, *, dev: bool = False) -> list[dict]:
    """questions.jsonl lines (DATA_CONTRACTS §2) with computed references."""
    problems: list[str] = []
    allowed = set(src.splits["train" if dev else "test"])
    qid_re = DEV_QID if dev else TEST_QID
    seen: set[str] = set()
    out = []
    for i, r in enumerate(rows, start=2):
        where = f"questions row {i} ({r.get('qid') or 'no qid'})"
        before = len(problems)
        qid, qtype, lang = r["qid"], r["type"], r["lang"]
        slug = dish_slug(r["dish"])
        nutrient = None if _blank(r["nutrient"]) else r["nutrient"]
        condition = None if _blank(r["condition"]) else r["condition"]
        allergen = None if _blank(r["allergen"]) else r["allergen"]
        if not qid_re.match(qid):
            problems.append(f"{where}: qid must look like {'d01' if dev else 'q001'}")
        elif qid in seen:
            problems.append(f"{where}: qid {qid} appears twice")
        seen.add(qid)
        if not r["question"]:
            problems.append(f"{where}: empty question")
        if lang not in LANGS:
            problems.append(f"{where}: lang must be en or ar, not {lang!r}")
        if qtype not in verdict.QUESTION_TYPES:
            problems.append(f"{where}: type must be one of {verdict.QUESTION_TYPES}")
        if slug not in allowed:
            which = "training" if dev else "test (split.json)"
            problems.append(f"{where}: dish {r['dish']!r} is not a {which} dish")
        want = {
            "level": (True, False, False),
            "suitability": (False, True, False),
            "allergen": (False, False, True),
            "two_constraint": (False, True, True),
        }.get(qtype)
        if want:
            for name, value, needed in zip(
                ("nutrient", "condition", "allergen"), (nutrient, condition, allergen), want,
                strict=True,
            ):
                if needed and value is None:
                    problems.append(f"{where}: a {qtype} question needs a {name}")
                if not needed and value is not None:
                    problems.append(f"{where}: a {qtype} question has no {name} ({value!r})")
        if nutrient is not None and nutrient not in levels.NUTRIENTS:
            problems.append(f"{where}: nutrient must be one of {levels.NUTRIENTS}")
        if condition is not None and condition not in schema.CONDITIONS:
            problems.append(f"{where}: condition must be one of {schema.CONDITIONS}")
        if allergen is not None:
            if allergen not in TABLE_ALLERGENS:
                problems.append(f"{where}: allergen must be one of {TABLE_ALLERGENS}")
            elif (slug, allergen) not in src.allergens:
                problems.append(f"{where}: no allergen-table row for ({slug}, {allergen})")
        if len(problems) > before:
            continue

        if qtype == "level":
            ref, reason, source = level_reference(src, slug, nutrient)
        elif qtype == "suitability":
            ref, reason, source = suitability_reference(src, slug, condition)
        elif qtype == "allergen":
            ref, reason, source = allergen_reference(src, slug, allergen)
        else:
            s_ref, s_reason, s_source = suitability_reference(src, slug, condition)
            a_ref, a_reason, a_source = allergen_reference(src, slug, allergen)
            ref = verdict.two_constraint_verdict(s_ref, a_ref)
            reason, source = f"{s_reason} | {a_reason}", f"{s_source} | {a_source}"
        out.append({
            "qid": qid, "question": r["question"], "lang": lang, "type": qtype,
            "dish": schema.dish_id(slug), "nutrient": nutrient,
            "condition": schema.cond_id(condition) if condition else None,
            "allergen": schema.allergen_id(allergen) if allergen else None,
            "reference_verdict": ref, "reference_reason": reason,
            "reference_source": source, "gold_edge_ids": [], "missing": False,
        })
    if problems:
        raise SheetError(problems)
    return sorted(out, key=lambda q: q["qid"])


def convert_unanswerable(rows: list[dict[str, str]], src: Sources) -> list[dict]:
    """unanswerable.jsonl lines: reference "I don't know"; checks each is really unanswerable."""
    problems: list[str] = []
    seen: set[str] = set()
    out = []
    for i, r in enumerate(rows, start=2):
        where = f"unanswerable row {i} ({r.get('qid') or 'no qid'})"
        before = len(problems)
        qid, qtype, lang = r["qid"], r["type"], r["lang"]
        slug = dish_slug(r["dish"])
        nutrient = None if _blank(r["nutrient"]) else r["nutrient"]
        condition = None if _blank(r["condition"]) else r["condition"]
        allergen = None if _blank(r["allergen"]) else r["allergen"]
        if not UNANSWERABLE_QID.match(qid):
            problems.append(f"{where}: qid must look like u001")
        elif qid in seen:
            problems.append(f"{where}: qid {qid} appears twice")
        seen.add(qid)
        if not r["question"]:
            problems.append(f"{where}: empty question")
        if lang not in LANGS:
            problems.append(f"{where}: lang must be en or ar, not {lang!r}")
        if qtype not in verdict.QUESTION_TYPES:
            problems.append(f"{where}: type must be one of {verdict.QUESTION_TYPES}")
        known_dish = slug in src.known_dishes
        known_nutrient = nutrient is None or nutrient in levels.NUTRIENTS
        if known_dish and known_nutrient:
            problems.append(
                f"{where}: answerable (dish {slug!r} is one of ours and the nutrient is one of "
                "ours); use a dish not among our 101 or a nutrient we have no level for"
            )
        if len(problems) > before:
            continue
        if not known_dish:
            reason = f"{r['dish']!r} is not one of our 101 dishes"
        else:
            ours = ", ".join(levels.NUTRIENTS)
            reason = f"no source gives {nutrient!r}; our nutrients are {ours}"
        out.append({
            "qid": qid, "question": r["question"], "lang": lang, "type": qtype,
            "dish": schema.dish_id(slug) if known_dish else r["dish"], "nutrient": nutrient,
            "condition": schema.cond_id(condition) if condition in schema.CONDITIONS else condition,
            "allergen": schema.allergen_id(allergen) if allergen in schema.ALLERGENS else allergen,
            "reference_verdict": verdict.UNKNOWN, "reference_reason": reason,
            "reference_source": "not in the sources", "gold_edge_ids": [], "missing": True,
        })
    if problems:
        raise SheetError(problems)
    return sorted(out, key=lambda q: q["qid"])


def convert_consistency(rows: list[dict[str, str]], questions: list[dict]) -> list[dict]:
    """consistency.jsonl lines: three rewordings per base question, same language."""
    problems: list[str] = []
    base = {q["qid"]: q for q in questions}
    seen: set[str] = set()
    per_base: Counter[str] = Counter()
    out = []
    for i, r in enumerate(rows, start=2):
        where = f"consistency row {i} ({r.get('qid') or 'no qid'})"
        qid, base_qid, lang = r["qid"], r["base_qid"], r["lang"]
        m = CONSISTENCY_QID.match(qid)
        if not m:
            problems.append(f"{where}: qid must look like c017_v1")
            continue
        if qid in seen:
            problems.append(f"{where}: qid {qid} appears twice")
        seen.add(qid)
        if base_qid != f"q{m.group(1)}":
            problems.append(f"{where}: base_qid must be q{m.group(1)}")
        elif base_qid not in base:
            problems.append(f"{where}: base question {base_qid} is not in questions")
        elif lang != base[base_qid]["lang"]:
            problems.append(f"{where}: lang {lang!r} differs from {base_qid}'s")
        if not r["question"]:
            problems.append(f"{where}: empty question")
        per_base[base_qid] += 1
        out.append({"qid": qid, "base_qid": base_qid, "question": r["question"], "lang": lang})
    for b, n in sorted(per_base.items()):
        if n != 3:
            problems.append(f"consistency: {b} has {n} rewordings, needs 3")
    if problems:
        raise SheetError(problems)
    return sorted(out, key=lambda q: q["qid"])


def check_allergen_table(
    rows: list[dict[str, str]], dishes: Iterable[str], *, complete: bool = True
) -> list[dict]:
    """The hand-read allergen table: one row per dish and group (12 groups, D12).

    ``complete=False`` (dev): only the rows given are checked, not that every pair is there.
    """
    problems: list[str] = []
    dishes = list(dishes)
    seen: set[tuple[str, str]] = set()
    for i, r in enumerate(rows, start=2):
        where = f"allergen_table row {i}"
        key = (dish_slug(r["dish_slug"]), r["allergen"])
        r["dish_slug"] = key[0]
        if key[0] not in dishes:
            problems.append(f"{where}: dish {r['dish_slug']!r} is not one of the expected dishes")
        if key[1] not in TABLE_ALLERGENS:
            problems.append(f"{where}: allergen must be one of {TABLE_ALLERGENS}")
        if r["verdict"] not in ALLERGEN_REFERENCES:
            problems.append(f"{where}: verdict must be one of {ALLERGEN_REFERENCES}")
        if key in seen:
            problems.append(f"{where}: ({key[0]}, {key[1]}) appears twice")
        seen.add(key)
    for d in dishes if complete else []:
        for a in TABLE_ALLERGENS:
            if (d, a) not in seen:
                problems.append(f"allergen_table: no row for ({d}, {a})")
    if problems:
        raise SheetError(problems)
    return sorted(rows, key=lambda r: (dishes.index(r["dish_slug"]), r["allergen"]))


# --------------------------------------------------------------------------- balance, writing


def balance(questions: list[dict], max_share: float) -> list[str]:
    """One line per type: count, verdict shares, Arabic count; flags a share above max_share."""
    lines = []
    for qtype in verdict.QUESTION_TYPES:
        qs = [q for q in questions if q["type"] == qtype]
        if not qs:
            continue
        counts = Counter(q["reference_verdict"] for q in qs)
        top, n = counts.most_common(1)[0]
        flag = f"  <-- {top!r} above {max_share:.0%}" if n / len(qs) > max_share else ""
        shares = ", ".join(f"{v} {c}" for v, c in counts.most_common())
        arabic = sum(q["lang"] == "ar" for q in qs)
        lines.append(f"{qtype}: {len(qs)} ({shares}; {arabic} Arabic){flag}")
    return lines


def write_jsonl(rows: list[Mapping], file: Path) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(rows: list[Mapping], columns: Iterable[str], file: Path) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    columns = list(columns)
    with open(file, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows({c: r.get(c, "") for c in columns} for r in rows)


def run(sheet_dir: Path, *, dev: bool = False, calc_values: pd.DataFrame | None = None,
        out_dir: Path | None = None) -> dict[str, int]:
    """Convert one sheet export; returns {file name: rows written}."""
    sheet_dir = Path(sheet_dir)
    splits = arab.split()
    dishes = splits["train"] if dev else splits["test"]
    table = sheet_dir / "allergen_table.csv"
    allergen_rows: list[dict] = []
    if table.exists() or not dev:  # the test set always needs it; dev only for allergen rows
        allergen_rows = check_allergen_table(
            read_tab(table, ALLERGEN_COLUMNS), dishes, complete=not dev
        )
    src = Sources(allergen_rows, calc_values=calc_values, splits=splits)
    questions = convert_questions(
        read_tab(sheet_dir / "questions.csv", QUESTION_COLUMNS), src, dev=dev
    )
    max_share = float(load_config("eval")["test_set"]["max_share_one_verdict"])
    print("\n".join(balance(questions, max_share)))

    def target(name: str) -> Path:
        return Path(out_dir) / path(name).name if out_dir else path(name)

    written: dict[str, int] = {}
    if dev:
        write_jsonl(questions, target("dev_questions"))
        written[str(target("dev_questions"))] = len(questions)
    else:
        consistency = convert_consistency(
            read_tab(sheet_dir / "consistency.csv", CONSISTENCY_COLUMNS), questions
        )
        unanswerable = convert_unanswerable(
            read_tab(sheet_dir / "unanswerable.csv", QUESTION_COLUMNS), src
        )
        for name, rows in (("test_questions", questions), ("consistency", consistency),
                           ("unanswerable", unanswerable)):
            write_jsonl(rows, target(name))
            written[str(target(name))] = len(rows)
        write_csv(allergen_rows, ALLERGEN_COLUMNS, target("test_allergen_table"))
        written[str(target("test_allergen_table"))] = len(allergen_rows)
    for f, n in written.items():
        print(f"wrote {f}: {n} rows")
    return written


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sheet-dir", required=True, type=Path,
                   help="folder with one CSV export per tab (questions.csv, ...)")
    p.add_argument("--dev", action="store_true",
                   help="dev questions about training dishes (d01-d20)")
    p.add_argument("--calc-values", type=Path, default=None,
                   help="calc_values.csv for training-dish labels (default: path('calc_values') "
                        "if it exists, else book fat only)")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="write here instead of the configured paths (for a dry run)")
    args = p.parse_args(argv)
    calc_file = args.calc_values or path("calc_values")
    calc = pd.read_csv(calc_file) if args.dev and calc_file.exists() else None
    if args.dev and calc is None:
        print(f"note: {calc_file} not found: training dishes have book fat only, so "
              "saturated fat, sugars and salt references are \"I don't know\"")
    try:
        run(args.sheet_dir, dev=args.dev, calc_values=calc, out_dir=args.out_dir)
    except SheetError as e:
        raise SystemExit(str(e)) from None


if __name__ == "__main__":
    main()
