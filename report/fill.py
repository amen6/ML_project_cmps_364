"""Fill the numbers of a report draft from results/tables/, so nobody types one by hand.

    python report/fill.py report/sections_member1.md report/slides.md --out data/local/report

Marks in a draft:
    {{rq1_links|Model=DistMult alone|MRR}}      one cell: table | column=value ... | column
                                                (a value may end in * = starts with)
    {{note:graph_stats|Ingredient mentions without a USDA link}}    what follows "<text>: "
                                                in a footnote of the table
    {{table:graph_stats}}                       the whole table with its footnotes, without its
                                                "# title": the draft has the caption (Table 3.1)

A table script 12 has not written yet, or a cell it wrote as pending, becomes
**[pending: table]**. A row or column that does not exist is an error. ``--out`` is git-ignored
(data/local/): the drafts with marks are the source, fill them again when a table changes.

Owner: the report (report/README.md). Tests: tests/test_report_fill.py.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MARK = re.compile(r"\{\{(.+?)\}\}")


def _pending(name: str) -> str:
    return f"**[pending: {name}]**"


def _cell(tables: Path, parts: list[str]) -> str:
    name, *where, column = parts
    file = tables / f"{name}.csv"
    if not file.exists():
        return _pending(name)
    with open(file, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for condition in where:
        key, value = condition.split("=", 1)
        rows = [r for r in rows if (r[key].startswith(value[:-1]) if value.endswith("*")
                                    else r[key] == value)]
    if len(rows) != 1:
        raise ValueError(f"{name}: {len(rows)} rows for {where}")
    value = rows[0][column]
    return _pending(name) if value == "pending" else value


def _note(tables: Path, name: str, text: str) -> str:
    file = tables / f"{name}.md"
    if not file.exists():
        return _pending(name)
    for line in file.read_text(encoding="utf-8").splitlines():
        if line.startswith(f"- {text}: "):
            return line.removeprefix(f"- {text}: ").rstrip(".")
    raise ValueError(f"{name}.md has no note '{text}: ...'")


def _table(tables: Path, name: str) -> str:
    file = tables / f"{name}.md"
    if not file.exists():
        return _pending(name)
    lines = file.read_text(encoding="utf-8").splitlines()
    return "\n".join(x for x in lines if not x.startswith("# ")).strip()


def fill(text: str, tables: Path) -> str:
    """``text`` with every mark replaced from the tables in ``tables``."""
    def one(match: re.Match) -> str:
        parts = match.group(1).split("|")
        if parts[0].startswith("table:"):
            return _table(tables, parts[0].removeprefix("table:"))
        if parts[0].startswith("note:"):
            return _note(tables, parts[0].removeprefix("note:"), parts[1])
        return _cell(tables, parts)

    return MARK.sub(one, text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("drafts", type=Path, nargs="+")
    parser.add_argument("--tables", type=Path, default=REPO / "results" / "tables")
    parser.add_argument("--out", type=Path, default=REPO / "data" / "local" / "report")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for draft in args.drafts:
        text = fill(draft.read_text(encoding="utf-8"), args.tables)
        (args.out / draft.name).write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {args.out / draft.name}: {text.count('[pending: ')} numbers pending")


if __name__ == "__main__":
    main()
