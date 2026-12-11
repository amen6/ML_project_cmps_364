"""report/fill.py: the marks of a report draft, on invented tables."""

import importlib.util
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("report_fill", REPO / "report" / "fill.py")
report_fill = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report_fill)
fill = report_fill.fill


@pytest.fixture
def tables(tmp_path):
    (tmp_path / "t.csv").write_text("Model,Set,Acc.\nA †,x,0.1 ± 0.0\nB,x,pending\nB,y,0.3\n",
                                    encoding="utf-8")
    (tmp_path / "t.md").write_text("# T\n\n| Model |\n| --- |\n\n- Lost mentions: 24.\n",
                                   encoding="utf-8")
    return tmp_path


def test_cells_notes_and_tables(tables):
    assert fill("a {{t|Model=B|Set=y|Acc.}} b", tables) == "a 0.3 b"
    assert fill("{{t|Model=A*|Acc.}}", tables) == "0.1 ± 0.0"
    assert fill("{{note:t|Lost mentions}}", tables) == "24"
    assert fill("{{table:t}}", tables).startswith("| Model |")        # no "# title" line


def test_what_is_not_there_yet_is_pending(tables):
    assert fill("{{t|Model=B|Set=x|Acc.}}", tables) == "**[pending: t]**"
    for mark in ("{{u|Model=B|Acc.}}", "{{note:u|Lost mentions}}", "{{table:u}}"):
        assert fill(mark, tables) == "**[pending: u]**"


def test_a_wrong_mark_is_an_error(tables):
    for mark in ("{{t|Model=B|Acc.}}", "{{t|Model=C|Acc.}}", "{{note:t|Other}}"):
        with pytest.raises(ValueError):
            fill(mark, tables)
    with pytest.raises(KeyError):
        fill("{{t|Model=B|Set=y|F1}}", tables)


# In no table: the grid's two best validation scores (docs/DECISIONS.md D38) and the repair
# threshold (configs/m1.yaml), both in Member 2's section 4.
NOT_IN_A_TABLE = {"0.660", "0.656", "0.074"}


def test_the_drafts_have_no_hand_typed_score():
    """Scores look like 0.633: they come from a mark, never from the keyboard."""
    for draft in (REPO / "report").glob("*.md"):
        text = report_fill.MARK.sub("", draft.read_text(encoding="utf-8"))
        assert not set(re.findall(r"\b0\.\d{3}\b", text)) - NOT_IN_A_TABLE, draft.name
