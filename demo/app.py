"""Gradio demo: ask in English or Arabic, see the verdict, the facts behind it and their graph.

Owner: Member 1 (J24, J28). What the screen shows: demo/README.md. Tests: tests/test_demo.py.

The same pipeline as the system ``ours``: link -> candidate paths -> ranker -> top 5 facts ->
``foodkg.qa.answer``. The ranker is M2 once configs/m2.yaml has the final checkpoints, and BM25
(keywords) until then; the screen always says which one is running.

Two tabs. "Ask": a question (typed, or a random one from ``demo/examples.json``), the verdict as a
coloured badge, the answer, the facts it was given drawn as a graph (cited ones highlighted) and
the cited facts with their sources. "Explore a dish": one Arab dish and its neighbourhood in the
graph (ingredients, levels, allergen groups, guideline rules).

``demo/examples.json`` holds questions about training dishes only (LEAKAGE rule 20), taken from
M2's generated questions (m2_val, m2_train) and kept only when the demo answered them correctly
in a check run: the verdict equals the reference and follows from the cited facts
(``foodkg.eval.traceability.check``). Make it once, in Colab, with ``--make-examples 50``.

Run from the repository root (Colab: T4 GPU, Drive mounted):
    python demo/app.py --share                           # repaired graph, M2 when it is final
    python demo/app.py --make-examples 50                # writes demo/examples.json, then stops
    python demo/app.py --share --graph v0 --ranker bm25  # the J24 skeleton
"""

from __future__ import annotations

import argparse
import html
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from foodkg import schema, verdict
from foodkg.config import load_config, path
from foodkg.graph.io import Graph, load_graph
from foodkg.qa.answer import answer
from foodkg.qa.link import link
from foodkg.qa.retrieve import default_aliases, retrieve
from foodkg.systems.graph_rag import make_ranker

NOTICE = (
    "This is a research prototype, not medical advice. It shows general nutrition information "
    "from cited sources. Ask a doctor or dietitian about your own health."
)
NONE = "(none)"
# Written for the demo, about training dishes only: never a test question (LEAKAGE rule 20).
EXAMPLES = (
    "Is kafta high in fat?",
    "Can someone with a milk allergy eat mhallabieh?",
    "هل السمبوسك بجبن مناسب لشخص يعاني من زيادة الوزن؟",
    "هل الطرطور مناسب لشخص يعاني من زيادة الوزن وعنده حساسية من السمسم؟",
)
EXAMPLES_FILE = Path(__file__).resolve().parent / "examples.json"
RANKER_NAMES = {"bm25": "keywords (BM25), a stand-in for M2", "untrained": "untrained encoder, "
                "a stand-in for M2", "stage1": "M2 stage 1", "stage2": "M2 (stage 1 + 2)"}
SOURCE_NAMES = {
    "lu": "Lebanese University lab", "aub": "AUB book, 1970", "fndds": "USDA FNDDS",
    "calc": "Calculated from the AUB recipe and USDA values", "usda": "USDA food",
    "llm": "Recipe, read by the LLM", "m1": "Predicted by M1",
}
FACT_COLUMNS = ("No.", "Fact", "Source", "Predicted?")
DISH_COLUMNS = ("Relation", "From", "To", "Source")
RELATION_NAMES = {"contains": "contains", "has_level": "has level", "in_group": "in group",
                  "limit_for": "limit for", "avoid_for": "avoid for",
                  "may_contain": "may contain (M1)"}

# --------------------------------------------------------------------------- verdict badge
GREEN, AMBER, RED, GREY = "#1f8a4c", "#c77700", "#c62828", "#5f6b7a"
VERDICT_COLOURS = {
    "low": GREEN, "fine": GREEN, "does not contain": GREEN,
    "medium": AMBER, "limit": AMBER, "may contain": AMBER,
    "high": RED, "avoid": RED, "contains": RED,
}


def verdict_html(text: str) -> str:
    """The verdict as one coloured badge per part ("limit | contains" gives two)."""
    if not text:
        return ""
    badges = []
    for part in (p.strip() for p in text.split("|")):
        colour = VERDICT_COLOURS.get(verdict.normalize(part), GREY)
        badges.append(f'<span class="fk-pop" style="animation-delay:{0.1 + 0.15 * len(badges)}s;'
                      f'display:inline-block;background:{colour};color:#fff;'
                      f'font-weight:700;font-size:20px;padding:8px 18px;border-radius:10px;'
                      f'margin:0 8px 4px 0;text-transform:uppercase;letter-spacing:.5px">'
                      f'{html.escape(part)}</span>')
    return "<div>" + "".join(badges) + "</div>"


def check_html(r: dict) -> str:
    """One line under the badge: does the language model's own verdict follow from the facts?"""
    if r.get("agrees") is None:
        return ""
    if r["agrees"]:
        return ('<div class="fk-slide" style="color:#1f8a4c;font-weight:600;margin-top:6px">'
                '&#10003; The language '
                "model's answer agrees with the facts in the graph.</div>")
    said, facts = html.escape(r["verdict"]), html.escape(r["facts_verdict"])
    return ('<div class="fk-slide" style="background:#fff3e0;color:#7a3e00;'
            'border-left:4px solid #c77700;'
            'padding:8px 12px;margin-top:8px;border-radius:6px">The language model wrote '
            f"<b>{said}</b>, but the facts in the graph give <b>{facts}</b>. The verdict above is "
            "computed from the facts by our rule table; the sentence below is the model's, "
            "caught by this check.</div>")


def pill(text: str, colour: str = "#5f6b7a") -> str:
    return (f' <span style="display:inline-block;border:1px solid {colour};color:{colour};'
            f'border-radius:999px;padding:0 8px;font-size:11px;font-weight:700;'
            f'white-space:nowrap">{html.escape(text)}</span>')


def card(title: str, body: str, note: str = "") -> str:
    if not body:
        return ""
    foot = f'<div class="fk-note">{html.escape(note)}</div>' if note else ""
    return (f'<div class="fk-card"><div class="fk-card-title">{html.escape(title)}</div>'
            f'<div style="overflow-x:auto">{body}</div>{foot}</div>')


def table_html(headers: list[str], rows: list[list[str]]) -> str:
    """A clean table; cells are escaped except the pills added by this module."""
    def cell(v: str) -> str:
        text, _, extra = str(v).partition(" <span")
        return html.escape(text) + (" <span" + extra if extra else "")
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in r) + "</tr>" for r in rows)
    return f'<table class="fk-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


RESULT_EMPTY = ('<div class="fk-card fk-empty">Ask a question, or press <b>Random tested '
                'question</b>. The verdict, the facts behind it and their graph appear here.</div>')


STEPS = ("Finding the dish and what is asked", "Collecting its paths in the graph",
         "M2 ranking the facts", "The language model writing the answer",
         "Checking the verdict against our rules")


def thinking_html() -> str:
    """Shown while an answer is being made: the pipeline lighting up step by step."""
    items = "".join(f'<li class="fk-step" style="animation-delay:{0.15 + i * 0.9:.2f}s">'
                    f'<span class="fk-dot-step"></span>{html.escape(t)}</li>'
                    for i, t in enumerate(STEPS))
    return (f'<div class="fk-card fk-think"><div class="fk-card-title"><span class="fk-spin">'
            f'</span> Working on it</div><ol class="fk-steplist">{items}</ol></div>')


def thinking(*_):
    return thinking_html(), "", ""


def result_html(r: dict) -> str:
    """The result card: verdict badge, the check of the model's verdict, the answer sentence."""
    shown = r.get("shown") or r["verdict"]
    if not shown:
        return (f'<div class="fk-card fk-empty">{html.escape(r["reason"])}</div>'
                if r["reason"] else RESULT_EMPTY)
    lang = ' dir="rtl"' if is_arabic(r["reason"]) else ""
    return (f'<div class="fk-card"><div class="fk-card-title">Verdict, from the graph facts</div>'
            f'{verdict_html(shown)}{check_html(r)}'
            f'<div class="fk-answer fk-fade"{lang}>{html.escape(r["reason"])}</div></div>')


# --------------------------------------------------------------------------- graph drawing
NODE_FILL = {"dish": "#10223a", "ing": "#e6f4fc", "allergen": "#fde8e8", "cond": "#eef0f3"}
LEVEL_FILL = {"low": "#dff3e6", "medium": "#fff1d6", "high": "#fde2e0"}
ORANGE, LINE, REMOVED = "#ff7a1a", "#9aa8b8", "#c62828"
COL_W, BOX_W, BOX_H, ROW_H, TOP = 300, 240, 38, 52, 44
# column and group of each node kind: dish | level, ingredient | condition, allergen group
PLACE = {"dish": (0, 0), "level": (1, 0), "ing": (1, 1), "cond": (2, 0), "allergen": (2, 1)}
GROUP_TITLE = {(1, 0): "has level", (1, 1): "contains"}


def _node_kind(node: str) -> str:
    return node.split(":", 1)[0]


def _short(text: str, room: float = 31) -> str:
    """Cut a name to fit its box: capitals count as wider than small letters."""
    width = 0.0
    for i, ch in enumerate(text):
        width += 1.35 if ch.isupper() else 1.0
        if width > room:
            return text[: max(i - 1, 1)] + "…"
    return text


def edge_style(e) -> str:
    """ "removed" (M1 took it out), "predicted" (M1 added or guessed it) or "fact"."""
    if e["status"] == "removed":
        return "removed"
    if e["source"] == "m1" or e["status"] == "predicted" or e["relation"] == "may_contain":
        return "predicted"
    return "fact"


SVG_MOTION = """<style>
.fk-n{opacity:0;animation:fkPop .5s ease-out forwards;transform-box:fill-box;
transform-origin:center}
.fk-e:not(.fk-d){stroke-dasharray:1;stroke-dashoffset:1;animation:fkDraw .8s ease-out forwards}
.fk-d{opacity:0;animation:fkFade .6s ease-out forwards}
.fk-hot{filter:drop-shadow(0 0 3px rgba(255,122,26,.75))}
.fk-glow{filter:drop-shadow(0 0 4px #ff7a1a)}
@keyframes fkDraw{to{stroke-dashoffset:0}}
@keyframes fkPop{from{opacity:0;transform:translateY(8px) scale(.96)}to{opacity:1;transform:none}}
@keyframes fkFade{to{opacity:1}}
@media (prefers-reduced-motion:reduce){.fk-n,.fk-d{animation:none;opacity:1}
.fk-e:not(.fk-d){animation:none;stroke-dashoffset:0}.fk-glow{display:none}}
</style>"""


def graph_svg(graph: Graph, edge_ids, cited=(), title: str = "") -> str:
    """The given edges, left to right: the dish; its levels and its ingredients (two labelled
    groups); the conditions and allergen groups they lead to. Cited edges are orange, M1's
    additions dashed, M1's removals red and crossed out. Plain SVG: no library."""
    edges = graph.edges.drop_duplicates("edge_id").set_index("edge_id")
    ids = [e for e in dict.fromkeys(edge_ids) if e in edges.index]
    if not ids:
        return ""
    cited = set(cited)
    rows = edges.loc[ids]
    nodes = list(dict.fromkeys([*rows["head"], *rows["tail"]]))
    groups: dict[tuple[int, int], list[str]] = {}
    for n in nodes:
        groups.setdefault(PLACE.get(_node_kind(n), (1, 1)), []).append(n)
    for k in groups:
        groups[k].sort(key=lambda n: graph.name(n).lower())
    cols = sorted({c for c, _ in groups})
    x_of = {c: 20 + i * COL_W for i, c in enumerate(cols)}
    first = max((len(v) for (c, g), v in groups.items() if g == 0 and c > 0), default=0)
    y0 = {0: TOP, 1: TOP + (first + 1) * ROW_H if first else TOP}
    pos = {}
    for (c, g), members in groups.items():
        for i, n in enumerate(members):
            pos[n] = (x_of[c], y0[g] + i * ROW_H)
    style_of = {eid: edge_style(e) for eid, e in rows.iterrows()}
    into = {}
    for eid, e in rows.iterrows():
        into.setdefault(e["tail"], []).append(style_of[eid])
    width = 20 + len(cols) * COL_W - (COL_W - BOX_W - 20)
    height = max(y for _, y in pos.values()) + BOX_H + 16
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
           f'style="max-width:{width}px;font-family:Inter,Arial,sans-serif;background:#fff;'
           f'border-radius:12px" role="img" aria-label="{html.escape(title or "graph")}">'
           + SVG_MOTION]
    col_of = {n: PLACE.get(_node_kind(n), (1, 1))[0] for n in pos}
    for (c, g), label in GROUP_TITLE.items():
        if (c, g) in groups and c in x_of:
            out.append(f'<text x="{x_of[c] + BOX_W / 2}" y="{y0[g] - 12}" text-anchor="middle" '
                       f'font-size="12" font-weight="700" fill="#5f6b7a">{label}</text>')
    for eid, e in rows.iterrows():          # edges first, under the boxes
        (x1, y1), (x2, y2) = pos[e["head"]], pos[e["tail"]]
        x1, y1, y2 = x1 + BOX_W, y1 + BOX_H / 2, y2 + BOX_H / 2
        mid, style, on = (x1 + x2) / 2, style_of[eid], eid in cited
        colour = ORANGE if on else REMOVED if style == "removed" else LINE
        dash = ' stroke-dasharray="6 4"' if style != "fact" else ""
        d = f"M{x1},{y1} C{mid},{y1} {mid},{y2} {x2},{y2}"
        delay = 0.25 + col_of[e["head"]] * 0.5
        motion = (f' pathLength="1" class="fk-e{" fk-hot" if on else ""}"' if not dash
                  else ' class="fk-e fk-d"')
        out.append(f'<path d="{d}" fill="none" stroke="{colour}" '
                   f'stroke-width="{3.5 if on else 1.6}"{dash}{motion} '
                   f'style="animation-delay:{delay:.2f}s"/>')
        if on:                                   # a glowing dot flows along each cited fact
            out.append(f'<circle r="4.5" fill="{ORANGE}" opacity="0" class="fk-glow">'
                       f'<animate attributeName="opacity" to="1" dur="0.01s" '
                       f'begin="{delay + 0.7:.2f}s" fill="freeze"/>'
                       f'<animateMotion dur="2.2s" begin="{delay + 0.7:.2f}s" '
                       f'repeatCount="indefinite" path="{d}"/></circle>')
        if col_of[e["head"]] > 0:                # second hop: say the relation
            label = RELATION_NAMES.get(e["relation"], e["relation"])
            out.append(f'<text x="{mid}" y="{(y1 + y2) / 2 - 5}" text-anchor="middle" '
                       f'font-size="11" fill="{"#c25400" if on else "#5f6b7a"}" '
                       f'font-weight="{700 if on else 400}" class="fk-n" '
                       f'style="animation-delay:{delay + 0.4:.2f}s">'
                       f'{html.escape(label)}</text>')
    seen_in_col: dict[int, int] = {}
    for n, (x, y) in pos.items():
        kind, name = _node_kind(n), graph.name(n)
        k = seen_in_col[col_of[n]] = seen_in_col.get(col_of[n], -1) + 1
        appear = col_of[n] * 0.5 + min(k, 12) * 0.04
        fill = LEVEL_FILL.get(n.rsplit(":", 1)[-1], "#fff") if kind == "level" else \
            NODE_FILL.get(kind, "#fff")
        ink = "#fff" if kind == "dish" else "#10223a"
        marks = set(into.get(n, []))
        gone, guessed = marks == {"removed"}, marks == {"predicted"}
        stroke = REMOVED if gone else "#10223a"
        dash = ' stroke-dasharray="5 3"' if guessed or gone else ""
        deco = ' text-decoration="line-through"' if gone else ""
        tag = "removed by M1" if gone else "M1 guess" if guessed else ""
        room = 19 if gone else 23 if guessed else 31
        centre = x + (BOX_W - 78) / 2 + 4 if tag else x + BOX_W / 2
        out.append(f'<g class="fk-n" style="animation-delay:{appear:.2f}s">'
                   f'<title>{html.escape(name)}{" (" + tag + ")" if tag else ""}</title>'
                   f'<rect x="{x}" y="{y}" width="{BOX_W}" height="{BOX_H}" rx="9" '
                   f'fill="{fill}" stroke="{stroke}" stroke-width="{1.6 if gone else 1}"{dash}/>'
                   f'<text x="{centre}" y="{y + BOX_H / 2 + 5}" text-anchor="middle" '
                   f'font-size="13" font-weight="600" fill="{REMOVED if gone else ink}"{deco}>'
                   f'{html.escape(_short(name, room))}</text>')
        if tag:
            out.append(f'<text x="{x + BOX_W - 8}" y="{y + BOX_H / 2 + 4}" text-anchor="end" '
                       f'font-size="10" font-weight="700" '
                       f'fill="{REMOVED if gone else "#5f6b7a"}">{tag}</text>')
        out.append("</g>")
    out.append("</svg>")
    return "".join(out)


def dish_edge_ids(graph: Graph, dish: str) -> list[str]:
    """A dish's neighbourhood: its ingredients (and M1's additions, guesses and removals, when
    the graph keeps them), its levels, the allergen groups of those ingredients and the
    guideline rules of those levels."""
    out = graph.out(dish)
    own = out[out["relation"].isin(["contains", "may_contain", "has_level"])]
    ings = set(own.loc[own["relation"] != "has_level", "tail"])
    levels = set(own.loc[own["relation"] == "has_level", "tail"])
    e = graph.edges
    groups = e[(e["relation"] == "in_group") & e["head"].isin(ings)]
    rules = e[e["relation"].isin(["limit_for", "avoid_for"]) & e["head"].isin(levels)]
    return [*own["edge_id"], *groups["edge_id"], *rules["edge_id"]]


# --------------------------------------------------------------------------- the pipeline
def is_arabic(text: str) -> bool:
    return any("؀" <= c <= "ۿ" for c in text)


def choice_label(name: str) -> str:
    return name.replace("_", " ").capitalize()


CONDITION_CHOICES = [(NONE, "")] + [(choice_label(c), schema.cond_id(c))
                                    for c in schema.CONDITIONS]
ALLERGEN_CHOICES = [(NONE, "")] + [(choice_label(a), schema.allergen_id(a))
                                   for a in schema.ALLERGENS]


def question_type(entities: dict) -> str | None:
    """The type of a question, from what the linker found in it; None = nothing is asked."""
    if entities["condition"] and entities["allergen"]:
        return "two_constraint"
    if entities["condition"]:
        return "suitability"
    if entities["allergen"]:
        return "allergen"
    return "level" if entities["nutrient"] else None


def default_ranker() -> str:
    """M2 stage 2 when its final checkpoints are in configs/m2.yaml, else BM25."""
    return "stage2" if (load_config("m2").get("checkpoints") or {}).get("final") else "bm25"


def load_examples(file: Path = EXAMPLES_FILE) -> list[dict]:
    """The tested questions of demo/examples.json ([] when it does not exist yet)."""
    if not file.exists():
        return []
    return json.loads(file.read_text(encoding="utf-8"))


@dataclass
class Demo:
    """Everything loaded once at start-up."""

    graph: Graph
    ranker: object
    aliases: pd.DataFrame
    rules: pd.DataFrame
    status: str = ""
    full: Graph | None = None      # the same graph with M1's removed edges (Explore tab)

    def __post_init__(self) -> None:
        self.full = self.full or self.graph
        self._edges = self.full.edges.drop_duplicates("edge_id").set_index("edge_id")[
            ["source", "source_ref"]]
        self._rules = self.rules.set_index("rule_id")["guideline"].to_dict()

    def full_question(self, question: str, condition: str, allergen: str) -> str:
        """The question plus the dropdown choices it does not name itself, in its language. What
        the question names wins, so the LLM and the retriever always read the same question."""
        found = link(question, self.aliases)
        arabic = is_arabic(question)
        lang = "ar" if arabic else "en"
        extra = []
        if condition and not found["condition"]:
            name = self.graph.name(condition, lang)
            extra.append(f"لشخص يعاني من {name}" if arabic else f"for someone with {name}")
        if allergen and not found["allergen"]:
            name = self.graph.name(allergen, lang)
            extra.append(f"مع حساسية من {name}" if arabic else f"with an allergy to {name}")
        return f"{question.strip()} ({' '.join(extra)})" if extra else question.strip()

    def source(self, edge_id: str) -> str:
        row = self._edges.loc[edge_id]
        ref = str(row["source_ref"])
        if row["source"] == "manual":
            if ref.startswith("rules.csv "):
                return f"Guideline: {self._rules[ref.removeprefix('rules.csv ')]}"
            return "Allergen map, by hand (EU Annex II groups)"
        name = SOURCE_NAMES[row["source"]]
        return name if row["source"] == "calc" else f"{name}: {ref}"

    def ask_full(self, question: str, condition: str = "", allergen: str = "") -> dict:
        """Everything about one answer: verdict, reason, the rows of the cited facts, the five
        facts given (``paths``), the cited numbers, and the raw LLM output."""
        out = {"verdict": "", "reason": "", "rows": [], "paths": [], "cited": [],
               "parse_ok": False, "raw_output": "", "type": None}
        if not question.strip():
            return {**out, "reason": "Type a question first."}
        asked = self.full_question(question, condition, allergen)
        found = retrieve(asked, self.graph, self.ranker, k=load_config("eval")["top_k"],
                         aliases=self.aliases)
        qtype = question_type(found["entities"])
        if qtype is None:
            return {**out, "reason": "Name a nutrient (fat, saturated fat, sugars, salt), a "
                    "condition or an allergy, in the question or in the lists."}
        res = answer(asked, qtype, found["paths"], "ar" if is_arabic(asked) else "en")
        out.update(type=qtype, paths=found["paths"], parse_ok=res["parse_ok"],
                   raw_output=res.get("raw_output", ""))
        if not res["parse_ok"]:
            return {**out, "verdict": "(no readable answer)",
                    "reason": "The LLM's answer could not be read. Try again."}
        rows = [[str(n), p["text"], "; ".join(dict.fromkeys(map(self.source, p["edge_ids"]))),
                 "PREDICTED" if p["predicted"] else ""]
                for n, p in enumerate(found["paths"], start=1) if n in res["cited"]]
        facts_say = self.facts_verdict(found["entities"], qtype, found["paths"])
        agrees = None if facts_say is None else verdict.verdicts_match(
            res["verdict"], facts_say, qtype)
        return {**out, "verdict": res["verdict"], "reason": res["reason"], "rows": rows,
                "cited": list(res["cited"]), "facts_verdict": facts_say, "agrees": agrees,
                "shown": facts_say or res["verdict"]}

    def facts_verdict(self, entities: dict, qtype: str, paths: list[dict]) -> str | None:
        """The verdict the five given facts lead to by our rule table (foodkg.verdict, the
        check behind "verdict follows from the cited facts"); None if they do not decide it."""
        from foodkg.eval.traceability import derive

        q = {"type": qtype, "nutrient": entities["nutrient"],
             "condition": entities["condition"], "allergen": entities["allergen"]}
        try:
            v = derive(q, paths, self.rules.to_dict("records"))
        except (ValueError, KeyError, TypeError):
            return None
        return None if verdict.UNKNOWN.lower() in v.lower() else v

    def ask(self, question: str, condition: str = "", allergen: str = ""
            ) -> tuple[str, str, list[list[str]]]:
        """(verdict, answer sentence, rows of the cited facts)."""
        r = self.ask_full(question, condition, allergen)
        return r.get("shown") or r["verdict"], r["reason"], r["rows"]

    def answer_graph(self, r: dict) -> str:
        """The five facts of an answer as a graph, the cited ones highlighted."""
        ids = [e for p in r["paths"] for e in p["edge_ids"]]
        cited = [e for n, p in enumerate(r["paths"], start=1) if n in r["cited"]
                 for e in p["edge_ids"]]
        return graph_svg(self.graph, ids, cited, "The facts the answer was given")

    def ask_ui(self, question: str, condition: str = "", allergen: str = ""):
        """The three outputs of the Ask tab: the result card, the graph card, the facts."""
        r = self.ask_full(question, condition, allergen)
        if not r["paths"]:
            return result_html(r), "", ""
        facts = table_html(["No.", "Fact", "Source"],
                           [[row[0], row[1] + (pill("M1 prediction") if row[3] else ""), row[2]]
                            for row in r["rows"]])
        graph = self.answer_graph(r)
        return result_html(r), card("Why: the five facts the answer was given", graph,
                                    "Cited facts are orange; M1's predictions are dashed."), \
            card("The cited facts and their sources", facts)

    def arab_dishes(self) -> list[tuple[str, str]]:
        """(name, node id) of every Arab dish, by name: the choices of the Explore tab."""
        ids = [n for n in self.full.nodes.index if n.startswith("dish:arab:")]
        return sorted(((self.graph.name(n), n) for n in ids), key=lambda x: x[0].lower())

    def explore(self, dish: str):
        """The Explore tab: one dish's neighbourhood as a graph card and a facts table, with
        M1's additions and removals marked."""
        if not dish:
            return ""
        g = self.full
        ids = dish_edge_ids(g, dish)
        e = g.edges.drop_duplicates("edge_id").set_index("edge_id").loc[ids]
        mark = {"removed": pill("removed by M1", REMOVED), "predicted": pill("M1 guess"),
                "fact": ""}
        rows = [[RELATION_NAMES.get(r["relation"], r["relation"]) + mark[edge_style(r)],
                 g.name(r["head"]), g.name(r["tail"]), self.source(eid)]
                for eid, r in e.iterrows()]
        return (card(g.name(dish), graph_svg(g, ids, title=g.name(dish)),
                     "Levels and ingredients in the middle; the conditions and allergen groups "
                     "they lead to on the right. Dashed: M1's guesses; red: links M1 removed.")
                + card("Its facts and their sources", table_html(list(DISH_COLUMNS), rows)))


def load(graph_version: str, ranker: str, seed: int) -> Demo:
    full = load_graph(graph_version, drop_removed=False)
    graph = Graph(full.nodes, full.edges[full.edges["status"] != "removed"])
    return Demo(graph, make_ranker(ranker, seed), default_aliases(),
                pd.read_csv(path("rules"), dtype=str, keep_default_na=False),
                f"Graph: {graph_version}. Retriever: {RANKER_NAMES[ranker]}.", full)


# --------------------------------------------------------------------------- tested examples
def pick_candidates(pool: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Up to ``n`` questions spread evenly over the 4 types and 2 languages, one dish at a time
    so the dishes vary; the order is the order to try them in."""
    rng = random.Random(seed)
    pool = list(pool)
    rng.shuffle(pool)
    cells: dict[tuple[str, str], list[dict]] = {}
    for q in pool:
        cells.setdefault((q["type"], q["lang"]), []).append(q)
    out, seen = [], set()
    while len(out) < n and any(cells.values()):
        for key in sorted(cells):
            bucket = cells[key]
            if not bucket:
                continue
            fresh = next((q for q in bucket if q["dish"] not in seen), bucket[0])
            bucket.remove(fresh)
            seen.add(fresh["dish"])
            out.append(fresh)
            if len(out) == n:
                break
    return out


def answered_right(r: dict, q: dict, rules) -> bool:
    """The demo's answer equals the reference and follows from the facts it cited."""
    from foodkg.eval.traceability import check

    if not r["parse_ok"] or not verdict.verdicts_match(r["verdict"], q["verdict"], q["type"]):
        return False
    facts = [{"n": n, **p} for n, p in enumerate(r["paths"], start=1)]
    line = {"parse_ok": True, "verdict": r["verdict"], "cited": r["cited"], "facts": facts,
            "raw_output": r["raw_output"]}
    return bool(check(line, q, rules)["supported"])


def make_examples(demo: Demo, n: int, seed: int = 0, max_tries: int = 400) -> list[dict]:
    """Run the demo on M2's generated questions about training dishes and keep the ones it
    answers right, up to n / 4 per type, spread over languages and dishes. The questions already
    in demo/examples.json stay and count; references of "I don't know" are skipped (a poor
    thing to show)."""
    train = set(json.loads(path("split").read_text(encoding="utf-8"))["train"])
    pool = []
    for name in ("m2_val", "m2_train"):
        with open(path(name), encoding="utf-8") as f:
            pool += [json.loads(line) for line in f if line.strip()]
    kept = load_examples()
    have = {q["question"] for q in kept}
    quota = {t: max(1, n // 4) for t in verdict.QUESTION_TYPES}
    for q in kept:
        quota[q["type"]] -= 1
    pool = [q for q in pool if q["dish"].removeprefix("dish:arab:") in train
            and q["question"] not in have and quota[q["type"]] > 0
            and verdict.UNKNOWN.lower() not in q["verdict"].lower()]
    rules = demo.rules.to_dict("records")
    tried = 0
    for q in pick_candidates(pool, len(pool), seed):
        if all(v <= 0 for v in quota.values()) or tried >= max_tries:
            break
        if quota[q["type"]] <= 0:
            continue
        tried += 1
        r = demo.ask_full(q["question"])
        if r["type"] == q["type"] and answered_right(r, q, rules):
            quota[q["type"]] -= 1
            kept.append({"question": q["question"], "type": q["type"], "lang": q["lang"],
                         "dish": q["dish"], "verdict": q["verdict"]})
            print(f"  kept {len(kept)} ({q['type']}): {q['question']} -> {r['verdict']}")
    print(f"tried {tried}; now {len(kept)} questions; still missing per type: {quota}")
    return kept


# --------------------------------------------------------------------------- the page
CSS = """
.gradio-container {max-width: 1280px !important; margin: 0 auto !important;}
footer {display: none !important;}
.fk-hero {background: linear-gradient(120deg, #10223a, #173a63, #10223a, #23466e);
           background-size: 300% 300%; animation: fkSky 14s ease infinite; color: #fff;
           border-radius: 18px; padding: 26px 30px; display: grid;
           grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr); gap: 20px; align-items: center;}
@media (max-width: 820px) {.fk-hero {grid-template-columns: minmax(0, 1fr);}}
.fk-stats {display: flex; flex-wrap: wrap; gap: 18px; margin-top: 16px;}
.fk-stat b {display: block; font-size: 24px; color: #ffb27a;}
.fk-stat span {font-size: 12px; color: #c9d7e6;}
@keyframes fkSky {0% {background-position: 0% 50%} 50% {background-position: 100% 50%}
                  100% {background-position: 0% 50%}}
@keyframes fkUp {from {opacity: 0; transform: translateY(10px)} to {opacity: 1; transform: none}}
@keyframes fkBadge {0% {opacity: 0; transform: scale(.6)} 70% {transform: scale(1.08)}
                    100% {opacity: 1; transform: scale(1)}}
@keyframes fkIn {from {opacity: 0} to {opacity: 1}}
@keyframes fkTurn {to {transform: rotate(360deg)}}
@keyframes fkStep {to {opacity: 1; color: #10223a}}
@keyframes fkStepDot {to {background: #ff7a1a; box-shadow: 0 0 0 4px rgba(255,122,26,.18)}}
.fk-card {animation: fkUp .45s ease-out both; transition: transform .2s, box-shadow .2s;}
.fk-card:hover {transform: translateY(-2px); box-shadow: 0 10px 24px rgba(16,34,58,.08);}
.fk-pop {opacity: 0; animation: fkBadge .5s ease-out forwards;}
.fk-slide {animation: fkUp .5s ease-out .45s both;}
.fk-fade {animation: fkIn .8s ease-out .6s both;}
.fk-spin {display: inline-block; width: 14px; height: 14px; border-radius: 50%;
          border: 2px solid #ffd2b0; border-top-color: #ff7a1a; vertical-align: -2px;
          animation: fkTurn .8s linear infinite;}
.fk-steplist {list-style: none; padding: 0; margin: 6px 0 0;}
.fk-step {opacity: .35; color: #8a96a6; font-size: 16px; padding: 7px 0;
          animation: fkStep .4s ease-out forwards;}
.fk-dot-step {display: inline-block; width: 10px; height: 10px; border-radius: 50%;
              background: #cfd8e3; margin-right: 12px; animation: inherit;
              animation-name: fkStepDot;}
@media (prefers-reduced-motion: reduce) {
  .fk-hero, .fk-card, .fk-pop, .fk-slide, .fk-fade, .fk-step, .fk-spin {animation: none !important;
    opacity: 1 !important;}}
.fk-hero h1 {font-size: 34px; line-height: 1.1; margin: 0 0 8px; color: #fff;}
.fk-hero p {font-size: 16px; margin: 0; color: #d7e3f0; max-width: 70ch;}
.fk-chips {margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px;}
.fk-chip {background: rgba(255,255,255,.12); border-radius: 999px; padding: 4px 12px;
          font-size: 13px; color: #fff;}
.fk-notice {margin-top: 14px; font-size: 13px; color: #ffd8b8;}
.fk-card {background: #fff; border: 1px solid #e3e8ef; border-radius: 16px; padding: 18px 20px;
          margin-bottom: 14px; color: #10223a;}
.fk-card-title {font-size: 13px; font-weight: 700; color: #5f6b7a; margin-bottom: 10px;}
.fk-empty {color: #5f6b7a; font-size: 15px; padding: 28px 18px;}
.fk-answer {font-size: 16px; margin-top: 12px; line-height: 1.5;}
.fk-note {font-size: 12px; color: #5f6b7a; margin-top: 8px;}
.fk-table {border-collapse: collapse; width: 100%; font-size: 14px;}
.fk-table th {text-align: left; color: #5f6b7a; font-weight: 600; padding: 6px 8px;
              border-bottom: 2px solid #e3e8ef;}
.fk-table td {padding: 7px 8px; border-bottom: 1px solid #eef2f6; vertical-align: top;}
.fk-steps {counter-reset: s; list-style: none; padding: 0;}
.fk-steps li {margin: 0 0 10px; padding-left: 34px; position: relative;}
.fk-steps li::before {counter-increment: s; content: counter(s); position: absolute; left: 0;
                      top: 0; width: 24px; height: 24px; border-radius: 50%; background: #ff7a1a;
                      color: #fff; font-weight: 700; text-align: center; line-height: 24px;}
"""
# Light theme always: the graph and the cards are drawn for a white page.
JS = """() => { const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') {
    u.searchParams.set('__theme', 'light'); window.location.replace(u); } }"""

def _hero_graph() -> str:
    """The header's small graph: hummus -> tahini -> sesame, hummus -> level -> heart, with
    glowing dots flowing along the edges (SVG animation, no script)."""
    paths = ["M100,100 C120,100 120,45 140,45", "M250,45 C275,45 275,45 300,45",
             "M100,100 C120,100 120,155 140,155", "M250,155 C275,155 275,155 300,155"]
    boxes = [(10, 84, 90, "#fff", "Hummus"), (140, 29, 110, "#e6f4fc", "tahini"),
             (300, 29, 95, "#fde8e8", "sesame"), (140, 139, 110, "#fff1d6", "sat. fat medium"),
             (300, 139, 95, "#eef0f3", "heart disease")]
    out = ['<svg viewBox="0 0 400 200" width="100%" style="max-width:420px" aria-hidden="true">',
           '<defs><filter id="fkg"><feGaussianBlur stdDeviation="2.5"/></filter></defs>',
           '<g stroke="#5b7aa0" stroke-width="2" fill="none">']
    out += [f'<path id="fkp{i}" d="{d}"/>' for i, d in enumerate(paths)]
    out.append('</g><g font-family="Inter,Arial" font-size="12" font-weight="700" '
               'text-anchor="middle">')
    out += [f'<rect x="{x}" y="{y}" width="{w}" height="32" rx="9" fill="{f}"/>'
            f'<text x="{x + w / 2}" y="{y + 21}" fill="#10223a">{t}</text>'
            for x, y, w, f, t in boxes]
    out.append('</g><g fill="#ff7a1a">')
    out += [f'<circle r="5" filter="url(#fkg)"><animateMotion dur="2s" begin="{b}s" '
            f'repeatCount="indefinite"><mpath href="#fkp{i}"/></animateMotion></circle>'
            for i, b in ((0, 0), (1, 1.0), (2, 0.5), (3, 1.5))]
    out.append("</g></svg>")
    return "".join(out)


HERO_GRAPH = _hero_graph()

HERO = ('<div class="fk-hero"><div><h1>Can I eat this dish?</h1><p>Ask about an Arab dish, in '
        'English or Arabic. The answer comes from a knowledge graph, and every fact behind it is '
        'shown, with its source.</p><div class="fk-stats">'
        '<div class="fk-stat"><b>101</b><span>Arab dishes</span></div>'
        '<div class="fk-stat"><b>4,889</b><span>graph nodes</span></div>'
        '<div class="fk-stat"><b>54,266</b><span>facts (edges)</span></div>'
        '<div class="fk-stat"><b>2</b><span>trained models: M1, M2</span></div></div>'
        '<div class="fk-chips"><span class="fk-chip">English · العربية</span>'
        '<span class="fk-chip">every fact cited</span></div>'
        f'<div class="fk-notice">{NOTICE}</div></div>{HERO_GRAPH}</div>')

HOW = """<div class="fk-card"><div class="fk-card-title">How an answer is made</div>
<ol class="fk-steps">
<li><b>Find the dish</b> and what is asked (a nutrient, a condition, an allergy) in the question,
English or Arabic.</li>
<li><b>Collect the graph paths</b> about that dish: dish → level → guideline rule → condition, and
dish → ingredient → allergen group.</li>
<li><b>M2 ranks them</b> and keeps the five best facts. M1, a graph neural network, checked and
repaired the graph before.</li>
<li><b>The language model</b> (Qwen2.5-7B) writes the answer from those five facts and
cites them.</li>
<li><b>Our rule table</b> computes the verdict from the same facts and checks the model's answer
against it.</li></ol></div>
<div class="fk-card"><div class="fk-card-title">What the colours mean</div>
<p><span style="color:#1f8a4c;font-weight:700">Green</span>: low, fine, does not contain.
<span style="color:#c77700;font-weight:700">Orange</span>: medium, limit, may contain.
<span style="color:#c62828;font-weight:700">Red</span>: high, avoid, contains.</p>
<p>In the graphs: orange lines are the facts the answer cited; dashed boxes and lines are M1's
predictions; red crossed-out boxes are links M1 removed as wrong.</p></div>"""


def theme():
    import gradio as gr

    return gr.themes.Soft(primary_hue="orange", neutral_hue="slate",
                          font=[gr.themes.GoogleFont("Inter"), "Arial", "sans-serif"])


def build_ui(demo: Demo):
    import gradio as gr  # the [demo] extra

    tested = load_examples()
    dishes = demo.arab_dishes()
    first_dish = next((n for _, n in dishes if n.endswith(":kafta")), dishes[0][1] if dishes
                      else None)

    def pick():
        q = random.choice(tested)["question"] if tested else random.choice(EXAMPLES)
        return q, "", ""

    shown = [next(q["question"] for q in tested if (q["type"], q["lang"]) == c)
             for c in [(t, lang) for t in verdict.QUESTION_TYPES for lang in ("en", "ar")]
             if any((q["type"], q["lang"]) == c for q in tested)] or list(EXAMPLES[:3])

    with gr.Blocks(title="Can I eat this dish?") as ui:
        gr.HTML(f"<style>{CSS}</style>" + HERO)
        with gr.Tab("Ask a question"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    question = gr.Textbox(label="Your question", lines=3,
                                          placeholder="e.g. Is kafta high in fat?  ·  "
                                                      "هل التبولة مناسبة لمريض السكري؟")
                    with gr.Row():
                        condition = gr.Dropdown(CONDITION_CHOICES, value="",
                                                label="Health condition (optional)")
                        allergen = gr.Dropdown(ALLERGEN_CHOICES, value="",
                                               label="Allergy (optional)")
                    with gr.Row():
                        ask_btn = gr.Button("Ask", variant="primary", size="lg")
                        rand_btn = gr.Button("Random tested question", variant="secondary",
                                             size="lg")
                    gr.HTML(f'<div class="fk-note">The random button picks one of {len(tested)} '
                            "questions about training dishes that the system answered correctly "
                            "in a check run before this demo.</div>" if tested else "")
                    gr.Examples([[q] for q in shown], inputs=[question],
                                label="Or try one of these")
                with gr.Column(scale=7):
                    result = gr.HTML(RESULT_EMPTY)
                    graph = gr.HTML()
                    facts = gr.HTML()
            inputs, outputs = [question, condition, allergen], [result, graph, facts]
            quiet = {"show_progress": "hidden"}
            for start in (ask_btn.click(thinking, None, outputs, **quiet),
                          question.submit(thinking, None, outputs, **quiet),
                          rand_btn.click(pick, None, inputs, **quiet).then(
                              thinking, None, outputs, **quiet)):
                start.then(demo.ask_ui, inputs, outputs, **quiet)
        with gr.Tab("Explore a dish"):
            dish = gr.Dropdown(dishes, value=first_dish, label="Pick an Arab dish")
            dish_view = gr.HTML()
            dish.change(demo.explore, dish, dish_view)
            ui.load(demo.explore, dish, dish_view)
        with gr.Tab("How it works"):
            gr.HTML(HOW)
        gr.HTML(f'<div class="fk-note" style="text-align:center">{html.escape(demo.status)}'
                "</div>")
    return ui


def launch(ui, share: bool) -> None:
    """Gradio 6 takes the theme, CSS and JS in launch(); older versions do not."""
    try:
        ui.launch(share=share, theme=theme(), css=CSS, js=JS)
    except TypeError:
        ui.launch(share=share)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="the M2 seed")
    parser.add_argument("--graph", choices=["toy", "v0", "repaired"], default="repaired")
    parser.add_argument("--ranker", choices=list(RANKER_NAMES), default=None,
                        help="default: M2 when configs/m2.yaml has final checkpoints, else bm25")
    parser.add_argument("--share", action="store_true", help="print a public link (Colab)")
    parser.add_argument("--make-examples", type=int, metavar="N", default=None,
                        help="fill demo/examples.json up to N / 4 tested questions per "
                        "type; then stop")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    demo = load(args.graph, args.ranker or default_ranker(), args.seed)
    print(demo.status)
    if args.make_examples:
        kept = make_examples(demo, args.make_examples, args.seed)
        EXAMPLES_FILE.write_text(json.dumps(kept, ensure_ascii=False, indent=1) + "\n",
                                 encoding="utf-8")
        print(f"wrote {EXAMPLES_FILE}: {len(kept)} questions")
        return
    for q in [q["question"] for q in load_examples()[:2]] or EXAMPLES[:2]:
        verdict_, sentence, rows = demo.ask(q)   # loads the LLM now, not at the first question
        print(f"{q}\n  {verdict_} | {sentence} | {len(rows)} cited facts")
    launch(build_ui(demo), args.share)


if __name__ == "__main__":
    main()
