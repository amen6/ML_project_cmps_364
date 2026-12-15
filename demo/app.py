"""Gradio demo: ask about an Arab dish in English or Arabic; see the verdict and the facts behind.

Owner: Member 1 (J24, J28). What the screen shows: demo/README.md. Tests: tests/test_demo.py.

The same pipeline as the system ``ours``: link -> candidate paths -> ranker -> top 5 facts ->
``foodkg.qa.answer``. The ranker is M2 once configs/m2.yaml has the final checkpoints, and BM25
(keywords) until then; the bottom of the page says which one is running.

One screen, for a phone or a laptop: type a question, or press the dice for a random tested
question. The answer is a verdict sticker, the model's sentence, and the five facts it was given
drawn as chains (the cited ones lit, each with its source); "Graph view" draws them as a graph.
On a wide screen a QR code of the page's own link lets a phone open it: the gradio.live link
changes at every launch, so a printed code would not last.

``demo/examples.json`` holds questions about training dishes only (LEAKAGE rule 20), taken from
M2's generated questions (m2_val, m2_train) and kept only when the demo answered them correctly
in a check run: the verdict equals the reference and follows from the cited facts
(``foodkg.eval.traceability.check``). Make it once, in Colab, with ``--make-examples 50``.
At start-up the demo answers each of them again (the LLM disk cache makes that quick) and puts on
the dice only those answered right in this session; then it loads the LLM, which cache hits never
do, so the first typed question does not wait minutes for it.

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
import re
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from foodkg import schema, verdict
from foodkg.config import load_config, path
from foodkg.graph.io import Graph, load_graph
from foodkg.qa.answer import answer
from foodkg.qa.link import link
from foodkg.qa.retrieve import default_aliases, retrieve
from foodkg.systems import v2 as v2sys
from foodkg.systems.graph_rag import make_ranker

NOTICE = "Research demo, not medical advice."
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
RELATION_NAMES = {"contains": "contains", "has_level": "has", "in_group": "in group",
                  "limit_for": "limit for", "avoid_for": "avoid for",
                  "may_contain": "may contain"}

# --------------------------------------------------------------------------- stickers and icons
GREEN, AMBER, RED, GREY = "#4ade80", "#fbbf24", "#f87171", "#cbd5e1"
INK, HOT, LINE, REMOVED = "#0b3b2c", "#16a34a", "#a8bfb0", "#dc2626"
TONES = {"low": "good", "fine": "good", "does not contain": "good",
         "medium": "mid", "limit": "mid", "may contain": "mid",
         "high": "bad", "avoid": "bad", "contains": "bad"}
TONE_COLOURS = {"good": GREEN, "mid": AMBER, "bad": RED, "idk": GREY}
FACES = {"good": "😋", "mid": "🤔", "bad": "😬", "idk": "🤷"}
NUTRIENT_ICONS = {"fat": "🧈", "saturated_fat": "🥓", "sugars": "🍬", "salt": "🧂"}
CONDITION_ICONS = {"diabetes": "🩸", "high_blood_pressure": "💓", "heart_disease": "❤️",
                   "overweight": "⚖️", "kidney_disease": "💧"}
ALLERGEN_ICONS = {"gluten": "🌾", "crustaceans": "🦐", "egg": "🥚", "fish": "🐟", "peanuts": "🥜",
                  "soy": "🌱", "milk": "🥛", "tree_nuts": "🌰", "celery": "🥬", "mustard": "🌭",
                  "sesame": "🥯", "sulphites": "🍷", "lupin": "🌼", "molluscs": "🦑"}
SOURCE_ICONS = {"lu": ("🧪", "LU lab"), "aub": ("📗", "AUB book"), "fndds": ("🥫", "USDA FNDDS"),
                "calc": ("🧮", "Calculated"), "usda": ("🥫", "USDA"), "llm": ("📖", "Recipe"),
                "m1": ("🤖", "M1")}
CONFETTI = "".join(f'<i style="--a:{a}deg;--c:{c};--k:{k}"></i>' for a, c, k in zip(
    range(0, 360, 30), ["#a3e635", "#fde047", "#22c55e", "#f472b6", "#38bdf8", "#fb923c"] * 2,
    [1, 0.6, 0.9, 0.5, 1, 0.7] * 2, strict=True))


def tone(part: str) -> str:
    """good / mid / bad for a verdict word, idk for anything else."""
    return TONES.get(verdict.normalize(part), "idk")


def nice(node: str) -> str:
    """'cond:high_blood_pressure' -> 'High blood pressure'."""
    return node.rsplit(":", 1)[-1].replace("_", " ").capitalize()


def topics(r: dict) -> list[str]:
    """What each part of the verdict is about, with its icon ("🧂 Salt"; a condition and an
    allergen for a two-constraint question)."""
    e = r.get("entities") or {}
    cond = (e.get("condition") or "").removeprefix("cond:")
    allergen = (e.get("allergen") or "").removeprefix("allergen:")
    nutrient = e.get("nutrient") or ""

    def tag(icons: dict, key: str) -> str:
        return f"{icons.get(key, '•')} {nice(key)}" if key else ""

    return {"level": [tag(NUTRIENT_ICONS, nutrient)],
            "suitability": [tag(CONDITION_ICONS, cond)],
            "allergen": [tag(ALLERGEN_ICONS, allergen)],
            "two_constraint": [tag(CONDITION_ICONS, cond), tag(ALLERGEN_ICONS, allergen)],
            }.get(r.get("type"), [])


def sticker(part: str, about: str, n: int) -> str:
    """One verdict part as a sticker that stamps down: green, amber, red or grey."""
    t = tone(part)
    return (f'<div class="fk-stk fk-{t}" style="--bg:{TONE_COLOURS[t]};--d:{0.08 + 0.22 * n:.2f}s;'
            f'--r:{(-3, 3)[n % 2]}deg">{CONFETTI if t == "good" else ""}'
            f'<div class="fk-stk-about">{html.escape(about)}</div>'
            f'<div class="fk-stk-v">{html.escape(part)}</div>'
            f'<div class="fk-stk-face">{FACES[t]}</div></div>')


def verdict_html(text: str, about=()) -> str:
    """The verdict as stickers, one per part ("limit | contains" gives two)."""
    if not text:
        return ""
    parts = [p.strip() for p in text.split("|")]
    about = [*about, *[""] * len(parts)][:len(parts)]
    stickers = (sticker(p, a, i) for i, (p, a) in enumerate(zip(parts, about, strict=True)))
    return '<div class="fk-stickers">' + "".join(stickers) + "</div>"


def check_html(r: dict) -> str:
    """One line: does the language model's own verdict follow from the facts?"""
    if r.get("agrees") is None:
        return ""
    if r["agrees"]:
        return '<div class="fk-check fk-ok">✅ The graph agrees</div>'
    said, facts = html.escape(r["verdict"]), html.escape(r["facts_verdict"])
    return (f'<div class="fk-check fk-warn">⚠️ The LLM said <b>{said}</b>, the graph facts give '
            f'<b>{facts}</b>: the sticker shows the facts.</div>')


def sentence_html(text: str) -> str:
    """The model's sentence; its [1] [2, 3] citations become little numbered bubbles."""
    def bubbles(m: re.Match) -> str:
        return "".join(f'<b class="fk-cite">{n.strip()}</b>' for n in m.group(1).split(","))

    if FOREIGN.search(text):         # Qwen now and then drifts into Chinese: not shown
        return ""
    body = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", bubbles, html.escape(text))
    return f'<p class="fk-say"{" dir=rtl" if is_arabic(text) else ""}>{body}</p>'


def _short(text: str, room: float = 31) -> str:
    """Cut a name to fit its box: capitals count as wider than small letters."""
    width = 0.0
    for i, ch in enumerate(text):
        width += 1.35 if ch.isupper() else 1.0
        if width > room:
            return text[: max(i - 1, 1)] + "…"
    return text


FOREIGN = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")


def card(body: str, extra: str = "") -> str:
    return f'<div class="fk-card {extra}">{body}</div>'


EMPTY = card('<div class="fk-plate">🍽️</div><div>Ask me, or roll the dice 🎲</div>', "fk-empty")
OOPS = card('<div class="fk-plate">😵</div><div>Oops, something went wrong. Try again!</div>',
            "fk-empty")
HINT = card('<div class="fk-plate">🤔</div><div>Ask about a dish and its<br><b>🧈 fat · 🥓 '
            'saturated fat · 🍬 sugars · 🧂 salt</b><br>a <b>🩺 condition</b> or an <b>🥜 '
            'allergy</b></div>', "fk-empty")
NOT_FOUND = card(f'<div class="fk-verdict">{verdict_html(verdict.UNKNOWN)}'
                 '<div class="fk-check fk-warn">🔍 That dish is not in our graph. '
                 'Try the dice 🎲</div></div>', "fk-res")
STEPS =("🔎 Dish", "🕸️ Graph", "🏅 M2 ranks", "✍️ LLM writes", "✅ Check")


def thinking_html() -> str:
    """Shown at once while an answer is made: a bubbling pot and the pipeline lighting up."""
    steps = "".join(f'<span style="--d:{0.15 + i * 0.75:.2f}s">{s}</span>'
                    for i, s in enumerate(STEPS))
    return card('<div class="fk-pot">🍲<i></i><i></i><i></i></div>'
                f'<div class="fk-steps">{steps}</div><div class="fk-timer">⏱️ 0 s</div>',
                "fk-think")


# --------------------------------------------------------------------------- graph drawing
NODE_FILL = {"dish": INK, "ing": "#dcfce7", "allergen": "#ffe4e6", "cond": "#e0f2fe"}
LEVEL_FILL = {"low": "#bbf7d0", "medium": "#fde68a", "high": "#fecaca"}
COL_W, BOX_W, BOX_H, ROW_H, TOP = 300, 240, 38, 52, 44
# column and group of each node kind: dish | level, ingredient | condition, allergen group
PLACE = {"dish": (0, 0), "level": (1, 0), "ing": (1, 1), "cond": (2, 0), "allergen": (2, 1)}
GROUP_TITLE = {(1, 0): "has level", (1, 1): "contains"}


def _node_kind(node: str) -> str:
    return node.split(":", 1)[0]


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
.fk-hot{filter:drop-shadow(0 0 3px rgba(22,163,74,.6))}
@keyframes fkDraw{to{stroke-dashoffset:0}}
@keyframes fkPop{from{opacity:0;transform:translateY(8px) scale(.96)}to{opacity:1;transform:none}}
@keyframes fkFade{to{opacity:1}}
@media (prefers-reduced-motion:reduce){.fk-n,.fk-d{animation:none;opacity:1}
.fk-e:not(.fk-d){animation:none;stroke-dashoffset:0}}
</style>"""


def graph_svg(graph: Graph, edge_ids, cited=(), title: str = "") -> str:
    """The given edges, left to right: the dish; its levels and its ingredients (two labelled
    groups); the conditions and allergen groups they lead to. Cited edges are green and thick,
    with a dot running along them; M1's additions dashed, M1's removals red and crossed out.
    Plain SVG: no library."""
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
           f'style="max-width:{width}px;font-family:Nunito,Arial,sans-serif;background:#fff" '
           f'role="img" aria-label="{html.escape(title or "graph")}">' + SVG_MOTION]
    col_of = {n: PLACE.get(_node_kind(n), (1, 1))[0] for n in pos}
    for (c, g), label in GROUP_TITLE.items():
        if (c, g) in groups and c in x_of:
            out.append(f'<text x="{x_of[c] + BOX_W / 2}" y="{y0[g] - 12}" text-anchor="middle" '
                       f'font-size="12" font-weight="800" fill="#3f6b57">{label}</text>')
    for eid, e in rows.iterrows():          # edges first, under the boxes
        (x1, y1), (x2, y2) = pos[e["head"]], pos[e["tail"]]
        x1, y1, y2 = x1 + BOX_W, y1 + BOX_H / 2, y2 + BOX_H / 2
        mid, style, on = (x1 + x2) / 2, style_of[eid], eid in cited
        colour = HOT if on else REMOVED if style == "removed" else LINE
        dash = ' stroke-dasharray="6 4"' if style != "fact" else ""
        d = f"M{x1},{y1} C{mid},{y1} {mid},{y2} {x2},{y2}"
        delay = 0.25 + col_of[e["head"]] * 0.5
        motion = (f' pathLength="1" class="fk-e{" fk-hot" if on else ""}"' if not dash
                  else ' class="fk-e fk-d"')
        out.append(f'<path d="{d}" fill="none" stroke="{colour}" '
                   f'stroke-width="{4 if on else 1.6}"{dash}{motion} '
                   f'style="animation-delay:{delay:.2f}s"/>')
        if on:                                   # a dot runs along each cited fact
            out.append(f'<circle r="5" fill="#a3e635" stroke="{INK}" stroke-width="1.5" '
                       f'opacity="0"><animate attributeName="opacity" to="1" dur="0.01s" '
                       f'begin="{delay + 0.7:.2f}s" fill="freeze"/>'
                       f'<animateMotion dur="2.2s" begin="{delay + 0.7:.2f}s" '
                       f'repeatCount="indefinite" path="{d}"/></circle>')
        if col_of[e["head"]] > 0:                # second hop: say the relation
            label = RELATION_NAMES.get(e["relation"], e["relation"])
            out.append(f'<text x="{mid}" y="{(y1 + y2) / 2 - 5}" text-anchor="middle" '
                       f'font-size="11" fill="{"#15803d" if on else "#3f6b57"}" '
                       f'font-weight="{800 if on else 600}" class="fk-n" '
                       f'style="animation-delay:{delay + 0.4:.2f}s">'
                       f'{html.escape(label)}</text>')
    seen_in_col: dict[int, int] = {}
    for n, (x, y) in pos.items():
        kind, name = _node_kind(n), graph.name(n)
        k = seen_in_col[col_of[n]] = seen_in_col.get(col_of[n], -1) + 1
        appear = col_of[n] * 0.5 + min(k, 12) * 0.04
        fill = LEVEL_FILL.get(n.rsplit(":", 1)[-1], "#fff") if kind == "level" else \
            NODE_FILL.get(kind, "#fff")
        ink = "#fff" if kind == "dish" else INK
        marks = set(into.get(n, []))
        gone, guessed = marks == {"removed"}, marks == {"predicted"}
        stroke = REMOVED if gone else INK
        dash = ' stroke-dasharray="5 3"' if guessed or gone else ""
        deco = ' text-decoration="line-through"' if gone else ""
        tag = "removed by M1" if gone else "M1 guess" if guessed else ""
        room = 19 if gone else 23 if guessed else 31
        centre = x + (BOX_W - 78) / 2 + 4 if tag else x + BOX_W / 2
        out.append(f'<g class="fk-n" style="animation-delay:{appear:.2f}s">'
                   f'<title>{html.escape(name)}{" (" + tag + ")" if tag else ""}</title>'
                   f'<rect x="{x}" y="{y}" width="{BOX_W}" height="{BOX_H}" rx="12" '
                   f'fill="{fill}" stroke="{stroke}" stroke-width="2"{dash}/>'
                   f'<text x="{centre}" y="{y + BOX_H / 2 + 5}" text-anchor="middle" '
                   f'font-size="13" font-weight="800" fill="{REMOVED if gone else ink}"{deco}>'
                   f'{html.escape(_short(name, room))}</text>')
        if tag:
            out.append(f'<text x="{x + BOX_W - 8}" y="{y + BOX_H / 2 + 4}" text-anchor="end" '
                       f'font-size="10" font-weight="800" '
                       f'fill="{REMOVED if gone else "#3f6b57"}">{tag}</text>')
        out.append("</g>")
    out.append("</svg>")
    return "".join(out)


# --------------------------------------------------------------------------- QR code
# A QR code of the page's own link (byte mode, error correction M, versions 1-6: up to 106
# bytes), drawn as SVG. Written here because the [demo] extra has gradio only.
_QR_ECC = (10, 16, 26, 18, 24, 16)     # error-correction codewords per block, level M, v1-6
_QR_BLOCKS = (1, 1, 1, 2, 2, 4)        # error-correction blocks, level M, v1-6
_QR_MASKS = (
    lambda x, y: (x + y) % 2 == 0, lambda x, y: y % 2 == 0, lambda x, y: x % 3 == 0,
    lambda x, y: (x + y) % 3 == 0, lambda x, y: (x // 3 + y // 2) % 2 == 0,
    lambda x, y: x * y % 2 + x * y % 3 == 0, lambda x, y: (x * y % 2 + x * y % 3) % 2 == 0,
    lambda x, y: ((x + y) % 2 + x * y % 3) % 2 == 0,
)


def _gf_mul(x: int, y: int) -> int:
    z = 0
    for i in reversed(range(8)):
        z = (z << 1) ^ ((z >> 7) * 0x11D)
        z ^= ((y >> i) & 1) * x
    return z


def _rs_remainder(data: list[int], degree: int) -> list[int]:
    """Reed-Solomon error-correction codewords of ``data`` (GF(256), generator root 2)."""
    gen, root = [0] * (degree - 1) + [1], 1
    for _ in range(degree):
        for j in range(degree):
            gen[j] = _gf_mul(gen[j], root) ^ (gen[j + 1] if j + 1 < degree else 0)
        root = _gf_mul(root, 2)
    rem = [0] * degree
    for b in data:
        factor = b ^ rem.pop(0)
        rem = [r ^ _gf_mul(g, factor) for r, g in zip([*rem, 0], gen, strict=True)]
    return rem


def _qr_codewords(data: bytes) -> tuple[int, list[int]]:
    """(version, the interleaved data and error-correction codewords)."""
    for ver in range(1, 7):
        raw = ((16 * ver + 128) * ver + 64 - (25 if ver >= 2 else 0)) // 8
        ecc, nblocks = _QR_ECC[ver - 1], _QR_BLOCKS[ver - 1]
        cap = raw - ecc * nblocks
        if 12 + 8 * len(data) <= 8 * cap:
            break
    else:
        raise ValueError(f"too long for a version 1-6 QR code: {len(data)} bytes")
    bits = [0, 1, 0, 0] + [(len(data) >> i) & 1 for i in range(7, -1, -1)]
    for b in data:
        bits += [(b >> i) & 1 for i in range(7, -1, -1)]
    bits += [0] * min(4, 8 * cap - len(bits))
    bits += [0] * (-len(bits) % 8)
    words = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    words += [(0xEC, 0x11)[i % 2] for i in range(cap - len(words))]
    short, short_len = nblocks - raw % nblocks, raw // nblocks
    blocks, k = [], 0
    for i in range(nblocks):
        n = short_len - ecc + (i >= short)
        dat = words[k:k + n]
        k += n
        blocks.append(dat + [0] * (i < short) + _rs_remainder(dat, ecc))
    return ver, [blk[i] for i in range(short_len + 1) for j, blk in enumerate(blocks)
                 if i != short_len - ecc or j >= short]


def _qr_penalty(m: list[list[bool]]) -> int:
    """The standard mask penalty: long runs, 2x2 blocks, finder look-alikes, dark balance."""
    n, score = len(m), 0
    finder = [True, False, True, True, True, False, True] + [False] * 4
    for line in m + [list(col) for col in zip(*m, strict=True)]:
        run = 1
        for a, b in zip(line, line[1:], strict=False):
            run = run + 1 if a == b else 1
            score += 3 if run == 5 else 1 if run > 5 else 0
        padded = [False] * 4 + line + [False] * 4
        for i in range(len(padded) - 10):
            window = padded[i:i + 11]
            score += 40 * (window == finder) + 40 * (window == finder[::-1])
    for y in range(n - 1):
        for x in range(n - 1):
            score += 3 * (m[y][x] == m[y][x + 1] == m[y + 1][x] == m[y + 1][x + 1])
    return score + 10 * (abs(sum(map(sum, m)) * 20 - n * n * 10) // (n * n))


def qr_matrix(text: str, mask: int | None = None) -> list[list[bool]]:
    """The QR code of ``text`` as rows of booleans (True = dark), without the quiet zone. The
    mask with the lowest penalty is used unless ``mask`` is given."""
    ver, words = _qr_codewords(text.encode("utf-8"))
    size = 4 * ver + 17
    dark = [[False] * size for _ in range(size)]
    fixed = [[False] * size for _ in range(size)]

    def put(x: int, y: int, v: bool) -> None:
        dark[y][x], fixed[y][x] = v, True

    def format_bits(m: int) -> None:                       # level M (00) + mask, BCH coded
        rem = m
        for _ in range(10):
            rem = (rem << 1) ^ ((rem >> 9) * 0x537)
        bit = [((m << 10 | rem) ^ 0x5412) >> i & 1 == 1 for i in range(15)]
        for i in range(6):
            put(8, i, bit[i])
        put(8, 7, bit[6])
        put(8, 8, bit[7])
        put(7, 8, bit[8])
        for i in range(9, 15):
            put(14 - i, 8, bit[i])
        for i in range(8):
            put(size - 1 - i, 8, bit[i])
        for i in range(8, 15):
            put(8, size - 15 + i, bit[i])
        put(8, size - 8, True)

    for i in range(size):                                  # timing patterns
        put(6, i, i % 2 == 0)
        put(i, 6, i % 2 == 0)
    for cx, cy in ((3, 3), (size - 4, 3), (3, size - 4)):  # finders and their separators
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                if 0 <= cx + dx < size and 0 <= cy + dy < size:
                    put(cx + dx, cy + dy, max(abs(dx), abs(dy)) not in (2, 4))
    if ver >= 2:                                           # the one alignment pattern
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                put(size - 7 + dx, size - 7 + dy, max(abs(dx), abs(dy)) != 1)
    format_bits(0)                                         # reserve the format areas
    i, right = 0, size - 1
    while right >= 1:                                      # codewords, zigzag up and down
        if right == 6:
            right = 5
        for vert in range(size):
            for j in range(2):
                x = right - j
                y = size - 1 - vert if (right + 1) & 2 == 0 else vert
                if not fixed[y][x] and i < 8 * len(words):
                    dark[y][x] = (words[i >> 3] >> (7 - (i & 7))) & 1 == 1
                    i += 1
        right -= 2
    data = [row[:] for row in dark]
    best: tuple[int, list[list[bool]]] | None = None
    for m in range(8) if mask is None else (mask,):
        for y in range(size):
            for x in range(size):
                dark[y][x] = data[y][x] ^ (not fixed[y][x] and _QR_MASKS[m](x, y))
        format_bits(m)
        score = _qr_penalty(dark)
        if best is None or score < best[0]:
            best = (score, [row[:] for row in dark])
    return best[1]


def qr_svg(text: str) -> str:
    """The QR code of ``text`` as SVG, with its quiet zone of 4 modules."""
    m = qr_matrix(text)
    n = len(m) + 8
    d = "".join(f"M{x + 4},{y + 4}h1v1h-1z" for y, row in enumerate(m)
                for x, v in enumerate(row) if v)
    return (f'<svg viewBox="0 0 {n} {n}" shape-rendering="crispEdges" role="img" '
            f'aria-label="QR code of this page"><rect width="{n}" height="{n}" fill="#fff"/>'
            f'<path d="{d}" fill="{INK}"/></svg>')


def qr_card(url: str) -> str:
    """The "scan me" card of the page's link; empty when there is no usable link."""
    if not url.startswith(("http://", "https://")):
        return ""
    try:
        code = qr_svg(url)
    except ValueError:
        return ""
    return f'<div class="fk-qr">{code}<b>📱 Scan me</b></div>'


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


MEMO_SIZE = 2000


@dataclass
class Demo:
    """Everything loaded once at start-up."""

    graph: Graph
    ranker: object
    aliases: pd.DataFrame
    rules: pd.DataFrame
    status: str = ""
    full: Graph | None = None      # the same graph with M1's removed edges
    tested: list[dict] = field(default_factory=list)   # the dice's questions (warm_up)
    memo: dict[str, dict] = field(default_factory=dict)  # question -> answer, this session
    v2_graph: Graph | None = None   # v2's graph (D65: v0); None = v2 not shown
    v2_cfg: object | None = None    # v2's switches (results/v2/choice.json)
    slips: list[dict] = field(default_factory=list)    # training-dish questions v1 misses

    def __post_init__(self) -> None:
        self.full = self.full or self.graph
        self._rows = self.full.edges.drop_duplicates("edge_id").set_index("edge_id")
        self._edges = self._rows[["source", "source_ref"]]
        self._rules = self.rules.set_index("rule_id")["guideline"].to_dict()
        self._bag: list[str] = []
        self._slip_bag: list[str] = []
        self._lock = threading.Lock()   # one pipeline run at a time (one T4)

    def full_question(self, question: str, condition: str, allergen: str) -> str:
        """The question plus the condition and allergy choices it does not name itself, in its
        language. What the question names wins, so the LLM and the retriever always read the
        same question."""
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
        facts given (``paths``), the cited numbers, what the linker found (``entities``) and the
        raw LLM output."""
        out = {"verdict": "", "reason": "", "rows": [], "paths": [], "cited": [],
               "parse_ok": False, "raw_output": "", "type": None, "entities": {}}
        if not question.strip():
            return {**out, "reason": "Type a question first."}
        asked = self.full_question(question, condition, allergen)
        found = retrieve(asked, self.graph, self.ranker, k=load_config("eval")["top_k"],
                         aliases=self.aliases)
        qtype = question_type(found["entities"])
        out["entities"] = found["entities"]
        if qtype is None:
            return {**out, "reason": "Name a nutrient (fat, saturated fat, sugars, salt), a "
                    "condition or an allergy."}
        out["v2"] = self.v2_answer(asked, qtype)
        if not found["entities"].get("dish") or not found["paths"]:
            # no graph facts to answer from: "I don't know" at once, the LLM is not asked
            return {**out, "type": qtype, "verdict": verdict.UNKNOWN, "shown": verdict.UNKNOWN,
                    "reason": "That dish is not in the graph."}
        try:
            res = answer(asked, qtype, found["paths"], "ar" if is_arabic(asked) else "en")
        except LLMOffline:
            return {**out, "type": qtype, "paths": found["paths"], "offline": True,
                    "reason": "The language model is offline (no GPU in this session)."}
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

    def v2_answer(self, asked: str, qtype: str) -> dict | None:
        """v2 on the same question (D65): its graph, M2, complete facts, the rule table."""
        if self.v2_graph is None or self.v2_cfg is None:
            return None
        try:
            a = v2sys.answer({"question": asked, "type": qtype}, self.v2_graph, self.ranker,
                             self.rules.to_dict("records"), self.aliases, self.v2_cfg,
                             load_config("eval")["top_k"])
        except Exception:                      # v2 never breaks the v1 answer
            traceback.print_exc()
            return None
        return {"verdict": a["verdict"], "cited": a["cited"],
                "facts": [a["facts"][n - 1] for n in a["cited"]]}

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

    def answer_for(self, question: str) -> dict:
        """``ask_full``, remembered for this session: the pipeline is deterministic (greedy
        LLM), so the second time a question is asked its answer is shown at once."""
        q = question.strip()
        if q in self.memo:              # never waits for the lock
            return self.memo[q]
        with self._lock:
            if q in self.memo:
                return self.memo[q]
            r = self.ask_full(q)
        if r["parse_ok"]:
            if len(self.memo) >= MEMO_SIZE:
                self.memo.pop(next(iter(self.memo)))
            self.memo[q] = r
        return r

    def warm_up(self, tested: list[dict]) -> None:
        """Answer every tested question once and put on the dice only those answered right in
        this session (same check as ``--make-examples``); the answers stay in ``memo``."""
        rules = self.rules.to_dict("records")
        t0 = time.time()
        for q in tested:
            try:
                r = self.answer_for(q["question"])
                e = r["entities"]
                ok = (r["type"] == q["type"] and e.get("dish") == q["dish"] and answered_right(
                    r, {**q, "nutrient": e["nutrient"], "condition": e["condition"],
                        "allergen": e["allergen"]}, rules))
            except Exception:                          # one bad question never stops the demo
                traceback.print_exc()
                ok = False
            if ok:
                self.tested.append(q)
            else:
                print(f"  not on the dice (answered differently now): {q['question']}")
        print(f"dice: {len(self.tested)} of {len(tested)} tested questions answered right "
              f"({time.time() - t0:.0f} s)")

    def pick(self) -> str:
        """A random question for the dice: every tested question once before any comes back."""
        if not self._bag:
            self._bag = [q["question"] for q in self.tested] or list(EXAMPLES)
            random.shuffle(self._bag)
        return self._bag.pop()

    def find_slips(self, pool: list[dict], tries: int = 40, keep: int = 12) -> None:
        """Training-dish questions (the validation set, never a test set) that v1 answers wrong
        and v2 right in this session: the questions of the "v1 vs v2" dice."""
        t0 = time.time()
        for q in pool[:tries]:
            if len(self.slips) >= keep:
                break
            try:
                r = self.answer_for(q["question"])
                two = r.get("v2") or {}
                if (r["type"] == q["type"] and r["parse_ok"] and two
                        and not verdict.verdicts_match(r["verdict"], q["reference_verdict"],
                                                       q["type"])
                        and verdict.verdicts_match(two["verdict"], q["reference_verdict"],
                                                   q["type"])):
                    self.slips.append(q)
            except Exception:
                traceback.print_exc()
        print(f"v1 vs v2 dice: {len(self.slips)} questions ({time.time() - t0:.0f} s)")

    def pick_slip(self) -> str:
        """A question where v1 slips and v2 does not; the normal dice when there is none."""
        if not self.slips:
            return self.pick()
        if not self._slip_bag:
            self._slip_bag = [q["question"] for q in self.slips]
            random.shuffle(self._slip_bag)
        return self._slip_bag.pop()

    def answer_graph(self, r: dict) -> str:
        """The five facts of an answer as a graph, the cited ones highlighted."""
        ids = [e for p in r["paths"] for e in p["edge_ids"]]
        cited = [e for n, p in enumerate(r["paths"], start=1) if n in r["cited"]
                 for e in p["edge_ids"]]
        return graph_svg(self.graph, ids, cited, "The facts the answer was given")

    # ----------------------------------------------------------------------- the answer card
    def node_chip(self, node: str, guess: bool = False) -> str:
        kind = _node_kind(node)
        extra = ""
        if kind == "level":
            _, nutrient, level = (node.split(":") + ["", ""])[:3]
            text = f"{NUTRIENT_ICONS.get(nutrient, '')} {nice(nutrient)}: {level}"
            extra = f" fk-lvl-{level}"
        elif kind == "allergen":
            text = f"{ALLERGEN_ICONS.get(node.split(':')[-1], '')} {self.graph.name(node)}"
        elif kind == "cond":
            text = f"{CONDITION_ICONS.get(node.split(':')[-1], '')} {self.graph.name(node)}"
        else:
            text = self.graph.name(node)
        return (f'<span class="fk-node fk-k-{kind}{extra}{" fk-guess" if guess else ""}">'
                f"{html.escape(text.strip())}</span>")

    def source_chip(self, edge_id: str) -> str:
        """A short source tag (icon, name, reference); the whole source shows on hover."""
        row = self._edges.loc[edge_id]
        src, ref = row["source"], str(row["source_ref"])
        if src == "manual":
            rule = ref.removeprefix("rules.csv ")
            icon, text = ("📏", self._rules[rule].split(",")[0]) if ref.startswith(
                "rules.csv ") else ("🏷️", "Allergen map")
        else:
            icon, name = SOURCE_ICONS.get(src, ("📌", src))
            text = name if src == "calc" or not ref else f"{name} · {_short(ref, 22)}"
        return (f'<span class="fk-src" title="{html.escape(self.source(edge_id))}">{icon} '
                f"{html.escape(text)}</span>")

    def fact_html(self, n: int, p: dict, on: bool) -> str:
        """One of the five facts as a chain dish -> ... with its sources; lit when cited."""
        try:
            rows = self._rows.loc[p["edge_ids"]]
            chain = [self.node_chip(rows.iloc[0]["head"])]
            for _, e in rows.iterrows():
                chain.append(f'<span class="fk-rel">{RELATION_NAMES.get(e["relation"], "")}'
                             "</span>")
                chain.append(self.node_chip(e["tail"], edge_style(e) == "predicted"))
            srcs = "".join(dict.fromkeys(map(self.source_chip, p["edge_ids"])))
        except (KeyError, IndexError):
            chain, srcs = [f'<span class="fk-node">{html.escape(p["text"])}</span>'], ""
        if p.get("predicted"):
            srcs += '<span class="fk-src fk-m1">🤖 M1 prediction</span>'
        return (f'<li class="fk-fact{" fk-on" if on else ""}" style="--d:{0.5 + 0.12 * n:.2f}s">'
                f'<span class="fk-num">{n}</span><div class="fk-chain">{"".join(chain)}</div>'
                f'<div class="fk-srcs">{srcs}</div></li>')

    def result_html(self, r: dict) -> str:
        """The answer card: dish, verdict stickers, the check, the sentence, the five facts."""
        if not r["entities"] and not r["paths"]:
            return EMPTY if not r["reason"] else card(
                '<div class="fk-plate">✏️</div><div>Type a question first</div>', "fk-empty")
        if r["type"] is None:
            return HINT
        dish = r["entities"].get("dish")
        if not dish or not r["paths"]:
            return NOT_FOUND
        if not r["parse_ok"] and not r.get("offline"):
            return OOPS
        en, ar = self.graph.name(dish), self.graph.name(dish, "ar")
        names = html.escape(en) + (f' · <span dir="rtl">{html.escape(ar)}</span>'
                                   if ar and ar != en else "")
        head = f'<div class="fk-dish">🍽️ {names}</div>'
        shown = r.get("shown") or r["verdict"]
        two = r.get("v2")
        if two:
            body = [f'<div class="fk-verdict">{head}</div>', self.versus_html(r, two)]
        else:
            body = [f'<div class="fk-verdict">{head}{verdict_html(shown, topics(r))}'
                    f"{check_html(r)}</div>", sentence_html(r["reason"])]
        if r["paths"]:
            facts = "".join(self.fact_html(n, p, n in r["cited"])
                            for n, p in enumerate(r["paths"], start=1))
            if two and two["facts"]:
                read = "".join(self.fact_html(n, p, True)
                               for n, p in enumerate(two["facts"], start=1))
                body.append(f'<details class="fk-more fk-v2read"><summary>📏 What v2 read '
                            f'({len(two["facts"])} facts)</summary><ol class="fk-facts">{read}'
                            "</ol></details>")
            body.append(f'<div class="fk-why"><div class="fk-why-t">🕸️ Why? (v1\'s five facts)</div>'
                        f'<ol class="fk-facts">{facts}</ol>'
                        f'<details class="fk-more"><summary>🕸️ Graph view</summary>'
                        f'<div class="fk-svg">{self.answer_graph(r)}</div></details></div>')
        return card("".join(body), "fk-res")

    def versus_html(self, r: dict, two: dict) -> str:
        """v1 (the language model reads M2's five facts) beside v2 (the rule table reads the
        graph facts, D65), with one line when they differ."""
        if r.get("offline"):
            v1 = ('<div class="fk-vs-col"><div class="fk-vs-t">v1 · the language model</div>'
                  '<div class="fk-plate">🔌</div><div class="fk-vs-note">Offline in this '
                  'session (no GPU). Questions asked before still show v1.</div></div>')
            v2 = (f'<div class="fk-vs-col fk-vs-2"><div class="fk-vs-t">v2 · the rule table'
                  f'</div>{verdict_html(two["verdict"], topics(r))}<div class="fk-vs-note">'
                  f'From {len(two["facts"])} graph facts, read by our guideline rules</div></div>')
            return f'<div class="fk-vs">{v1}{v2}</div>'
        same = verdict.verdicts_match(r["verdict"], two["verdict"], r["type"])
        line = ('<div class="fk-check fk-ok">✅ v1 and v2 agree</div>' if same else
                '<div class="fk-check fk-warn">⚖️ They differ: v2 takes the verdict the graph '
                'facts give under our rules, so it cannot misread a fact</div>')
        v1 = (f'<div class="fk-vs-col"><div class="fk-vs-t">v1 · the language model</div>'
              f'{verdict_html(r["verdict"], topics(r))}{sentence_html(r["reason"])}</div>')
        n = len(two["facts"])
        v2 = (f'<div class="fk-vs-col fk-vs-2"><div class="fk-vs-t">v2 · the rule table</div>'
              f'{verdict_html(two["verdict"], topics(r))}<div class="fk-vs-note">From '
              f'{n} graph fact{"s" if n != 1 else ""}, read by our guideline rules</div></div>')
        return f'<div class="fk-vs">{v1}{v2}</div><div class="fk-verdict">{line}</div>'

    def ask_ui(self, question: str) -> str:
        """The answer card for a question; a friendly card instead of an error."""
        try:
            return self.result_html(self.answer_for(question or ""))
        except Exception:
            traceback.print_exc()
            return OOPS


V2_CHOICE = Path(__file__).resolve().parent.parent / "results" / "v2" / "choice.json"


def load(graph_version: str, ranker: str, seed: int, with_v2: bool = True) -> Demo:
    full = load_graph(graph_version, drop_removed=False)
    graph = Graph(full.nodes, full.edges[full.edges["status"] != "removed"])
    v2_graph = v2_cfg = None
    if with_v2 and V2_CHOICE.exists():
        v2_cfg = v2sys.Config(**json.loads(V2_CHOICE.read_text(encoding="utf-8"))["config"])
        v2_graph = load_graph(v2_cfg.graph)
    return Demo(graph, make_ranker(ranker, seed), default_aliases(),
                pd.read_csv(path("rules"), dtype=str, keep_default_na=False),
                f"Graph: {graph_version} · Retriever: {RANKER_NAMES[ranker]} · "
                f"LLM: {load_config('llm')['model'].split('/')[-1]}"
                + (f" · v2: {v2_cfg.name()}" if v2_cfg else ""), full,
                v2_graph=v2_graph, v2_cfg=v2_cfg)


def slip_pool() -> list[dict]:
    """Validation questions (training dishes only) worded cleanly enough to show: suitability
    in both languages and English two-constraint ones, no dish name with a digit."""
    file = path("val_questions")
    if not file.exists():
        return []
    qs = [json.loads(line) for line in open(file, encoding="utf-8") if line.strip()]
    return [q for q in qs if not re.search(r"\d", q["question"])
            and (q["type"] == "suitability" or (q["type"] == "two_constraint"
                                                and q["lang"] == "en"))]


class LLMOffline(RuntimeError):
    """No GPU in this session: the language model cannot write a new answer."""


def go_offline() -> None:
    """No-GPU mode: answers in the LLM's disk cache still show (a cache hit never loads the
    model); a new question gets LLMOffline instead of a minutes-long load. v2 needs no LLM."""
    from foodkg import llm

    def offline(*_a, **_k):
        raise LLMOffline("no GPU in this session")

    llm._run_backend = offline


def load_llm() -> None:
    """Load the LLM and run it once now. Tested questions are disk-cache hits, which never load
    the model, so without this the first typed question would wait minutes for it. foodkg.llm
    has no public way to load without generating, hence its private loader."""
    from foodkg import llm

    t0 = time.time()
    llm._run_backend(["Reply with OK."], system=None, max_new_tokens=2, cfg=load_config("llm"))
    print(f"LLM ready ({time.time() - t0:.0f} s)")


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
def _sky() -> str:
    """The background: three soft green blobs drifting and food floating up (CSS only)."""
    foods = ["🥙", "🧆", "🥗", "🍋", "🌿", "🍅", "🍆", "🥒", "🧄", "🥕", "🍞", "🥜", "🍉", "🧅"]
    spans = "".join(f'<span style="--x:{(i * 37 + 5) % 94}%;--s:{24 + (i * 7) % 20}px;'
                    f'--t:{17 + (i * 5) % 13}s;--d:-{(i * 2.9) % 26:.1f}s;'
                    f'--r:{(-1) ** i * (120 + 25 * i)}deg">{f}</span>' for i, f in enumerate(foods))
    return ('<div class="fk-sky" aria-hidden="true"><b class="fk-blob fk-b1"></b>'
            f'<b class="fk-blob fk-b2"></b><b class="fk-blob fk-b3"></b>{spans}</div>')


HERO = ('<div class="fk-hero"><div class="fk-logo" aria-hidden="true"><span>🥙</span></div>'
        '<h1 class="fk-title"><span style="--d:.05s">Can</span> <span style="--d:.15s">I</span> '
        '<span class="fk-eat" style="--d:.27s">eat</span> <span style="--d:.4s">it?</span></h1>'
        '<p class="fk-sub">Arab dishes · ask in English or عربي</p></div>')

FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
         '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Baloo+Bhaijaan+2:'
         'wght@500;700;800&family=Fredoka:wght@500;600;700&family=Nunito:wght@600;700;800;900'
         '&display=swap"><meta name="theme-color" content="#4ade80">')

CSS = """
:root{--ink:#0b3b2c;--leaf:#16a34a;--mint:#dcfce7;--lime:#bef264;--sun:#fde047;--soft:#3f6b57}
html,body{background:#effcf1 !important}
body{background:radial-gradient(1100px 600px at 0% -10%,#d9f99d 0,transparent 60%),
  radial-gradient(900px 520px at 105% 5%,#a7f3d0 0,transparent 55%),
  linear-gradient(180deg,#f0fdf4,#ecfdf5) !important;background-attachment:fixed !important}
.gradio-container{background:transparent !important;max-width:920px !important;
  width:100% !important;margin:0 auto !important;padding:12px 14px 34px !important;
  position:relative;z-index:1;color:var(--ink) !important;
  font-family:'Nunito','Baloo Bhaijaan 2',system-ui,sans-serif !important}
.gradio-container .main,.gradio-container .wrap,.gradio-container .contain{background:transparent}
.gradio-container .main,.gradio-container .main.fillable{padding:0 !important}
.gradio-container .html-container{padding:0 !important}
footer{display:none !important}
.fk-sky{position:fixed;inset:0;z-index:-1;pointer-events:none;overflow:hidden}
.fk-sky span{position:absolute;left:var(--x);bottom:-60px;font-size:var(--s);opacity:.42;
  animation:fkRise var(--t) linear var(--d) infinite;will-change:transform}
.fk-blob{position:absolute;border-radius:50%;filter:blur(46px);opacity:.5;
  animation:fkDrift 16s ease-in-out infinite alternate}
.fk-b1{width:46vmax;height:46vmax;background:#bef264;left:-14vmax;top:-12vmax}
.fk-b2{width:38vmax;height:38vmax;background:#6ee7b7;right:-12vmax;top:28vh;animation-delay:-6s}
.fk-b3{width:34vmax;height:34vmax;background:#fef08a;left:20vw;bottom:-18vmax;
  animation-delay:-11s;opacity:.35}
@keyframes fkRise{from{transform:translateY(0) rotate(0)}to{transform:translateY(-118vh)
  rotate(var(--r))}}
@keyframes fkDrift{from{transform:translate(0,0) scale(1)}to{transform:translate(6vw,4vh)
  scale(1.12)}}
#fk-top{position:relative}
.fk-hero{display:flex;flex-direction:column;align-items:center;text-align:center;padding:4px 0 2px}
.fk-logo{width:76px;height:76px;border-radius:50%;background:var(--lime);
  border:3px solid var(--ink);
  box-shadow:4px 4px 0 var(--ink);display:grid;place-items:center;font-size:40px;
  animation:fkBob 3s ease-in-out infinite}
.fk-logo span{display:inline-block;animation:fkTurn 5s ease-in-out infinite}
.fk-title{font-family:'Fredoka','Nunito',sans-serif !important;font-weight:700 !important;
  font-size:clamp(38px,8vw,60px) !important;line-height:1.05 !important;
  margin:14px 0 6px !important;
  color:var(--ink) !important;letter-spacing:-.5px}
.fk-title span{display:inline-block;opacity:0;--rot:0deg;
  animation:fkDrop .65s cubic-bezier(.3,1.6,.5,1) var(--d) forwards}
.fk-title .fk-eat{--rot:-5deg;background:var(--lime);border:3px solid var(--ink);border-radius:16px;
  padding:0 12px;box-shadow:4px 4px 0 var(--ink);
  animation:fkDrop .65s cubic-bezier(.3,1.6,.5,1) var(--d) forwards,
  fkWiggle 2.6s ease-in-out 1.3s infinite}
.fk-sub{font-weight:800;color:var(--soft) !important;font-size:16px !important;
  margin:2px 0 0 !important}
#fk-qr{position:absolute !important;right:0;top:6px;width:auto !important;z-index:2}
.fk-qr{--rot:4deg;background:#fff;border:3px solid var(--ink);border-radius:20px;
  box-shadow:5px 5px 0 var(--ink);padding:8px 8px 4px;text-align:center;
  animation:fkBob 4s ease-in-out infinite}
.fk-qr svg{width:140px;height:140px;display:block}
.fk-qr b{font-family:'Fredoka',sans-serif;font-size:15px;color:var(--ink)}
@media (max-width:860px){#fk-qr{display:none !important}}
#fk-ask-card{background:#fff !important;border:3px solid var(--ink) !important;
  border-radius:26px !important;
  box-shadow:6px 6px 0 var(--ink) !important;padding:14px !important;gap:12px !important;
  margin-top:10px;animation:fkUp .5s ease-out .2s both}
#fk-q textarea,#fk-q input{font-family:'Nunito','Baloo Bhaijaan 2',sans-serif !important;
  font-size:19px !important;font-weight:800 !important;color:var(--ink) !important;
  background:#fbfff7 !important;border:3px solid var(--ink) !important;
  border-radius:18px !important;
  padding:14px 16px !important;box-shadow:none !important;transition:box-shadow .15s}
#fk-q textarea:focus,#fk-q input:focus{outline:none !important;
  box-shadow:0 0 0 5px var(--lime) !important}
#fk-q textarea::placeholder{color:#7fa493 !important;font-weight:700}
#fk-btns{gap:12px !important;flex-wrap:nowrap !important}
#fk-ask,#fk-dice{font-family:'Fredoka','Nunito',sans-serif !important;font-size:21px !important;
  font-weight:700 !important;border:3px solid var(--ink) !important;border-radius:18px !important;
  padding:12px 8px !important;color:var(--ink) !important;
  box-shadow:4px 4px 0 var(--ink) !important;
  transition:transform .12s,box-shadow .12s !important;min-width:0 !important;min-height:58px}
#fk-ask{background:linear-gradient(135deg,#4ade80,#a3e635) !important}
#fk-dice{background:linear-gradient(135deg,#fde047,#facc15) !important}
#fk-ask:hover,#fk-dice:hover{transform:translate(-2px,-2px) rotate(-1.5deg);
  box-shadow:6px 6px 0 var(--ink) !important}
#fk-ask:active,#fk-dice:active{transform:translate(3px,3px);
  box-shadow:1px 1px 0 var(--ink) !important}
#fk-dice:hover{animation:fkJiggle .5s ease-in-out}
#fk-out{scroll-margin-top:10px;margin-top:12px}
.fk-card{background:#fff;border:3px solid var(--ink);border-radius:26px;
  box-shadow:6px 6px 0 var(--ink);padding:18px;color:var(--ink);animation:fkUp .4s ease-out both}
.fk-empty{text-align:center;font-weight:800;font-size:19px;color:var(--soft);padding:22px 16px;
  border-style:dashed;box-shadow:none;background:rgba(255,255,255,.72)}
.fk-empty b{color:var(--ink)}
.fk-plate{font-size:52px;display:inline-block;animation:fkBob 2.4s ease-in-out infinite}
.fk-think{text-align:center;padding:20px 14px}
.fk-timer{margin-top:10px;font-weight:800;color:var(--soft);font-variant-numeric:tabular-nums}
.fk-pot{font-size:58px;display:inline-block;position:relative;
  animation:fkBob 1s ease-in-out infinite}
.fk-pot i{position:absolute;bottom:80%;width:12px;height:12px;border-radius:50%;
  border:3px solid var(--ink);background:#fff;opacity:0;animation:fkSteam 1.4s ease-out infinite}
.fk-pot i:nth-child(1){left:12%}.fk-pot i:nth-child(2){left:42%;animation-delay:.45s}
.fk-pot i:nth-child(3){left:70%;animation-delay:.9s}
.fk-steps{display:flex;flex-wrap:wrap;justify-content:center;gap:8px;margin-top:12px}
.fk-steps span{font-weight:800;font-size:14px;padding:6px 12px;border-radius:999px;
  border:2.5px solid #cbd5e1;color:#94a3b8;background:#fff;
  animation:fkLight .35s ease-out var(--d) forwards}
.fk-dish{display:inline-block;font-family:'Fredoka','Baloo Bhaijaan 2',sans-serif;font-weight:700;
  font-size:19px;background:var(--mint);border:2.5px solid var(--ink);border-radius:999px;
  padding:4px 16px;margin-bottom:12px;animation:fkUp .4s ease-out both}
.fk-verdict{text-align:center}
.fk-vs{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px;margin:10px 0}
@media(max-width:640px){.fk-vs{grid-template-columns:minmax(0,1fr)}}
.fk-vs-col{background:#f7fee7;border:2px solid #d9f99d;border-radius:18px;padding:10px 12px;
text-align:center}
.fk-vs-2{background:#ecfeff;border-color:#a5f3fc}
.fk-vs-t{font-weight:800;font-size:13px;color:#57534e;margin-bottom:4px}
.fk-vs-note{font-size:13px;color:#57534e;margin-top:6px}
.fk-stickers{display:flex;flex-wrap:wrap;justify-content:center;gap:16px 22px;
  margin:8px 4px 16px}
.fk-stk{position:relative;background:var(--bg);color:var(--ink);border:3px solid var(--ink);
  border-radius:22px;box-shadow:5px 5px 0 var(--ink);padding:12px 32px 14px 24px;min-width:180px;
  opacity:0;animation:fkStamp .55s cubic-bezier(.2,1.5,.4,1) var(--d) forwards}
.fk-bad{animation:fkStamp .55s cubic-bezier(.2,1.5,.4,1) var(--d) forwards,
  fkShake .45s ease-in-out calc(var(--d) + .6s) 2}
.fk-stk-about{font-weight:900;font-size:14px;opacity:.85}
.fk-stk-v{font-family:'Fredoka','Nunito',sans-serif;font-weight:700;font-size:clamp(28px,6vw,40px);
  text-transform:uppercase;line-height:1.1;letter-spacing:.5px}
.fk-stk-face{position:absolute;right:-16px;top:-18px;font-size:32px;
  animation:fkWiggle 1.8s ease-in-out infinite;--rot:0deg}
.fk-stk i{position:absolute;left:50%;top:50%;width:9px;height:14px;border-radius:3px;
  background:var(--c);opacity:0;animation:fkBurst 1s ease-out calc(var(--d) + .3s) forwards}
.fk-check{display:inline-block;font-weight:800;font-size:14px;border-radius:12px;padding:5px 12px;
  margin:0 0 10px;animation:fkUp .4s ease-out .5s both}
.fk-ok{background:var(--mint);border:2px solid var(--leaf);color:#14532d}
.fk-warn{background:#fff7ed;border:2px solid #f59e0b;color:#7c2d12}
.fk-say{font-size:18px;line-height:1.6;font-weight:700;margin:2px 0 6px !important;
  animation:fkUp .5s ease-out .35s both}
.fk-say[dir=rtl]{font-family:'Baloo Bhaijaan 2','Nunito',sans-serif;font-size:20px;text-align:right}
.fk-cite{display:inline-grid;place-items:center;min-width:22px;height:22px;border-radius:50%;
  background:var(--leaf);color:#fff;font-size:12px;font-weight:900;border:2px solid var(--ink);
  margin:0 2px;vertical-align:2px;line-height:1}
.fk-why{margin-top:14px;border-top:3px dashed #bbf7d0;padding-top:12px}
.fk-why-t{font-family:'Fredoka','Nunito',sans-serif;font-weight:700;font-size:19px;margin-bottom:8px}
.fk-facts{list-style:none !important;margin:0 !important;padding:0 !important;display:grid;gap:10px}
.fk-fact{display:grid;grid-template-columns:30px minmax(0,1fr);gap:6px 10px;align-items:start;
  padding:10px 12px;border-radius:16px;background:#f8fafc;border:2px solid #e2e8f0;
  margin:0 !important;
  --o:.55;opacity:0;animation:fkIn .45s ease-out var(--d) forwards}
.fk-fact.fk-on{--o:1;background:#f0fdf4;border-color:var(--leaf);box-shadow:3px 3px 0 var(--leaf)}
.fk-num{grid-row:span 2;width:30px;height:30px;border-radius:50%;display:grid;place-items:center;
  font-weight:900;background:#e2e8f0;color:#64748b;border:2px solid #94a3b8}
.fk-on .fk-num{background:var(--leaf);color:#fff;border-color:var(--ink)}
.fk-chain{display:flex;flex-wrap:wrap;align-items:center;gap:6px}
.fk-node{display:inline-block;padding:3px 11px;border-radius:999px;border:2px solid var(--ink);
  font-weight:800;font-size:14px;background:#fff;line-height:1.35}
.fk-k-dish{background:var(--ink);color:#fff}.fk-k-ing{background:var(--mint)}
.fk-k-allergen{background:#ffe4e6}.fk-k-cond{background:#e0f2fe}
.fk-lvl-low{background:#bbf7d0}.fk-lvl-medium{background:#fde68a}.fk-lvl-high{background:#fecaca}
.fk-guess{border-style:dashed}
.fk-rel{font-size:12px;font-weight:900;color:var(--soft);white-space:nowrap}
.fk-rel::after{content:"➜";color:var(--leaf);display:inline-block;margin-left:4px}
.fk-on .fk-rel::after{animation:fkNudge 1.1s ease-in-out infinite}
.fk-srcs{display:flex;flex-wrap:wrap;gap:6px}
.fk-src{font-size:12px;font-weight:800;color:var(--soft);background:#fff;border:1.5px solid #cbd5e1;
  border-radius:999px;padding:1px 9px;cursor:help}
.fk-m1{border-color:#7c3aed;color:#6d28d9;background:#f5f3ff}
.fk-more{margin-top:14px}
.fk-more summary{cursor:pointer;list-style:none;display:inline-block;
  font-family:'Fredoka','Nunito',sans-serif;font-weight:700;font-size:16px;background:var(--sun);
  border:2.5px solid var(--ink);border-radius:999px;
  padding:5px 16px;box-shadow:3px 3px 0 var(--ink);transition:transform .12s}
.fk-more summary::-webkit-details-marker{display:none}
.fk-more summary:hover{transform:translate(-1px,-1px) rotate(-1deg)}
.fk-more[open] summary{background:var(--lime)}
.fk-svg{overflow-x:auto;margin-top:12px;border:2px solid #d1fae5;border-radius:16px;background:#fff;
  padding:4px}
.fk-svg svg{min-width:620px}
.fk-foot{text-align:center;font-size:12px;font-weight:800;color:var(--soft);margin-top:20px;
  line-height:1.6}
.fk-foot span{opacity:.75;font-weight:700}
@keyframes fkUp{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
@keyframes fkIn{from{opacity:0;transform:translateX(-10px)}to{opacity:var(--o);transform:none}}
@keyframes fkBob{0%,100%{transform:translateY(0) rotate(var(--rot,0deg))}
  50%{transform:translateY(-6px) rotate(var(--rot,0deg))}}
@keyframes fkTurn{0%,70%,100%{transform:rotate(0)}80%{transform:rotate(-18deg)}
  90%{transform:rotate(14deg)}}
@keyframes fkDrop{from{opacity:0;transform:translateY(-36px) rotate(var(--rot))}
  to{opacity:1;transform:translateY(0) rotate(var(--rot))}}
@keyframes fkWiggle{0%,100%{transform:rotate(var(--rot,-5deg))}
  50%{transform:rotate(calc(var(--rot,-5deg) + 8deg)) scale(1.07)}}
@keyframes fkJiggle{0%,100%{transform:translate(-2px,-2px) rotate(-1.5deg)}
  25%{transform:translate(-2px,-2px) rotate(4deg)}75%{transform:translate(-2px,-2px) rotate(-5deg)}}
@keyframes fkStamp{0%{opacity:0;transform:scale(2.1) rotate(calc(var(--r) - 14deg))}
  60%{opacity:1;transform:scale(.93) rotate(var(--r))}
  100%{opacity:1;transform:scale(1) rotate(var(--r))}}
@keyframes fkShake{0%,100%{transform:rotate(var(--r))}25%{transform:rotate(calc(var(--r) - 6deg))}
  75%{transform:rotate(calc(var(--r) + 6deg))}}
@keyframes fkBurst{0%{opacity:1;transform:rotate(var(--a)) translateY(0) scale(1)}
  100%{opacity:0;transform:rotate(var(--a)) translateY(calc(-60px - 50px * var(--k))) scale(.5)}}
@keyframes fkSteam{0%{opacity:0;transform:translateY(0) scale(.5)}30%{opacity:1}
  100%{opacity:0;transform:translateY(-34px) scale(1.2)}}
@keyframes fkLight{to{border-color:var(--ink);color:var(--ink);background:var(--lime);
  transform:translateY(-2px)}}
@keyframes fkNudge{0%,100%{transform:translateX(0)}50%{transform:translateX(4px)}}
@media (max-width:600px){
  .gradio-container.gradio-container{padding:8px 10px 26px !important}
  #fk-q textarea{min-height:86px}
  #fk-q textarea::placeholder{font-size:16px}
  .fk-logo{width:62px;height:62px;font-size:32px}
  .fk-card{padding:14px;border-radius:22px;box-shadow:4px 4px 0 var(--ink)}
  #fk-ask-card{box-shadow:4px 4px 0 var(--ink) !important;padding:12px !important}
  #fk-ask,#fk-dice{font-size:18px !important;min-height:54px}
  .fk-stk{min-width:0;flex:1 1 140px;padding:10px 26px 12px 16px}
  .fk-say{font-size:17px}
  .fk-sky span:nth-child(n+12){display:none}}
@media (prefers-reduced-motion:reduce){
  *,*::before,*::after{animation-duration:.01s !important;animation-iteration-count:1 !important;
    animation-delay:0s !important}
  .fk-sky{display:none}}
"""

TIPS = list(EXAMPLES)   # training dishes only (LEAKAGE rule 20; tested in test_demo.py)
# Light theme always (the page is drawn for it); the placeholder cycles through examples; the
# answer card scrolls into view on a phone and the keyboard closes.
JS = """() => {
  const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') {
    u.searchParams.set('__theme', 'light'); window.location.replace(u); return; }
  window.fkGo = () => {
    const a = document.activeElement; if (a && a.blur) a.blur();
    const out = document.getElementById('fk-out'); if (!out) return;
    const top = out.getBoundingClientRect().top;
    if (top > window.innerHeight * 0.6 || top < 0)
      setTimeout(() => out.scrollIntoView({behavior: 'smooth', block: 'start'}), 60);
    clearInterval(window.fkT); const t0 = Date.now(); let seen = false;
    window.fkT = setInterval(() => {
      const t = document.querySelector('#fk-out .fk-timer'), s = (Date.now() - t0) / 1000;
      if (!t) { if (seen || s > 20) clearInterval(window.fkT); return; }
      seen = true; t.textContent = '⏱️ ' + Math.floor(s) + ' s'; }, 250); };
  const tips = TIPS; let i = 0;
  setInterval(() => {
    const b = document.querySelector('#fk-q textarea, #fk-q input'); if (!b) return;
    b.setAttribute('dir', 'auto');
    if (!b.value && document.activeElement !== b) {
      i = (i + 1) % tips.length; b.placeholder = tips[i]; }
  }, 2600); }""".replace("TIPS", json.dumps(TIPS, ensure_ascii=False))
THINK_JS = "() => { if (window.fkGo) window.fkGo(); return HTML; }".replace(
    "HTML", json.dumps(thinking_html(), ensure_ascii=False))
URL_JS = "(u) => window.location.origin + window.location.pathname"


def theme():
    """Font objects, not plain names: with analytics on (Colab), launch() compares the theme with
    the built-in ones, and a plain name there raises AttributeError and kills the link."""
    import gradio as gr

    font = [gr.themes.Font(name) for name in ("Nunito", "Baloo Bhaijaan 2", "sans-serif")]
    return gr.themes.Soft(primary_hue="green", secondary_hue="lime", neutral_hue="stone",
                          radius_size="lg", font=font)


def build_ui(demo: Demo):
    import gradio as gr  # the [demo] extra

    with gr.Blocks(title="Can I eat it? · Arab dishes") as ui:
        gr.HTML(_sky())
        with gr.Column(elem_id="fk-top"):
            gr.HTML(HERO)
            qr = gr.HTML("", elem_id="fk-qr")
        with gr.Column(elem_id="fk-ask-card"):
            question = gr.Textbox(show_label=False, container=False, lines=1, max_lines=4,
                                  placeholder=TIPS[0], elem_id="fk-q", autofocus=False,
                                  html_attributes=gr.InputHTMLAttributes(enterkeyhint="send"))
            with gr.Row(elem_id="fk-btns"):
                ask_btn = gr.Button("Ask ✨", elem_id="fk-ask")
                dice_btn = gr.Button("🎲 Surprise me", elem_id="fk-dice")
                slip_btn = gr.Button("⚖️ v1 vs v2", elem_id="fk-slip", visible=bool(demo.slips))
        out = gr.HTML(EMPTY, elem_id="fk-out")
        gr.HTML(f'<div class="fk-foot">🩺 {NOTICE}<br><span>{html.escape(demo.status)}</span>'
                "</div>")
        url = gr.Textbox(visible=False)

        think = {"fn": None, "inputs": None, "outputs": out, "js": THINK_JS, "queue": False,
                 "show_progress": "hidden"}
        # many at once: remembered answers never queue behind one the LLM is writing; the
        # pipeline itself runs one at a time (Demo._lock)
        llm = {"show_progress": "hidden", "concurrency_id": "ask", "concurrency_limit": 16}
        for start in (ask_btn.click(**think), question.submit(**think)):
            start.then(demo.ask_ui, question, out, **llm)
        dice_btn.click(**think).then(demo.pick, None, question, show_progress="hidden").then(
            demo.ask_ui, question, out, **llm)
        slip_btn.click(**think).then(demo.pick_slip, None, question,
                                     show_progress="hidden").then(demo.ask_ui, question, out,
                                                                  **llm)
        ui.load(lambda u: qr_card(getattr(ui, "share_url", None) or u or ""), url, qr,
                js=URL_JS, show_progress="hidden")
    return ui


def launch(ui, share: bool) -> None:
    """Gradio 6 takes the theme, CSS, JS and head in launch(); older versions do not."""
    try:
        ui.launch(share=share, theme=theme(), css=CSS, js=JS, head=FONTS)
    except TypeError:
        ui.launch(share=share)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="the M2 seed")
    parser.add_argument("--graph", choices=["toy", "v0", "repaired"], default="repaired")
    parser.add_argument("--ranker", choices=list(RANKER_NAMES), default=None,
                        help="default: M2 when configs/m2.yaml has final checkpoints, else bm25")
    parser.add_argument("--share", action="store_true", help="print a public link (Colab)")
    parser.add_argument("--no-llm", action="store_true",
                        help="no GPU: v1 only from the LLM's disk cache, v2 for every question")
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
    import torch

    offline = args.no_llm or not torch.cuda.is_available()
    if offline:
        print("NO GPU: v1 shows only answers in the LLM's disk cache; v2 answers everything")
        go_offline()
    demo.warm_up(load_examples())
    if not offline:
        demo.find_slips(slip_pool())
        load_llm()
    launch(build_ui(demo), args.share)


if __name__ == "__main__":
    main()
