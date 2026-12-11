"""Gradio demo: ask in English or Arabic, see the verdict and the cited facts.

Owner: Member 1 (J24, J28). What the screen shows: demo/README.md. Tests: tests/test_demo.py.

The same pipeline as the system ``ours``: link -> candidate paths -> ranker -> top 5 facts ->
``foodkg.qa.answer``. The ranker is M2 once configs/m2.yaml has the final checkpoints, and BM25
(keywords) until then; the screen always says which one is running.

Run from the repository root (Colab: T4 GPU, Drive mounted):
    python demo/app.py --share                           # repaired graph, M2 when it is final
    python demo/app.py --share --graph v0 --ranker bm25  # the J24 skeleton
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

from foodkg import schema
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
RANKER_NAMES = {"bm25": "keywords (BM25), a stand-in for M2", "untrained": "untrained encoder, "
                "a stand-in for M2", "stage1": "M2 stage 1", "stage2": "M2 (stage 1 + 2)"}
SOURCE_NAMES = {
    "lu": "Lebanese University lab", "aub": "AUB book, 1970", "fndds": "USDA FNDDS",
    "calc": "Calculated from the AUB recipe and USDA values", "usda": "USDA food",
    "llm": "Recipe, read by the LLM", "m1": "Predicted by M1",
}
FACT_COLUMNS = ("No.", "Fact", "Source", "Predicted?")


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


@dataclass
class Demo:
    """Everything loaded once at start-up."""

    graph: Graph
    ranker: object
    aliases: pd.DataFrame
    rules: pd.DataFrame
    status: str = ""

    def __post_init__(self) -> None:
        self._edges = self.graph.edges.set_index("edge_id")[["source", "source_ref"]]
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

    def ask(self, question: str, condition: str = "", allergen: str = ""
            ) -> tuple[str, str, list[list[str]]]:
        """(verdict, answer sentence, rows of the cited facts)."""
        if not question.strip():
            return "", "Type a question first.", []
        asked = self.full_question(question, condition, allergen)
        found = retrieve(asked, self.graph, self.ranker, k=load_config("eval")["top_k"],
                         aliases=self.aliases)
        qtype = question_type(found["entities"])
        if qtype is None:
            return "", ("Name a nutrient (fat, saturated fat, sugars, salt), a condition or an "
                        "allergy, in the question or in the lists."), []
        out = answer(asked, qtype, found["paths"], "ar" if is_arabic(asked) else "en")
        if not out["parse_ok"]:
            return "(no readable answer)", "The LLM's answer could not be read. Try again.", []
        rows = [[str(n), p["text"], "; ".join(dict.fromkeys(map(self.source, p["edge_ids"]))),
                 "PREDICTED" if p["predicted"] else ""]
                for n, p in enumerate(found["paths"], start=1) if n in out["cited"]]
        return out["verdict"], out["reason"], rows


def load(graph_version: str, ranker: str, seed: int) -> Demo:
    return Demo(load_graph(graph_version), make_ranker(ranker, seed), default_aliases(),
                pd.read_csv(path("rules"), dtype=str, keep_default_na=False),
                f"Graph: {graph_version}. Retriever: {RANKER_NAMES[ranker]}.")


def build_ui(demo: Demo):
    import gradio as gr  # the [demo] extra

    with gr.Blocks(title="Arab dishes and health") as ui:
        gr.Markdown("# Can I eat this dish?\nAsk about an Arab dish in English or Arabic.")
        gr.Markdown(f"**{NOTICE}**")
        question = gr.Textbox(label="Question", placeholder=EXAMPLES[0], lines=2)
        with gr.Row():
            condition = gr.Dropdown(CONDITION_CHOICES, value="", label="Condition")
            allergen = gr.Dropdown(ALLERGEN_CHOICES, value="", label="Allergy")
        button = gr.Button("Ask", variant="primary")
        verdict = gr.Textbox(label="Verdict", interactive=False)
        sentence = gr.Textbox(label="Answer", interactive=False, lines=2)
        facts = gr.Dataframe(headers=list(FACT_COLUMNS), label="Cited facts", wrap=True,
                             interactive=False)
        gr.Examples([[q] for q in EXAMPLES], inputs=[question])
        gr.Markdown(demo.status)
        inputs, outputs = [question, condition, allergen], [verdict, sentence, facts]
        button.click(demo.ask, inputs, outputs)
        question.submit(demo.ask, inputs, outputs)
    return ui


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="the M2 seed")
    parser.add_argument("--graph", choices=["toy", "v0", "repaired"], default="repaired")
    parser.add_argument("--ranker", choices=list(RANKER_NAMES), default=None,
                        help="default: M2 when configs/m2.yaml has final checkpoints, else bm25")
    parser.add_argument("--share", action="store_true", help="print a public link (Colab)")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    demo = load(args.graph, args.ranker or default_ranker(), args.seed)
    print(demo.status)
    for q in EXAMPLES:                       # loads the LLM now, not at the first question
        verdict, sentence, rows = demo.ask(q)
        print(f"{q}\n  {verdict} | {sentence} | {len(rows)} cited facts")
    build_ui(demo).launch(share=args.share)


if __name__ == "__main__":
    main()
