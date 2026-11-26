# Jad · Member 1 · Data and knowledge graph · branch `data-kg`

**Read this whole page once before you start.** It is your complete plan: every task, in
order, with its inputs, the code to write, the output, how to check it, and who gets it.
Using an AI agent? Tell it: *"Read AGENTS.md and docs/members/1-jad-data-kg.md, then do
task J4."*

## At a glance

| | |
|---|---|
| Mission | turn the AUB book, the Lebanese University (LU) tables and USDA into a checked, sourced knowledge graph, and measure how reliable the LLM extraction is |
| Branch / label | `data-kg` / `member-1` |
| Your PRs are reviewed by | **Jouni** (he uses your graph) |
| You review | **Amen's** PRs (you use `foodkg.llm`), within 24 h. Not his test-set PR. |
| Gate duty | **Gate 2 captain** (Thu Dec 3, 8 pm) |
| Your result | the knowledge graph itself and the extraction quality numbers (precision, error types) |
| Report | abstract, 1 introduction, 3 data and the knowledge graph, 8 worked examples and error analysis, 9 limitations |
| Slides | 1–3 (problem, thesis, system), 4–5 (data and graph), 12 (live demo) |
| Colab extras | `pip install -e ".[llm,dev]"` (add `demo` in phase 3) |
| `checked_by` code | `M1` |

## Rules that apply to you

- **You may not see the test questions** until (a) your extraction is frozen (gate 1) and
  (b) your 40 blind answers are handed in (Mon Nov 30). In every clone (laptop once, every
  Colab session): `bash tools/hide_test_set.sh member1`. Stay out of the "P12 test set" chat
  and sheet until Mon Nov 30. After the blind answers: `bash tools/hide_test_set.sh off`.
- **Extraction is frozen at gate 1** (LEAKAGE 13): after Sun Nov 29 you never re-run script 03
  or fix a triple by hand. M1 is graded on catching those mistakes.
- Calculator fixes go **only** into `calc_link_overrides.csv` and never change graph edges (rule 18).
- A test dish's **book** row and book recipe (`use = calculator_only`, `decision = test_recipe`)
  feed only the calculator baseline: never a label, an edge or a passage (rules 16, 17).
- Test dishes get their graph facts from LU only: LU levels, and ingredients from the
  extraction of their LU list (rule 17).

## Your files (only you edit them)

`data/manual/arab_dishes.csv`, `book_dishes.csv`, `arab_dish_nutrients.csv` (Moussa adds
`checked_by` on the 30 LU rows), `allergen_map.csv`, `calc_link_overrides.csv`, `split.json`,
`data/test/triples_labeled.csv`, `data/test/blind_answers_member1.csv`,
`src/foodkg/schema.py` + `levels.py` (shared: changes only by `shared/` PR),
`src/foodkg/data/usda.py`, `calc.py`, `arab.py`, `src/foodkg/extraction/`,
`src/foodkg/graph/build.py`, `io.py`, `passages.py`, `stats.py`,
scripts `01`, `03`, `03b`, `04`, `demo/`, `results/examples.md`.

## What others need from you (your hand-offs)

| When | What | To | Where |
|---|---|---|---|
| Thu Nov 26 | `P12-data` shared; `usda_foods` | all; Jouni | Drive |
| Thu Nov 26 | 91 book rows checked; dish list and split frozen | all | merged |
| Fri Nov 27, 6 pm | `foodkg.graph.io.load_graph`, `foodkg.data.arab` | Jouni, Moussa, Amen | merged |
| Fri Nov 27 | `arab_dish_match` review done; `rules.csv` checked | Jouni; Amen | PR comments |
| Sat Nov 28, noon | partial graph (FNDDS part) | Jouni | Drive `nodes`, `edges` |
| Sat Nov 28 | `calc_values`; `allergen_map.csv` | Jouni, Amen; Moussa | Drive; merged |
| **Sun Nov 29, 4 pm** | graph v0 + `graph_stats`; extraction frozen | all | Drive + merged |
| Mon Nov 30 | 40 blind answers (noon); `triples_labeled.csv` (8 pm) | Amen; Jouni, Amen | merged |
| Tue Dec 1 | `passages` | Amen | Drive |
| Wed Dec 2 | gold ids checked | Amen | sheet "P12 gold" |

## What you need from others

| When | What | From | If late |
|---|---|---|---|
| Thu, 2 pm | FNDDS CSV + ARS file on Drive | Jouni | build `usda_foods` from SR Legacy alone, add the FNDDS part later |
| Thu evening | `foodkg.llm` | Amen | write the extraction against the fake LLM; run when it lands |
| Thu, 6 pm | LU rows checked | Moussa | start your book-row check anyway; see the conflict note in [GIT_WORKFLOW §10](../GIT_WORKFLOW.md#10-merge-conflicts) |
| Fri, 10 pm | the three other quarters of recipes, checked | everyone | extract the checked recipes first |
| Fri | `fndds_dishes` | Jouni | build the Arab part first |
| Fri | `rules.csv` to check | Amen | check it Saturday morning |

---

## Setup (Thu morning, 30 minutes)

1. Laptop: [GIT_WORKFLOW §1a](../GIT_WORKFLOW.md#a-on-your-laptop) (clone, venv, `pytest -q`),
   then create your branch and hide the test files:

```bash
git checkout main && git pull
git checkout -b data-kg && git push -u origin data-kg
bash tools/hide_test_set.sh member1
```

2. Colab token: [GIT_WORKFLOW §1b](../GIT_WORKFLOW.md#b-a-github-token-for-colab-once).
3. Session cells: [GIT_WORKFLOW §2](../GIT_WORKFLOW.md#2-every-colab-session) with
   `BRANCH = "data-kg"` and `!bash tools/hide_test_set.sh member1` in cell 1.

---

## Phase 1: Thu Nov 26 – Sun Nov 29 (gate 1)

### J1 · Thu · Create and share the Drive folder
**Issue:** `Day 0: create the Drive folder P12-data and share it with the team (Editors)`
1. In **your Google Drive** (a Gmail account, not AUB OneDrive): **New → Folder → `P12-data`**,
   and inside it the folders `raw`, `processed`, `graph`, `artifacts`, `m2_data`, `llm_cache`.
2. **Share** `P12-data` with Amen, Jouni and Moussa (their Gmail addresses) as **Editor**.
3. Post: *"P12-data is shared. Add a shortcut: Shared with me → right-click → Organize → Add
   shortcut → My Drive (docs/COLAB.md §1a)."*
4. Upload from your OneDrive `P12-data`: nothing yet. The book photos stay on OneDrive.

**Done when** all three have the shortcut and `python scripts/00_check_env.py` in their Colab
finds the data folder.

### J2 · Thu · Download SR Legacy
**Issue:** `Download SR Legacy (CSV, Apr 2018) into P12-data/raw (Thu)`

```python
# Colab, after mounting Drive
%cd /content/drive/MyDrive/P12-data/raw
!wget -q https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip
!unzip -q FoodData_Central_sr_legacy_food_csv_2018-04.zip -d usda_sr_legacy
!ls usda_sr_legacy/*/ | head        # food.csv, food_nutrient.csv, nutrient.csv, sr_legacy_food.csv ...
!rm FoodData_Central_sr_legacy_food_csv_2018-04.zip
```

### J3 · Thu · Check the 91 book rows
**Issue:** `Check the 91 AUB rows of arab_dish_nutrients.csv against the book photos (checked_by)`
1. Open the OneDrive folder **Nutrient Composition** (Section IVb, pp. 74–77).
2. For every row of `data/manual/arab_dish_nutrients.csv` with `source = aub`: find its
   `book_no` (in `source_ref`) on the photo; compare **fat** and **water** to the printed values.
3. Wrong number → fix it in the file and note `fixed: was X` in `notes`. Then write `M1` in
   `checked_by`. Rows flagged in `notes` were on a curved part of the page: look twice.
4. Moussa does the 30 LU rows (lines 2–31) and merges first (Thu 6 pm). Before you start,
   `git fetch origin && git merge origin/main`.
5. `pytest -q` (the leakage test checks that no test dish got a `label` book row), commit
   `data: book rows checked against IVb`, PR (reviewer Jouni). Merge Thursday.

### J4 · Thu · USDA loaders and `usda_foods`
**Issue:** `01_prepare_usda.py: usda_foods.csv` · needs J2 and Jouni's downloads (for the FNDDS part)

Write the loaders in `src/foodkg/data/usda.py` (constants are already there) and wire them in
`scripts/01_prepare_usda.py` (its docstring is the spec):

```python
def nutrient_nbr(value) -> str:
    """'204', 204, '204.0' -> '204'. Keep decimals that matter ('269.3' stays '269.3')."""

def read_sr_legacy(raw_dir: Path) -> pd.DataFrame:
    """One row per SR Legacy food: ndb, fdc_id, description, food_category,
    fat, saturated_fat, sugars, sodium_mg, water (per 100 g; NaN = not reported)."""

def read_ars_ingredient_values(xlsx: Path) -> pd.DataFrame:
    """ndb, description and the same five nutrients from the ARS 'Ingredient Nutrient Values'."""

def fndds_ingredient_codes(fndds_raw_dir: Path) -> set[int]:
    """Every input_food.sr_code that is an NDB number (not an 8-digit FNDDS food code)."""

def build_usda_foods(sr: pd.DataFrame, ars: pd.DataFrame, fndds_codes: set[int]) -> pd.DataFrame:
    """SR Legacy first; add FNDDS codes SR lacks (values from ARS); fill empty SR cells from
    ARS. Adds salt = levels.sodium_mg_to_salt_g(sodium_mg) and value_source."""
```

- Find files with `next(raw_dir.rglob("food.csv"))` (the zip has its own subfolder).
- SR Legacy tables: `food.csv` (fdc_id, description, food_category_id), `sr_legacy_food.csv`
  (fdc_id, NDB_number), `food_nutrient.csv` (fdc_id, nutrient_id, amount), `nutrient.csv`
  (id, name, unit_name, nutrient_nbr), `food_category.csv` (id, description).
- Select nutrients by `nutrient_nbr` with `usda.NUTRIENTS` (204 fat, 606 saturated fat, 269
  sugars, 307 sodium, 255 water). Normalise the number with `nutrient_nbr()`: never with
  `int(float(x))`, which would merge 269 with 269.3. Log each selected nutrient's name and unit
  once (e.g. `204 Total lipid (fat) G`).
- ARS file: the header row is not always row 1. Read without a header, find the row whose
  first cell is `Ingredient code`, use it as header. It is one row per ingredient × nutrient
  (`Ingredient code`, `Ingredient description`, `Nutrient code`, `Nutrient description`, and a
  value column: log its exact name). Pivot to one row per ingredient. If it turns out to be
  one column per nutrient, select the five columns by name and log them.
- **Empty stays empty**: never write 0 for a missing value.
- Log: rows per `value_source`; FNDDS codes with no values anywhere (script 02 drops them).

Tests (`tests/test_usda.py`, no files needed): `nutrient_nbr`; `build_usda_foods` on three
hand-made frames (an SR food, a code only in ARS, an SR food with empty sugars that ARS fills);
salt from sodium; missing stays NaN.

Run: `python scripts/01_prepare_usda.py`. **Check:** about 7,793 `sr_legacy` rows plus a few
hundred `fndds_ingredient`; `ndb` unique. **Hand-off:** post the row counts; Jouni and you use it.

### J5 · Thu · The recipe sheet
**Issue:** `Recipe sheet: 30 LU lists + 94 book recipes split between the four members`
1. In `P12-data`, create the Google Sheet **"P12 recipes"**, one tab `lines`, header row:
   `dish_slug, book_no, recipe_source, recipe_ref, line_no, grams, ingredient_text,
   sub_recipe_book_no, typed_by, checked_by` ([DATA_CONTRACTS §3](../DATA_CONTRACTS.md#3-raw-downloads-dataraw)).
   Share it with the team (Editor).
2. Paste the **30 LU lists**: F1000Research 2020;9:1254, Table 1 (https://f1000research.com/articles/9-1254/v1).
   One row per test dish: `dish_slug` (from `arab_dishes.csv`), `book_no` empty,
   `recipe_source = lu_table1`, `recipe_ref = F1000Res 2020;9:1254 Table 1`, `line_no = 1`,
   `grams` empty, `ingredient_text` = the whole list as printed, `typed_by = M1`.
   Moussa checks them against the paper (`checked_by = M3`).
3. Post the sheet link and the quarters (photos 1–7 Jad, 8–14 Jouni, 15–22 Moussa, 23–29
   Amen; the index and OCR are in OneDrive `P12-data`). Everyone follows
   [DATA_CONTRACTS §3, "How to transcribe your quarter"](../DATA_CONTRACTS.md#3-raw-downloads-dataraw).

### J6 · Thu · Email the instructor
**Issue:** `Email the instructor: data switch (FNDDS, LU test set), deep learning scope, what is handed in on Dec 14`

> Subject: CMPS 364 P12 (Food & health KG): data sources and deliverables
>
> Dear Professor, our team (Jad, Amen, Jouni, Moussa) finalised the data for Project 12.
> Recipe1M+ access did not come, so we use USDA FNDDS 2021–2023 (public domain) as the large
> labeled dish set; the test set is 30 Lebanese dishes measured in a lab by the Lebanese
> University (Hoteit et al. 2020, 2021), and 71 dishes from the AUB 1970 food composition book
> are the Arab training dishes. The deep learning part stays as planned: M1, an R-GCN that
> predicts dish nutrient levels and finds extraction errors, and M2, a contrastively
> fine-tuned multilingual retriever that uses M1's embeddings. Could you confirm this scope,
> and tell us what to hand in on Monday Dec 14 (code, report, slides, live demo)?

Log the answer in `docs/DECISIONS.md` (O1, O2) in your next PR.

### J7 · Thu–Fri · Your recipe quarter
**Issue:** `Transcribe and check a quarter of the AUB book recipes (Thu Nov 26 - Fri Nov 27)`
Type **photos 1–7** (recipes 1–28; skip 2, 3, 4, 5, 15, 22, 28), then check **Jouni's photos
8–14** line by line against the photos and write `M1` in `checked_by`.

### J8 · Fri · `load_graph` and the manual-table loader (everyone builds on these)
**Issues:** `graph/io.py: load_graph() for everyone (toy graph first)` ·
`data/arab.py: load and check the manual tables; labels by label_source`

`src/foodkg/graph/io.py`:

```python
@dataclass
class Graph:
    nodes: pd.DataFrame          # index node_id; columns type, name, name_ar
    edges: pd.DataFrame          # columns schema.EDGE_COLUMNS (removed rows dropped by default)

    def out(self, node: str, relation: str | None = None) -> pd.DataFrame: ...   # edges with head == node
    def into(self, node: str, relation: str | None = None) -> pd.DataFrame: ...  # edges with tail == node
    def name(self, node: str, lang: str = "en") -> str: ...                    # name, or name_ar if lang == "ar" and present
    def to_networkx(self) -> "nx.MultiDiGraph": ...                            # edge attrs: every edge column

def load_graph(version: str = "v0", drop_removed: bool = True) -> Graph:
    """version: "v0" -> path("nodes"), path("edges"); "repaired" -> path("edges_repaired");
    "toy" -> tests/fixtures/toy_graph/. Read with dtype=str, keep_default_na=False, then
    confidence as float. Raise FileNotFoundError naming the path name if a file is missing."""
```

`src/foodkg/data/arab.py`:

```python
def dishes() -> pd.DataFrame            # arab_dishes.csv + column dish_id (schema.dish_id)
def split() -> dict[str, list[str]]     # {"train": [...], "test": [...]} from split.json
def published() -> pd.DataFrame          # arab_dish_nutrients.csv; numbers as float, empty = NaN
def label_values(calc_values: pd.DataFrame | None) -> pd.DataFrame:
    """One row per Arab dish with fat, saturated_fat, sugars, salt (per 100 g) and, for each,
    the source (lu / aub / calc). Test dishes: the LU row (salt from sodium). Training dishes:
    fat from the book row with use = label; the other three from calc_values rows with
    use = label. Never reads a calculator_only row; raises if calc_values has a label row for
    a test dish."""
def check_recipes(arab_recipes: pd.DataFrame) -> list[str]:
    """Problems: a train/test_recipe book dish (and books 1, 61, 92) without lines; a test dish
    without its LU row; '?' anywhere; grams not a number on a book line; sub_recipe_book_no not
    a book number; checked_by empty."""
```

Tests: `tests/test_io.py` (load the toy graph; `out`/`into`; removed rows dropped;
`to_networkx` edge count) and `tests/test_arab.py` (`label_values` never uses a
`calculator_only` row; `check_recipes` on a 5-line frame with each problem). **Merge by
6 pm** (Jouni reviews) and post: *"load_graph is on main: please merge main."*

### J9 · Thu evening · Freeze the dish list and split
**Issue:** `Freeze the dish list and split.json after the number checks`
After J3 and Moussa's LU check: if a check changed which dishes are usable, update
`arab_dishes.csv`, `book_dishes.csv` and `split.json` together (`pytest -q` keeps them
consistent). Otherwise nothing to change: post *"dish list and split frozen."*

### J10 · Fri · Review the FNDDS Arab-dish matches with Jouni
**Issue:** `Review the FNDDS arab_dish_match list with Member 2 (LEAKAGE rule 15)`
Open Jouni's `fndds_excluded.csv` (Drive), filter `reason = arab_dish_match`. For each row:
is the FNDDS food the same kind of dish as the matched Arab dish? Then search the kept foods
for misses: `hummus`, `falafel`, `tabbouleh`, `baba`, `grape leaves`, `kibbe`, `shawarma`,
`fattoush`, `lentil`, `stuffed`. A miss → tell Jouni (he adds it); an alias that matches
unrelated foods → tell Moussa (he narrows it in `aliases.csv`). Approve in his PR with the
list pasted.

### J11 · Fri · Check Amen's `rules.csv`
**Issue:** `Check Member 4's rules.csv`
In Amen's PR: for every rule open the `url`, find the `quote`, and check that `condition`,
`nutrient`, `level` and `relation` say what the quote says; that medium-level rules were
decided on purpose (D14); that ids are valid (`schema.CONDITIONS`, `levels.NUTRIENTS`).
Approve or request changes the same day.

### J12 · Fri 10 pm · Export the recipes
When every line has `checked_by` and no `?`: **File → Download → CSV** of tab `lines`, upload
to `P12-data/raw/arab_recipes.csv` (replace), then
`python -c "import pandas as pd; from foodkg.config import path; from foodkg.data import arab; print(arab.check_recipes(pd.read_csv(path('arab_recipes'), dtype=str, keep_default_na=False)))"`
must print `[]`. Post *"arab_recipes.csv is final"*.

### J13 · Fri–Sat · LLM extraction
**Issue:** `Extraction prompt + 03_extract_arab.py on all Arab recipes` · needs `foodkg.llm`, J12

What runs: **124 recipes** = 94 book recipes (71 training, 20 test-dish book recipes for the
calculator, and the sub-recipes 1, 61, 92) + 30 LU lists. Each recipe has a
`recipe_id`: `book:<book_no>` or `lu:<dish_slug>`.

`src/foodkg/extraction/prompt.py`: `PROMPT_VERSION = "v1"` and two prompts:
- **book recipe** (lines already one ingredient each, with grams): for every line, return the
  ingredient as a plain food name (`"Lamb, cubed"` → `"lamb"`), keep `line_no` and `grams`,
  `optional`, and `evidence` = the printed line. Lines with `sub_recipe_book_no` are not sent
  to the LLM: they become `{"mention": <recipe name>, "sub_recipe_book_no": 61, ...}` in code.
- **LU list** (free text): split it into ingredient mentions following the LU conventions
  ([DATA_CONTRACTS §3](../DATA_CONTRACTS.md#3-raw-downloads-dataraw): accompaniments count,
  "A and/or B" gives both, "optional X" → `optional: true`, "salt and pepper" → salt, black
  pepper); `line_no = 1`, `grams = null`, `evidence` = the exact words copied from the list.
Both ask for JSON only: `{"ingredients": [{"mention", "line_no", "grams", "optional",
"sub_recipe_book_no", "evidence"}]}`.

`src/foodkg/extraction/extract.py`:

```python
def recipes_from_sheet(arab_recipes: pd.DataFrame) -> list[dict]   # recipe_id, dish_slug, recipe_source, recipe_ref, lines
def extract(recipe: dict) -> dict          # one arab_extracted record (adds recipe_id, recipe_source, prompt_version)
def problems(record: dict, recipe: dict) -> list[str]   # evidence not found in the text (case/space-insensitive), empty mention, book line missing or extra
def run(recipes: list[dict], limit: int | None = None) -> list[dict]
```

Calls go through `foodkg.llm.generate_json` (temperature 0, cached). A record with problems
is retried once with the problems listed in the prompt; still wrong → keep it and log it (no
hand fixes: M1 must find what the LLM gets wrong).

Steps: `python scripts/03_extract_arab.py --limit 5` → read the 5 records by eye → improve the
prompt (bump `PROMPT_VERSION`) → run on all. Tests: `tests/test_extract.py` with a fake LLM
(`llm.set_fake`): book recipe → one mention per line; sub-recipe line handled in code; evidence
check catches a made-up quote.

### J14 · Sat · USDA linking
**Issue:** `USDA linking (rapidfuzz + embeddings, LLM picks one)` · needs J4, J13

`src/foodkg/extraction/usda_link.py`:

```python
class Linker:
    def __init__(self, usda_foods: pd.DataFrame, encoder: str = "intfloat/multilingual-e5-small"): ...
    def candidates(self, mention: str, k: int = 5) -> list[tuple[int, str, float]]:
        """Top 10 by rapidfuzz WRatio on the description + top 10 by embedding cosine
        ("query: " mention vs "passage: " description, all descriptions embedded once);
        combined score = mean of the two (each scaled to 0-1); best k returned."""
    def choose(self, mention: str, context: str, cands) -> tuple[int | None, float, str]:
        """Exact (case-insensitive) description match -> (ndb, 1.0, "exact"). Otherwise the
        LLM picks 1-5 or 0 for none (prefer raw/plain forms unless the recipe says cooked,
        canned, dried) -> (ndb or None, combined score, "fuzzy+embedding+llm")."""

def run(extracted: list[dict], usda_foods: pd.DataFrame) -> pd.DataFrame   # usda_links rows
```

Sub-recipe mentions are not linked (the calculator expands them). Write `usda_links` (columns
in [DATA_CONTRACTS §4](../DATA_CONTRACTS.md#4-processed-files-dataprocessed)). Then **spot-check
20 random links** by eye and write the result in your PR ("17/20 right; 3 wrong: ...").
Do not fix them: that is M1's job.

### J15 · Sat noon · Partial graph for Jouni
First half of J19: run `python scripts/04_build_graph.py` with only `fndds_dishes` and
`usda_foods` present. The script builds what its inputs allow and says what it skipped:
FNDDS dish nodes, `contains` (source `fndds`), ingredient `has_level` (`usda`), dish levels
(`fndds`), allergen and condition nodes, rule edges if `rules.csv` is filled. Post *"partial
graph on Drive: FNDDS part only"*.

### J16 · Sat · The calculator
**Issue:** `03b_calc_values.py: calculator labels for the 71 training dishes + baseline on 20 test dishes`

The maths is written and tested (`src/foodkg/data/calc.py`: `Line`, `expand`, `per_100g`,
`fat_check`). Wire it in `scripts/03b_calc_values.py` (its docstring is the spec):
1. Recipes: for each book recipe, `Line(grams, ndb=…)` per line from `usda_links`
   (override by `calc_link_overrides.csv` on `(dish_slug, book_no, line_no)`), or
   `Line(grams, sub_recipe=str(n))` when `sub_recipe_book_no` is set. Keys are book numbers as
   strings.
2. `calc.expand(str(book_no), recipes)` → grams per NDB; `calc.per_100g(grams, foods,
   cooked_water=<the book row's water>)` with `foods` = `usda_foods` as `{ndb: {fat,
   saturated_fat, sugars, sodium_mg, water}}`.
3. `fat_check(calculated fat, book fat)`. Write `calc_values` (columns in DATA_CONTRACTS §4):
   `use = label` for the 71 training dishes, `calculator_only` for the 20 test dishes.
4. Log how many values are missing per nutrient and why (the 5% rule).

### J17 · Sat · The fat-check list
**Issue:** `Fat-check list from 03b: calc_link_overrides.csv or a note per dish`
For each dish with `fat_check = False`: look at its lines and links. A wrong link → add a row
to `calc_link_overrides.csv` (`dish_slug, book_no, line_no, ingredient_text, ndb, reason,
checked_by = M1`) and re-run 03b. A right link (the book simply differs) → write the reason in
your PR description ("frying oil absorbed is not in the recipe"). Expect about a third of the
dishes here (VALIDATION.md).

### J18 · Sat · The allergen map
**Issue:** `allergen_map.csv for every Arab-dish ingredient` · needs J14
1. List every distinct linked `ndb` in `usda_links` (all 124 recipes) with its description.
2. Ask Claude to draft `allergen` for each row following [VERDICT_GUIDE §4](../VERDICT_GUIDE.md#4-allergen-questions)
   (pine nuts → `none`; butter, ghee, laban, labneh, kishk → `milk`; bulgur, freekeh, semolina,
   moghrabieh → `gluten`; tahini → `sesame`; refined soybean oil → `none`).
3. **Check every row yourself.** An ingredient in two groups gets two rows (kishk: milk and
   gluten); no group → one row with `none`. Columns: `ndb, usda_description, allergen, notes`.
4. Commit to `data/manual/allergen_map.csv`. Script 04 stops if a linked `ndb` has no row.

### J19 · Sun · Graph v0
**Issue:** `04_build_graph.py: nodes.csv + edges.csv (graph v0), pytest passes` · 4 pm

`src/foodkg/graph/build.py`, called by `scripts/04_build_graph.py` (remove its `--toy` flag;
the skeleton uses `tests/fixtures/toy_graph/`):

| Edges | From | source / status / split |
|---|---|---|
| Arab `contains` | training dishes: their **book** recipe's links, sub-recipe lines expanded into the sub-recipe's linked ingredients; test dishes: their **LU list**'s links only. One edge per (dish, ndb); evidence = the line or quote; confidence = `link_score` | `llm` / `extracted` / train or test |
| FNDDS `contains` | `fndds_dishes.ingredient_ndbs` | `fndds` / `verified` / empty |
| ingredient `has_level` | `usda_foods` values through `levels.level_of` (salt from sodium) | `usda` / `verified` |
| `in_group` | `allergen_map.csv` rows with allergen ≠ `none` | `manual` / `verified` |
| dish `has_level` | test: LU values (`lu`); training: book fat (`aub`) + `calc_values` label rows (`calc`); FNDDS: its levels (`fndds`). Use `arab.label_values` | `verified` / train or test |
| `limit_for`, `avoid_for` | `rules.csv` (source_ref `rules.csv r07`) | `manual` / `verified` |

Nodes: every Arab dish (name, name_ar from `arab_dishes.csv`), every FNDDS dish, every
ingredient used by an edge (name = USDA description), the 12 level nodes, 14 allergens,
5 conditions. Ids only from `foodkg.schema`; `edge_id = schema.edge_id(head, relation, tail,
source)`. Run `schema.validate_edge` on every row and **stop** on any problem. Also write
`graph_stats` (`results/graph/graph_stats.json`: counts of nodes by type, edges by relation ×
source × status, unlinked mentions, Arab dishes without a `contains` edge).

Tests: `tests/test_build.py` on small frames: no `calculator_only` value becomes an edge; a test
dish's contains edges come only from its LU list; a sub-recipe line is expanded; every row
passes `validate_edge`.

**Gate 1 for you:** graph v0 on Drive, `graph_stats.json` merged, `arab_extracted` and
`usda_links` final (don't run 03 again), every PR merged. Post *"graph v0 is on Drive (N nodes,
M edges): extraction frozen."*

---

## Phase 2: Mon Nov 30 – Thu Dec 3 (gate 2)

### J20 · Mon morning · 40 blind answers (before anything else)
**Issue:** `Answer 40 blind test questions`
Amen shares the sheet "P12 blind 40" (question text only). Answer each from the **sources**
(LU tables, `rules.csv`, LU lists) with the [verdict guide](../VERDICT_GUIDE.md): `verdict` and a
one-line `reason`. Don't open `data/test/` or our graph for this. Export to
`data/test/blind_answers_member1.csv` (`qid, verdict, reason`), commit, PR (Amen merges it
with his review). Then `bash tools/hide_test_set.sh off` in your clones and join the
"P12 test set" chat.

### J21 · Mon · Label 200 extracted triples
**Issue:** `Label 200 extracted contains triples (triples_labeled.csv)`
`src/foodkg/extraction/quality.py`:

```python
def sample_triples(edges: pd.DataFrame, n: int = 200, seed: int = 42) -> pd.DataFrame
    # Arab contains edges with source llm (training and test dishes), uniform random
def summarize(labeled: pd.DataFrame) -> dict
    # {"n": 200, "precision": 0.86, "by_error_type": {...}, "by_split": {...}}  (used by script 12)
```

Put the 200 in the sheet "P12 triples" with `edge_id, head, tail, mention, evidence` and the
ingredient's USDA description. Label each `correct` / `wrong` against the recipe text and the
evidence; `error_type` ∈ `missed, wrong_usda_match, not_an_ingredient, other`. Amen labels 50 of
them blind (columns hidden) for agreement. Export to `data/test/triples_labeled.csv`
(columns in DATA_CONTRACTS §2), PR by 8 pm. Tell Jouni: this is his test set 2.

### J22 · Tue · Passages for text RAG
**Issue:** `passages.jsonl for text RAG (recipes, table rows, rule sentences, level cutoffs)`
`src/foodkg/graph/passages.py`, written by `scripts/04_build_graph.py` with the same inputs:
- one `recipe` passage per dish: training dishes → their book lines in a sentence
  ("Kafta: 500 g lamb, 100 g onion, ..."); test dishes → their **LU list** (never their book recipe);
- one `table_row` passage per dish with the **label** values (same numbers as the graph:
  `arab.label_values`), e.g. "Falafel has 11.7 g fat, 4.4 g saturated fat, 3.2 g sugars and
  620 mg sodium per 100 g.";
- one `rule` passage per rule (its quote and what it says);
- the 4 `cutoff` sentences (`levels.cutoff_sentences()`).
Format in DATA_CONTRACTS §4. Write to `passages` on Drive and tell Amen.

### J23 · Tue–Wed · Gold paths of the test questions (with Amen)
**Issue:** `Link test questions to gold_edge_ids (with Member 4)`
Amen runs Moussa's `foodkg.graph.paths.gold_paths` on every test question and fills the
sheet "P12 gold" (question, reference, proposed paths as sentences with edge ids). For each
row check against the sources: are these the facts that answer it? If the graph lacks the fact
(e.g. extraction missed tahini), mark `missing = true`. Amen writes the result into
`questions.jsonl`.

### J24 · Wed · Demo skeleton
**Issue:** `Demo skeleton (Gradio) on the stand-in pipeline`
`demo/app.py` as in [demo/README.md](../../demo/README.md): question box, condition and allergy
dropdowns, verdict, answer sentence, the cited facts with source and a "predicted" badge, and
the fixed notice *"This is a research prototype, not medical advice."* (added by code). For
now it calls `foodkg.qa.retrieve` with the BM25 ranker on graph v0 and `foodkg.qa.answer`.
Load models once at start-up.

### J25 · Thu · Gate 2 captain
**Issue:** `Gate 2 captain: full pipeline in a fresh Colab, pytest, tag gate2-pipeline`
At 6 pm: merge what is approved; new Colab session; `pytest -q`; run
`python scripts/11_run_systems.py --system <s> --seed 0` for the four systems (Amen tells
you the exact commands); check every run file has one line per test question and
`parse_ok` above 95%; tag `gate2-pipeline` ([GIT_WORKFLOW §11](../GIT_WORKFLOW.md#11-tags-gate-captains-only));
run the 8 pm call ([COORDINATION §6](../COORDINATION.md#6-gate-days)).

---

## Phase 3: Fri Dec 4 – Tue Dec 8 (gate 3)

### J26 · Fri · Extraction quality numbers
**Issue:** `Extraction quality for the report: triple precision, error types, graph statistics`
`quality.summarize(triples_labeled)` and `graph_stats.json` are the numbers; check that
Amen's `12_make_tables.py` renders them (tables `extraction_quality` and `graph_stats`).

### J27 · Sat · Check M1's replacements
**Issue:** `Check M1's replacement triples: fixed or not (for RQ1)`
Jouni gives you the list: each `wrong` triple of `triples_labeled.csv` that M1 removed, and
M1's replacement (if any). Mark each replacement `right` / `wrong` against the recipe (you
label, not Jouni: rule 12). He reports "caught" and "fixed" from your marks.

### J28 · Fri–Sun · Final demo and backup video
**Issue:** `Gradio demo (demo/app.py)`
Switch the demo to the real pipeline: M2 ranker (final checkpoint from `configs/m2.yaml`),
`edges_repaired`. Prepare 4 questions (2 English, 2 Arabic; training dishes or questions you
write yourself, not test questions). Record a 2-minute screen video of them (Drive, not git).

### J29 · Mon · Three worked examples
**Issue:** `Three worked examples in results/examples.md + 2-minute backup video`
From the final "ours" run: two right answers and one wrong answer, each with the question,
the 5 facts (with sources), the answer, and for the wrong one its cause from Amen's error
breakdown. Write `results/examples.md`.

### J30 · Tue by 2 pm · 55 ratings
**Issue:** `Rate 55 traceability answers (each member)` · in the sheet "P12 ratings":
for each blinded answer, is every claim supported by the cited facts? `yes / partly / no`.

---

## Phase 4: report and slides (Wed Dec 9 – Mon Dec 14)

- **Wed Dec 9:** create the Google Doc **"P12 report"** with the section list of
  [report/README.md](../../report/README.md) (a heading per section, its owner in brackets) and the
  Google Slides **"P12 slides"** (14 slides, owner in the speaker notes). Share both.
- **Thu Dec 10, drafts of your sections:**
  - *Abstract* (150 words: problem, method, the RQ1–RQ3 headline numbers, one limitation).
  - *1 Introduction*: the problem (LLMs on Arab dishes: fluent, inconsistent, uncited; no
    measured data), our answer (graph + M1 + M2 + cited answers), the thesis, RQ1–RQ3,
    contributions.
  - *3 Data and the knowledge graph*: the sources table (DATASETS.md), the split by source
    and why, the calculator in plain words, extraction and linking, the graph schema and
    `graph_stats`, extraction precision with error types.
  - *8 Worked examples and error analysis*: `results/examples.md` + Amen's breakdown.
  - *9 Limitations*: 30 test dishes, mostly one class; calculated training labels; 1970 book;
    UK cutoffs; LLM extraction errors; not medical advice.
- **Fri Dec 11:** review Jouni's sections (M1, RQ1). **Sat:** check every number against
  `results/tables/`. **Sun Dec 13:** rehearsal. **Mon Dec 14:** submit.

## Team tasks you share with everyone

- `Transcribe and check a quarter of the AUB book recipes (Thu Nov 26 - Fri Nov 27)`: see phase 1.
- `Run your review partner's scripts once from a fresh Colab session (backup)`: by Thu Dec 3,
  run Amen's `11_run_systems.py --system graph_rag_untrained --test-set dev` from a clean session, so two people know how to run every step. Report
  anything that only works on their machine as an issue.
- `Rate 55 traceability answers (each member)`: Tue Dec 8 by 2 pm.
- `Draft report sections (each owner)`: Thu Dec 10. `Review another member's section; rehearse`:
  review Jouni's sections on Fri Dec 11; rehearsal Sun Dec 13.

## Messages you will post

- *"usda_foods is on Drive: 8,0xx rows (7,793 sr_legacy, 2xx fndds_ingredient)."*
- *"merged #N (load_graph). Please merge main today."*
- *"graph v0 on Drive: N nodes, M edges (contains: A llm, B fndds). Extraction frozen."*
