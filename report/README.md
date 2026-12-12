# report/: final report and slides

Drafts live in the Google Doc "P12 report" and the Google Slides "P12 slides" (created by Amen on
Jad's behalf, [D39](../docs/DECISIONS.md)); the final PDF and slides go in this folder.

| File | What |
|---|---|
| `headings.md` | the headings of "P12 report", each with its owner, ready to paste |
| `slides.md` | the 14 slide titles with their owners (speaker notes); the text of slides 1–5 and 12 |
| `sections_member1.md` | drafts of the abstract and sections 1, 3, 8 and 9 |
| `sections_member4.md` | drafts of sections 6, 7.3 (RQ3 and the ablations) and 10 (Amen); slides 10, 11, 13 and 14 are in `slides.md` |
| `fill.py` | puts the numbers of `results/tables/` into the drafts: `python report/fill.py report/sections_member1.md report/slides.md` writes the copies to paste into `data/local/report/` (git-ignored). A result that does not exist yet shows as **[pending: table]**. Run it again when a table changes |

What each section contains: the owner's playbook, phase 4 ([docs/members/](../docs/members/README.md)).
Every number comes from `results/tables/` (never typed by hand).

## Report sections and owners

| Section | Owner |
|---|---|
| Abstract, 1 Introduction | 1 |
| 2 Related work | 3 |
| 3 Data and the knowledge graph | 1 |
| 4 M1: the GNN | 2 |
| 5 M2 and the answer step | 3 |
| 6 Experimental setup | 4 |
| 7 Results: RQ1 (2), RQ2 (3), RQ3 and ablations (4) | 2, 3, 4 |
| 8 Worked examples and error analysis | 1 |
| 9 Limitations (incl. responsible use: not medical advice) | 1 |
| 10 Conclusion | 4 |

## Slides and owners

| Slides | Owner |
|---|---|
| 1–3 (problem, thesis, system) | 1 |
| 4–5 (data and graph) | 1 |
| 6–7 (M1) | 2 |
| 8–9 (M2) | 3 |
| 10–11 (end-to-end results, ablations) | 4 |
| 12 (live demo) | 1 |
| 13–14 (conclusions, questions) | 4 |

## Dates

Drafts by **Thu Dec 10** · review the next member's section and merge **Fri Dec 11** · polish
**Sat Dec 12** · timed rehearsal **Sun Dec 13** · **submit Mon Dec 14** (tag `v1.0`).
Section owners: [docs/ROLES.md](../docs/ROLES.md) (top table).

Every model result is shown **next to its baseline**, with seeds and confidence intervals,
and negative results are reported as measured.
