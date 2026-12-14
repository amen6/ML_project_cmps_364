# data/test2/: test set 2 (D64)

`questions.jsonl`: 160 new questions about the 30 test dishes (40 per type, 80 English and 80
Arabic), made by `scripts/14_make_test2.py --seed 2026` (`foodkg.eval.testset2`) on Dec 14 and
committed **before any system was run on it**. It is used once, to evaluate v1 and v2 on
questions that played no part in designing v2 (test set 1 was used to analyse v1's errors).

- Combinations (dish × nutrient / condition / allergen) that test set 1 never asked, sampled at
  random: no person or model chose a question.
- References from the sources with test set 1's definitions (LU values and UK cutoffs, the rule
  table, the hand-made allergen table); the script first reproduces all 200 references of test
  set 1 and stops if one differs.
- No verdict above 60% of a type where the dishes allow. Limits: the 30 dishes give no "high"
  level, no "avoid" alone among the unused suitability combinations, and no unused allergen
  "contains"; the questions come from templates, so their wording is simpler than test set 1's.
- `gold_edge_ids` and `missing` are empty: test set 2 measures accuracy only.
