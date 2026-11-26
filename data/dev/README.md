# data/dev/: development questions (training dishes only)

`questions.jsonl` (`dev_questions`, owner: Amen, merged by Sat Nov 28 6 pm): **20 questions
about training dishes**, 5 per type (`level`, `allergen`, `suitability`, `two_constraint`),
5 of them in Arabic, `qid` `d01`–`d20`. Same fields as the test questions
([DATA_CONTRACTS §2](../../docs/DATA_CONTRACTS.md#2-test-sets-repodatatest-frozen-at-gate1-data)),
references computed the same way from the training dishes' labels (book fat and
`calc_values`) and, for allergens, from the book recipe read by hand.

They are **not secret**: everyone, Moussa included, may read them. Use them for the walking
skeleton, for tuning the answer prompt (Moussa), for developing systems and scoring (Amen)
and for demo examples (Jad). **Never report results on them**: reported numbers come only
from `data/test/`.
