# foodkg.m2: M2, the trained retriever (Member 3)

Ranks every candidate graph path for a question and passes the top 5 to the LLM.
Plain-language explanation and RQ2: [docs/PROJECT.md](../../../docs/PROJECT.md#m2-the-retriever-member-3).
Settings: [`configs/m2.yaml`](../../../configs/m2.yaml).

| Planned module | Does |
|---|---|
| `templates.py` (done) | `TEMPLATES`: 50 question templates, 12 level (`lvl_01`…), 12 allergen (`alg_`), 13 suitability (`suit_`), 13 two-constraint (`two_`), with slots `{dish}`, `{condition}`, `{allergen}`, `{nutrient}`; `NUTRIENT_NAMES` (EN/AR words for `{nutrient}`) |
| `gen_questions.py` (done) | `paraphrase(templates, n_en, n_ar)`: each template 20× EN + 20× AR with `foodkg.llm` (the playbook prompts; lines that lost a slot and duplicates dropped), **then** `generate(...)` fills names in code: training dishes only (`split["train"]`), their names in the question's language (`aliases` + `arab_dishes`), `fills_per_paraphrase` = 4 questions per paraphrase; `{allergen}` is half the time one the dish has in the graph (`allergen_hit_fraction`; with any allergen, 92% of the answers were "does not contain", which has no gold path); verdict and gold paths from `graph.paths.reference` (`foodkg.verdict` rules); `val_dish_fraction` of the dishes (`split_seed`) → `m2_val`. **Fails (`LeakageError`)** if a test dish id or name is in a question (exact alias match with `qa.link`, Arabic prefixes included; the filled training name itself is not searched, since "Potato kibbeh" contains "kibbeh"). `candidate_paths` is stored as `null` and recomputed at training time with `graph.paths.candidate_paths`. Tests: `tests/test_gen_questions.py` |
| `rankers.py` | one interface, four rankers: `BM25Ranker` (keyword rules over path sentences, with alias expansion) and `EncoderRanker` (untrained e5-small) are done; `M2Stage1Ranker(seed)` (done) is `EncoderRanker` with the stage-1 encoder `path("m2_encoder", seed=s)`; `M2Stage2Ranker(seed)` (done) adds the fusion MLP (numpy scoring; loads `m2_fusion`, M1's seed-0 embeddings and the edge → node table of graphs v0 and repaired). Each: `rank(question, paths) -> list of (path, score)`, highest first, every path returned (ties keep input order). Tests: `tests/test_rankers.py` (fake encoder; BM25 tests skip without `rank_bm25`) |
| `train.py` (stages 1 and 2 done) | `stage1_examples(questions, graph, ranker, n_neg)`: one example per (question, gold path) = ("query: " + question, "passage: " + gold path, 3 hard negatives = the untrained encoder's top non-gold candidates; candidates recomputed with the question's own entities); `train_stage1(examples, seed, out_dir)`: MultipleNegativesRankingLoss, no duplicate text in a batch; `run_stage1` (script 09). Stage 2: `stage2_data` (question and path vectors from the frozen stage-1 encoder, each path once; mean M1 embedding of each path's nodes), `train_stage2` (softmax cross-entropy over each question's candidates, gold paths as targets; saves `{"state_dict", "config"}` to `m2_fusion`), `run_stage2`. Stage 1 as planned: MultipleNegativesRankingLoss, "query: "/"passage: " prefixes, 1–3 hard negatives from the same question's candidates, batch 32, lr 2e-5, 1–2 epochs. Stage 2: freeze encoder; score = cosine + 2-layer MLP([question vector; mean M1 embedding of the path's entities]); softmax cross-entropy over the question's candidates |
| `metrics.py` (done) | `recall_at_k(ranked, gold, k=5)`: share of questions whose gold paths are **all** in the top 5 (questions without gold paths left out and counted); `evaluate(questions, graph, ranker)`: Recall@5 through `qa.retrieve` (link → candidates → rank, as every system), overall and by question type; `retrieval_rows` (the `retrieval_run` rows: top 20 per question + gold), `run_retrieval` (script 10: `m2_val` prints only; `test_questions` only with the final checkpoints in `m2.yaml`, writes `retrieval_run`); S16: `run_misses(seed, n=20)` picks n misses of the stage 1 and stage 2 test runs and gives each the reason the code can decide (`linking failed`, `gold not among the candidates`, `ranked 6-20`, `ranked below 20`), written to `retrieval_misses` with an empty `confirmed_reason` for a person (who may also write `graph lacks the fact`). Tests: `tests/test_m2_train.py` |

Scripts: `08_gen_m2_data.py`, `09_train_m2.py`, `10_eval_retrieval.py`.

## Watch out (leakage, docs/LEAKAGE.md)

- `08_gen_m2_data.py` must **fail** if any test dish from `split.json` appears.
- M1 embeddings: `m1_node_embeddings` with seed 0 from the main run only (`stage2.m1_embeddings_seed`).
- Every variant passes exactly k = 5 paths, so only ranking quality differs.
- Stage 1 alone is the "M2 without M1 embeddings" ablation; the untrained encoder is the
  "without fine-tuning" ablation. No extra runs needed.

Tests to add:
all rankers return the same paths, only reordered.
