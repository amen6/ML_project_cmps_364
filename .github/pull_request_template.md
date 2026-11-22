## What this changes
<!-- One or two lines. Link the issue so the board updates itself: "Closes #12" -->

## How I checked it
- [ ] `ruff check src tests scripts demo` passes
- [ ] `pytest -q` passes
- [ ] I only changed files I own (otherwise I opened an issue instead; see docs/ROLES.md)
- [ ] No data files, model weights, book photos, tokens or API keys added
- [ ] If I added or renamed a file path: `configs/paths.yaml` and `docs/DATA_CONTRACTS.md` are updated
- [ ] If I changed a file format another member reads: I told them and updated `docs/DATA_CONTRACTS.md`
- [ ] The README of the folder I worked in still describes what is there

## Leakage check (anything that trains, tunes or evaluates a model)
- [ ] No test dish (30% in `split.json`) and no test question reaches training, tuning or prompts
- [ ] Dish nutrient levels are labels only, never M1 graph edges
- [ ] Error-detection scores come from the model that did not train on that triple (5-fold)
- [ ] Not applicable

## Command to reproduce / run
```
python scripts/XX_name.py --seed 0
```

## Output files produced (if any)
<!-- Path names from configs/paths.yaml, e.g. `edges` on Drive, `run_file` ours_seed0 in the repo -->
