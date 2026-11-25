# docs/: the project's documentation

Read in this order if you are new:

| Doc | Read it when | Time |
|---|---|---|
| [PROJECT.md](PROJECT.md) | first: what we build, why, how we test it, timeline, what changed from the description | 10 min |
| [ROLES.md](ROLES.md) | to find your files, your weekly tasks and your hand-offs | 5 min |
| [DATASETS.md](DATASETS.md) | to know every source: link, version, licence, what we take from it | 5 min |
| [VALIDATION.md](VALIDATION.md) | to see the final check of the sources and the plan (Nov 25) and what is left to do | 5 min |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | before your first branch or pull request | 5 min |
| [COLAB.md](COLAB.md) | to set up Colab, Kaggle or your laptop | 5 min |
| [DATA_CONTRACTS.md](DATA_CONTRACTS.md) | before you write or read any file another member uses | reference |
| [LEAKAGE.md](LEAKAGE.md) | before you train, tune or evaluate anything | 5 min |
| [DECISIONS.md](DECISIONS.md) | to see what was decided after the plan, and the open questions | reference |
| [GITHUB_SETUP.md](GITHUB_SETUP.md) | repository admin (Member 4) and gate-day checklists | reference |

**Source documents** (shared outside the repo): the P12 project description (Nov 11), the
Plan (Nov 18) and the team work plan. The data plan agreed on Nov 25 replaces the Plan's data
sources (Recipe1M+, FAO): see DECISIONS.md D1–D18. Otherwise, if you find a conflict, the Plan
wins. Open an issue with the `decision` label.

**Keeping docs true:** a PR that changes a file format, a path, an owner or a decision updates
the matching doc in the same PR. `tests/test_config.py` fails if a path name in
`configs/paths.yaml` is missing from DATA_CONTRACTS.md.
