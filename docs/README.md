# docs/: the project's documentation

Read in this order if you are new:

| Doc | Read it when | Time |
|---|---|---|
| [members/](members/README.md) | **first: your playbook, your complete plan** | 30 min |
| [PROJECT.md](PROJECT.md) | what we build, why, how we test it, timeline, what changed from the description | 10 min |
| [ROLES.md](ROLES.md) | owners, calendar, how we work in parallel, file ownership | 5 min |
| [GIT_WORKFLOW.md](GIT_WORKFLOW.md) | every git command: setup, daily loop, PRs, reviews, conflicts, Colab | 15 min |
| [COORDINATION.md](COORDINATION.md) | every hand-off and its fallback, the day-by-day calendar, channels, the test-set secrecy | 10 min |
| [VERDICT_GUIDE.md](VERDICT_GUIDE.md) | how every reference answer is decided (test writers, blind answers, gold paths) | 10 min |
| [DATASETS.md](DATASETS.md) | to know every source: link, version, licence, what we take from it | 5 min |
| [VALIDATION.md](VALIDATION.md) | to see the final check of the sources and the plan (Nov 25) and what is left to do | 5 min |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | before your first branch or pull request | 5 min |
| [COLAB.md](COLAB.md) | to set up Colab, Kaggle or your laptop | 5 min |
| [DATA_CONTRACTS.md](DATA_CONTRACTS.md) | before you write or read any file another member uses | reference |
| [LEAKAGE.md](LEAKAGE.md) | before you train, tune or evaluate anything | 5 min |
| [DECISIONS.md](DECISIONS.md) | to see what was decided after the plan, and the open questions | reference |
| [GITHUB_SETUP.md](GITHUB_SETUP.md) | one-time GitHub setup (Amen) and the gate checklists (each captain) | reference |
| [../AGENTS.md](../AGENTS.md) | instructions for AI coding agents | 5 min |

**Source documents** (shared outside the repo): the P12 project description (Nov 11), the
Plan (Nov 18) and the team work plan. The data plan agreed on Nov 25 replaces the Plan's data
sources (Recipe1M+, FAO): see DECISIONS.md D1–D18. Otherwise, if you find a conflict, the Plan
wins. Open an issue with the `decision` label.

**Keeping docs true:** a PR that changes a file format, a path, an owner or a decision updates
the matching doc in the same PR. `tests/test_config.py` fails if a path name in
`configs/paths.yaml` is missing from DATA_CONTRACTS.md.
