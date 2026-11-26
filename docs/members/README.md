# docs/members/: one playbook per person

Each playbook is that person's complete plan: setup, every task in order (with its GitHub
issue title, inputs, the code to write, the output, the check), hand-offs, the rules that
apply to them, reviews, gate duty, report sections and slides. Nothing else is needed to
start; the links inside point to the details.

| # | Name | Workstream | Branch | Playbook |
|---|---|---|---|---|
| 1 | Jad | Data and knowledge graph | `data-kg` | [1-jad-data-kg.md](1-jad-data-kg.md) |
| 2 | Jouni | M1, the GNN | `m1-gnn` | [2-jouni-m1-gnn.md](2-jouni-m1-gnn.md) |
| 3 | Moussa | M2 and the question path | `m2-retriever` | [3-moussa-m2-retriever.md](3-moussa-m2-retriever.md) |
| 4 | Amen | Systems and evaluation | `qa-eval` | [4-amen-systems-eval.md](4-amen-systems-eval.md) |

**Read in this order on day one (about an hour):**
1. [docs/PROJECT.md](../PROJECT.md): the project in one page.
2. Your playbook, all of it.
3. [docs/LEAKAGE.md](../LEAKAGE.md): what must never reach training, tuning or prompts.
4. [docs/GIT_WORKFLOW.md](../GIT_WORKFLOW.md): §1–§7 (setup, daily loop, pull requests).
5. [docs/COORDINATION.md](../COORDINATION.md): the hand-offs and the calendar.
6. The [DATA_CONTRACTS.md](../DATA_CONTRACTS.md) sections of the files you read and write.

**AI agents** start at [AGENTS.md](../../AGENTS.md). **Claude Code** loads it by itself
(through `CLAUDE.md`) when you open it in the repo folder on your branch: just say *"let's
start"*. **Claude in the browser or desktop app** does not load repo files by itself: start
every chat with *"Read AGENTS.md and docs/members/<your playbook> from the repo, then follow
AGENTS.md §3"*. Give your agent one task id at a time:
*"Read AGENTS.md and docs/members/2-jouni-m1-gnn.md, then do task G5."*

Task ids: **J** = Jad, **G** = Jouni (GNN), **S** = Moussa (search/retrieval), **A** = Amen.
