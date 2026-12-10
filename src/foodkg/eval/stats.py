"""McNemar's exact test: do two systems differ on the questions where they disagree?

Owner: Member 4. Needs the ``eval`` extra (statsmodels).
"""

from __future__ import annotations

from collections.abc import Sequence


def mcnemar(ours: Sequence[bool], other: Sequence[bool]) -> dict:
    """``ours[i]`` and ``other[i]``: was question i answered right. Returns how many only ours
    and only the other got right, and the exact two-sided p value."""
    from statsmodels.stats.contingency_tables import mcnemar as exact_test

    if len(ours) != len(other):
        raise ValueError(f"the two systems answered {len(ours)} and {len(other)} questions")
    pairs = [(bool(a), bool(b)) for a, b in zip(ours, other, strict=True)]
    table = [[pairs.count((True, True)), pairs.count((True, False))],
             [pairs.count((False, True)), pairs.count((False, False))]]
    return {"only_ours": table[0][1], "only_other": table[1][0],
            "p": float(exact_test(table, exact=True).pvalue)}
