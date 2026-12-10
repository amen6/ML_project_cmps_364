"""95% confidence intervals: re-run the exam 1,000 times with a random redraw of the questions.

    ci([1, 0, 1, 1])        # (low, high) of the mean; settings from configs/eval.yaml

Percentile bootstrap over questions, seed 0. Two systems with the same questions get the same
redraws, because the draws depend only on the number of questions and the seed.

Owner: Member 4.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from foodkg.config import load_config


def ci(values: Sequence[float], *, resamples: int | None = None, level: float | None = None,
       seed: int = 0) -> tuple[float, float]:
    if len(values) == 0:
        raise ValueError("no values to resample")
    cfg = load_config("eval")
    resamples = resamples or int(cfg["bootstrap_resamples"])
    level = level or float(cfg["ci_level"])
    x = np.asarray(values, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(x), size=(resamples, len(x)))
    means = x[draws].mean(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)
