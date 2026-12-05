"""M1's baselines (RQ1). Owner: Member 2.

- most-frequent: each nutrient's majority training class (``metrics.majority_classes``);
- MLP: a dish's input is the mean of its ingredients' features [x; usda] (exactly M1's inputs,
  no message passing); 2 layers, then the same LevelHead;
- DistMult alone: node embeddings = a Linear map of the features, no message passing; link
  head only (link prediction, G10).
- the USDA calculator (G13): the ``calculator_only`` rows of ``calc_values`` (the book
  recipes of 20 test dishes, script 03b) through ``levels.level_of``, salt from sodium.
"""

from __future__ import annotations

import pandas as pd
import torch
from torch import nn

from foodkg import levels, schema
from foodkg.m1.metrics import majority_classes
from foodkg.m1.model import DistMultHead, LevelHead


def most_frequent(y_train) -> list[int]:
    """Per-nutrient majority class of the training labels (-1 skipped)."""
    return majority_classes(y_train)


def mean_ingredient_features(x, contains, num_nodes: int):
    """[N, F]: for each dish node, the mean of its ingredients' rows of ``x`` (0 if none).

    contains: [2, C] (dish, ingredient) pairs the model may see (hidden ones left out).
    """
    out = torch.zeros(num_nodes, x.shape[1], dtype=x.dtype, device=x.device)
    count = torch.zeros(num_nodes, 1, dtype=x.dtype, device=x.device)
    if contains.numel():
        out.index_add_(0, contains[0], x[contains[1]])
        count.index_add_(0, contains[0], torch.ones(contains.shape[1], 1, dtype=x.dtype,
                                                    device=x.device))
    return out / count.clamp(min=1)


class MLPBaseline(nn.Module):
    """dish_input [n, F] -> Linear -> ReLU -> dropout -> Linear -> ReLU -> LevelHead."""

    def __init__(self, in_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.levels = LevelHead(hidden)

    def forward(self, dish_input):
        return self.net(dish_input)


class DistMultOnly(nn.Module):
    """Learned node embeddings (Linear from features), no message passing; link head only."""

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.embed = nn.Linear(in_dim, hidden)
        self.link = DistMultHead(hidden)

    def forward(self, data):
        return self.embed(data.x)


def calculator_levels(calc_values: pd.DataFrame) -> dict[str, list[int]]:
    """dish node id -> [4] level classes (-1 = the calculator has no value) from the
    ``use == calculator_only`` rows of calc_values; salt from sodium_mg (D5)."""
    out = {}
    rows = calc_values[calc_values["use"] == "calculator_only"]
    for r in rows.to_dict("records"):
        values = {"fat": r["fat"], "saturated_fat": r["saturated_fat"], "sugars": r["sugars"],
                  "salt": levels.sodium_mg_to_salt_g(_num(r["sodium_mg"]))}
        lv = [levels.level_of(n, _num(values[n])) for n in levels.NUTRIENTS]
        dish = schema.dish_id(r["dish_slug"])
        if dish in out:
            raise ValueError(f"calc_values has two calculator_only rows for {dish}")
        out[dish] = [-1 if x is None else levels.LEVELS.index(x) for x in lv]
    return out


def _num(v) -> float | None:
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    f = float(v)
    return None if f != f else f
