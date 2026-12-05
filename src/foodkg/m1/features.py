"""Node features for M1 and the MLP baseline (script 05): name embedding + USDA values.

Owner: Member 2. Format: docs/DATA_CONTRACTS.md §5 (``node_features``).

    feats = build_features(load_graph("v0").nodes, usda_foods, load_config("m1"))
    torch.save(feats, path("node_features", mkdir=True))

For every node, in the order of ``nodes.csv``:
    x     [N, 384]  ``feature_prefix + name`` (English name, e.g. "passage: fat high"),
                    encoded with ``feature_encoder`` (multilingual-e5-small) through
                    sentence-transformers, normalize_embeddings=True, batch 256
    usda  [N, 4]    ingredient nodes: log1p of fat, saturated fat, sugars, salt per 100 g from
                    ``usda_foods`` (missing -> 0); zeros for every other node
The MLP baseline gets exactly these inputs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from foodkg import schema

ENCODE_BATCH = 256
Encoder = Callable[[list[str]], np.ndarray]


def node_texts(nodes: pd.DataFrame, prefix: str) -> list[str]:
    """prefix + English name for every node (``nodes`` indexed by node_id, column ``name``)."""
    return [f"{prefix}{name}" for name in nodes["name"].astype(str)]


def usda_matrix(
    node_ids: Sequence[str], usda_foods: pd.DataFrame, columns: Sequence[str]
) -> np.ndarray:
    """[N, len(columns)] float32: log1p of the per-100 g values of ``ing:<ndb>`` nodes; 0 for a
    missing value and for every non-ingredient node."""
    foods = usda_foods.assign(ndb=pd.to_numeric(usda_foods["ndb"]).astype(int))
    values = foods.drop_duplicates("ndb").set_index("ndb")[list(columns)].astype(float)
    out = np.zeros((len(node_ids), len(columns)), dtype=np.float32)
    for i, node in enumerate(node_ids):
        if schema.node_type(node) != "ing":
            continue
        ndb = int(node.split(":", 1)[1])
        if ndb in values.index:
            row = values.loc[ndb].to_numpy(dtype=float)
            out[i] = np.log1p(np.nan_to_num(row, nan=0.0))
    return out


def sentence_encoder(model_name: str, device: str | None = None) -> Encoder:
    """texts -> [n, dim] normalized embeddings with sentence-transformers (imported here)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(texts, batch_size=ENCODE_BATCH, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=True)

    return encode


def build_features(
    nodes: pd.DataFrame, usda_foods: pd.DataFrame, cfg: Mapping, encode: Encoder | None = None
) -> dict:
    """{"node_ids", "x", "usda", "encoder"} with torch tensors, ready for torch.save.

    ``encode`` defaults to ``sentence_encoder(cfg["feature_encoder"])``; tests pass a fake one.
    """
    import torch

    node_ids = [str(n) for n in nodes.index]
    encode = encode or sentence_encoder(cfg["feature_encoder"])
    x = np.asarray(encode(node_texts(nodes, cfg["feature_prefix"])), dtype=np.float32)
    if x.shape[0] != len(node_ids):
        raise ValueError(f"encoder returned {x.shape[0]} rows for {len(node_ids)} nodes")
    usda = usda_matrix(node_ids, usda_foods, cfg["usda_features"])
    return {
        "node_ids": node_ids,
        "x": torch.from_numpy(x),
        "usda": torch.from_numpy(usda),
        "encoder": cfg["feature_encoder"],
    }
