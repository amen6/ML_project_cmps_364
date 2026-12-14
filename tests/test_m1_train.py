"""foodkg.m1.train on the toy graph: the loss goes down over 20 epochs, resume gives the same
weights, baselines run (needs torch + torch_geometric)."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from foodkg.graph import to_pyg  # noqa: E402
from foodkg.m1 import features, train  # noqa: E402
from m1_toy import toy_graph  # noqa: E402

SPLIT = {"train": ["tabbouleh"], "test": ["hummus"]}
CFG = {"split_seed": 42, "val_arab_dishes": 0, "feature_encoder": "fake",
       "feature_prefix": "passage: ", "usda_features": ["fat", "saturated_fat", "sugars", "salt"],
       "hidden": 16, "layers": 2, "dropout": 0.2, "lr": 0.01, "epochs": 4,
       "checkpoint_every": 2, "early_stopping_patience": 20, "arab_loss_weight": 0.2,
       "link_loss_weight": 1.0, "negatives_per_edge": 5, "class_weights": True}


@pytest.fixture
def m1():
    g = toy_graph()
    rng = np.random.default_rng(0)
    feats = features.build_features(
        g.nodes, pd.DataFrame({"ndb": [], "fat": [], "saturated_fat": [], "sugars": [],
                               "salt": []}),
        CFG, encode=lambda t: rng.normal(size=(len(t), 384)).astype(np.float32))
    return to_pyg.build(g, feats, SPLIT, None, CFG)


def test_rgcn_training_lowers_the_loss(m1):
    # The toy-graph loss jumps from epoch to epoch (fresh negatives, dropout), so one step can
    # go up on another torch version (#131); compare the mean of the first and last 5 epochs.
    out = train.run(dict(CFG, epochs=20), m1, model="rgcn", seed=0, out_dir=None, log=print)
    losses = out["losses"]
    assert len(losses) == 20 and np.mean(losses[-5:]) < np.mean(losses[:5])
    assert out["probs"].shape == (len(m1.dish), 4, 3)
    assert out["emb"].shape == (len(m1.node_ids), 16)


def test_resume_gives_the_same_weights(m1, tmp_path):
    full = train.run(CFG, m1, model="rgcn", seed=0, out_dir=tmp_path / "a")
    train.run(dict(CFG, epochs=2), m1, model="rgcn", seed=0, out_dir=tmp_path / "b")
    resumed = train.run(CFG, m1, model="rgcn", seed=0, out_dir=tmp_path / "b", resume=True)
    a, b = full["net"].state_dict(), resumed["net"].state_dict()
    assert all(torch.allclose(a[k], b[k]) for k in a)
    assert resumed["losses"] == full["losses"]
    saved = torch.load(tmp_path / "a" / "model.pt", weights_only=False)
    assert {"state_dict", "optimizer", "epoch", "config", "best_state_dict"} <= set(saved)


def test_baselines_run(m1):
    mf = train.run(CFG, m1, model="most_frequent", seed=0, out_dir=None)
    assert mf["probs"].shape == (len(m1.dish), 4, 3)
    mlp = train.run(CFG, m1, model="mlp", seed=0, out_dir=None)
    assert mlp["probs"] is not None and mlp["emb"] is None
    dm = train.run(CFG, m1, model="distmult", seed=0, out_dir=None)
    assert dm["probs"] is None and len(dm["losses"]) == CFG["epochs"]


def test_test_dish_labels_never_reach_the_loss(m1):
    """Changing a test dish's y row cannot happen through to_pyg; the loss reads train rows only."""
    rows = {m1.node_ids[n]: r for r, n in enumerate(m1.dish.tolist())}
    assert not train.train_mask(m1)[rows["dish:arab:hummus"]]
    assert (m1.y[rows["dish:arab:hummus"]] == -1).all()


def test_prediction_rows_and_upsert(m1, tmp_path):
    out = train.run(CFG, m1, model="most_frequent", seed=0, out_dir=None)
    rows = train.prediction_rows(m1, out["probs"], "main_seed0")
    assert list(rows.columns) == ["dish", "nutrient", "predicted_level", "p_low", "p_medium",
                                  "p_high", "model"]
    assert len(rows) == 2 * 4
    f = tmp_path / "m1_levels.json"
    key = ("model", "seed", "eval")
    train.upsert_json(f, {"model": "mlp", "seed": 0, "eval": "arab_test", "x": 1}, key)
    train.upsert_json(f, {"model": "mlp", "seed": 0, "eval": "arab_test", "x": 2}, key)
    train.upsert_json(f, {"model": "mlp", "seed": 1, "eval": "arab_test", "x": 3}, key)
    import json
    items = json.loads(f.read_text(encoding="utf-8"))
    assert [i["x"] for i in items] == [2, 3]


def test_calculator_levels_only_calculator_only_rows():
    from foodkg.m1 import baselines

    calc = pd.DataFrame({
        "dish_slug": ["hummus", "tabbouleh", "falafel"],
        "use": ["calculator_only", "label", "calculator_only"],
        "fat": ["10.0", "5.0", ""], "saturated_fat": ["1.0", "1.0", "6.0"],
        "sugars": ["0.5", "2.0", "30"], "sodium_mg": ["700", "100", ""],
    })
    out = baselines.calculator_levels(calc)
    assert set(out) == {"dish:arab:hummus", "dish:arab:falafel"}  # label rows never used
    assert out["dish:arab:hummus"] == [1, 0, 0, 2]  # 700 mg sodium -> 1.75 g salt: high
    assert out["dish:arab:falafel"] == [-1, 2, 2, -1]  # empty value -> no level, never a guess


def test_calculator_levels_two_rows_for_one_dish_is_an_error():
    from foodkg.m1 import baselines

    calc = pd.DataFrame({"dish_slug": ["hummus", "hummus"], "use": ["calculator_only"] * 2,
                         "fat": ["1", "2"], "saturated_fat": ["1", "1"], "sugars": ["1", "1"],
                         "sodium_mg": ["1", "1"]})
    with pytest.raises(ValueError):
        baselines.calculator_levels(calc)
