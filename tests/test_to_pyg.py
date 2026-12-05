"""foodkg.graph.to_pyg and foodkg.m1.features on the toy graph (needs torch + torch_geometric)."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from foodkg.graph import to_pyg  # noqa: E402
from foodkg.m1 import features  # noqa: E402
from m1_toy import toy_graph  # noqa: E402

SPLIT = {"train": ["tabbouleh"], "test": ["hummus"]}
CFG = {"split_seed": 42, "val_arab_dishes": 0, "feature_encoder": "fake",
       "feature_prefix": "passage: ", "usda_features": ["fat", "saturated_fat", "sugars", "salt"]}
USDA = pd.DataFrame({"ndb": [900003, 900005], "fat": [100.0, 53.8], "saturated_fat": [13.8, 7.5],
                     "sugars": [0.0, None], "salt": [0.005, 0.2]})


def _fake_encode(texts):
    return np.ones((len(texts), 384), dtype=np.float32)


@pytest.fixture
def graph():
    return toy_graph()


@pytest.fixture
def feats(graph):
    return features.build_features(graph.nodes, USDA, CFG, encode=_fake_encode)


def test_features_shapes_and_usda(graph, feats):
    n = len(graph.nodes)
    assert feats["x"].shape == (n, 384) and feats["usda"].shape == (n, 4)
    row = feats["node_ids"].index("ing:900005")
    assert torch.allclose(feats["usda"][row],
                          torch.tensor(np.log1p([53.8, 7.5, 0.0, 0.2]), dtype=torch.float32))
    dish = feats["node_ids"].index("dish:arab:tabbouleh")
    assert feats["usda"][dish].abs().sum() == 0  # zeros for non-ingredients


def test_node_texts_use_prefix_and_english_name(graph):
    texts = features.node_texts(graph.nodes, "passage: ")
    assert texts[0] == "passage: tabbouleh" and "passage: fat high" in texts


def test_no_dish_has_level_edge(graph, feats):
    m1 = to_pyg.build(graph, feats, SPLIT, None, CFG)
    ei, et = m1.data.edge_index, m1.data.edge_type
    assert m1.data.x.shape == (len(graph.nodes), 388)
    assert set(et.tolist()) <= set(range(6))
    for h, t, r in zip(ei[0].tolist(), ei[1].tolist(), et.tolist(), strict=True):
        if r == 1:  # has_level: head must be an ingredient
            assert m1.node_ids[h].startswith("ing:")
        if r == 4:  # rev_has_level: tail must be an ingredient
            assert m1.node_ids[t].startswith("ing:")
    # toy GNN edges: 6 contains + 1 ing has_level + 2 in_group, each with a reverse
    assert ei.shape[1] == 2 * 9


def test_hidden_edge_and_its_reverse_are_gone(graph, feats):
    hidden = "e_0992c9e25c62"  # tabbouleh contains bulgur
    m1 = to_pyg.build(graph, feats, SPLIT, None, CFG, hide_edges={hidden})
    d, i = m1.index["dish:arab:tabbouleh"], m1.index["ing:900001"]
    pairs = set(zip(m1.data.edge_index[0].tolist(), m1.data.edge_index[1].tolist(), strict=True))
    assert (d, i) not in pairs and (i, d) not in pairs
    assert m1.data.edge_index.shape[1] == 2 * 8
    assert hidden in m1.contains_edge_ids  # still scoreable for link prediction


def test_test_dish_labels_are_minus_one(graph, feats):
    m1 = to_pyg.build(graph, feats, SPLIT, None, CFG)
    rows = {m1.node_ids[n]: r for r, n in enumerate(m1.dish.tolist())}
    assert (m1.y[rows["dish:arab:hummus"]] == -1).all()
    tab = m1.y[rows["dish:arab:tabbouleh"]].tolist()
    assert tab == [1, -1, 0, -1]  # fat medium (aub), sugars low (calc)
    assert m1.masks["arab_train"][rows["dish:arab:tabbouleh"]]
    assert not m1.masks["arab_train"][rows["dish:arab:hummus"]]


def test_arab_test_labels_only_through_metrics_function(graph, feats):
    m1 = to_pyg.build(graph, feats, SPLIT, None, CFG)
    rows, labels = to_pyg.arab_test_labels(graph, SPLIT, m1)
    assert m1.node_ids[m1.dish[rows[0]].item()] == "dish:arab:hummus"
    assert labels.tolist() == [[1, -1, -1, -1]]  # fat medium from lu


def test_hide_label_dishes(graph, feats):
    m1 = to_pyg.build(graph, feats, SPLIT, None, CFG, hide_label_dishes={"dish:arab:tabbouleh"})
    assert (m1.y == -1).all()


def test_fndds_masks_and_drop_fndds(graph, feats):
    nodes = pd.concat([graph.nodes, pd.DataFrame(
        {"type": ["dish"], "name": ["Chicken and rice casserole"], "name_ar": [""]},
        index=pd.Index(["dish:fndds:20000002"], name="node_id"))])
    extra = pd.DataFrame([
        {"edge_id": "e_f1", "head": "dish:fndds:20000002", "relation": "contains",
         "tail": "ing:900003", "source": "fndds", "status": "verified"},
        {"edge_id": "e_f2", "head": "dish:fndds:20000002", "relation": "has_level",
         "tail": "level:fat:low", "source": "fndds", "status": "verified"},
    ])
    g = type(graph)(nodes=nodes, edges=pd.concat([graph.edges, extra], ignore_index=True))
    f = features.build_features(nodes, USDA, CFG, encode=_fake_encode)
    fd = pd.DataFrame({"food_code": [20000002], "split": ["val"]})
    m1 = to_pyg.build(g, f, SPLIT, fd, CFG)
    row = [m1.node_ids[n] for n in m1.dish.tolist()].index("dish:fndds:20000002")
    assert m1.masks["fndds_val"][row] and m1.y[row, 0] == 0
    arab = to_pyg.build(g, f, SPLIT, fd, CFG, drop_fndds=True)
    assert "dish:fndds:20000002" not in arab.index
    assert arab.data.edge_index.shape[1] == 2 * 9


def test_features_must_match_graph(graph, feats):
    bad = dict(feats, node_ids=feats["node_ids"][:-1] + ["ing:1"])
    with pytest.raises(ValueError):
        to_pyg.build(graph, bad, SPLIT, None, CFG)
