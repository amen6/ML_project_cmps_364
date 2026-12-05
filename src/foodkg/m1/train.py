"""Training M1 and its baselines (script 06). Owner: Member 2.

    out = run(cfg, m1data, model="rgcn", seed=0, out_dir=path("m1_dir", seed=0), resume=True)
    out["probs"]   # [num_dishes, 4, 3] softmax of the best weights (eval mode)
    out["emb"]     # [N, hidden] encoder output (rgcn): what M2 gets from the main run, seed 0

Full batch, one forward per epoch (src/foodkg/m1/README.md, configs/m1.yaml):
- level loss: per nutrient, class-weighted cross-entropy (inverse class frequency on the
  training labels; -1 ignored), averaged as (1 - w) * FNDDS-train + w * Arab-train with
  w = arab_loss_weight (one group alone when the other has no labels);
- link loss (rgcn, distmult): BCE of DistMult on the visible ``contains`` pairs against
  ``negatives_per_edge`` random ingredients per pair, resampled every epoch;
- total = level loss + link_loss_weight x link loss; Adam(lr);
- early stopping on validation macro-F1 (mean over nutrients; FNDDS val + Arab val rows),
  patience ``early_stopping_patience``, at most ``epochs``; the best weights are kept. With no
  validation labels (toy graph) or for DistMult alone, every epoch counts as the best;
- checkpoint every ``checkpoint_every`` epochs to out_dir/model.pt (state_dict, optimizer,
  epoch, config, early-stopping state, RNG states; ``best_state_dict`` = the weights to use);
  ``resume`` continues from the last weights and gives the same result as an uninterrupted run.
LEAKAGE: the losses read only the fndds_train / arab_train rows; the Arab test rows of ``y`` are
always -1 (to_pyg); the FNDDS test rows are never read here (rule 19).
"""

from __future__ import annotations

import copy
import json
import random
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from foodkg.levels import LEVELS, NUTRIENTS
from foodkg.m1.baselines import DistMultOnly, MLPBaseline, mean_ingredient_features
from foodkg.m1.metrics import majority_classes, mean_macro_f1
from foodkg.m1.model import M1

MODELS = ("most_frequent", "mlp", "distmult", "rgcn")
Log = Callable[[str], None]


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_mask(m1) -> torch.Tensor:
    return m1.masks["fndds_train"] | m1.masks["arab_train"]


def class_weights(y: torch.Tensor, rows: torch.Tensor, enabled: bool = True) -> torch.Tensor:
    """[4, 3]: inverse class frequency per nutrient on the labeled training rows (0 if absent)."""
    w = torch.ones(len(NUTRIENTS), len(LEVELS))
    if not enabled:
        return w
    for j in range(len(NUTRIENTS)):
        col = y[rows, j]
        col = col[col >= 0]
        counts = torch.bincount(col, minlength=len(LEVELS)).float()
        w[j] = torch.where(counts > 0, len(col) / (len(LEVELS) * counts.clamp(min=1)), 0.0)
    return w


def _group_loss(logits, y, rows, cw) -> torch.Tensor | None:
    losses = []
    for j in range(len(NUTRIENTS)):
        t = y[rows, j]
        if (t >= 0).any():
            losses.append(F.cross_entropy(logits[rows, j], t, weight=cw[j], ignore_index=-1))
    return torch.stack(losses).mean() if losses else None


def level_loss(logits, y, masks, cw, arab_weight: float) -> torch.Tensor:
    fndds = _group_loss(logits, y, masks["fndds_train"], cw)
    arab = _group_loss(logits, y, masks["arab_train"], cw)
    if fndds is not None and arab is not None:
        return (1 - arab_weight) * fndds + arab_weight * arab
    if fndds is None and arab is None:
        return logits.sum() * 0.0
    return fndds if fndds is not None else arab


def link_loss(h, link_head, pairs, candidates, k: int, gen: torch.Generator) -> torch.Tensor:
    """BCE: true (dish, ingredient) pairs vs k random ingredients per pair."""
    if pairs.shape[1] == 0:
        return h.sum() * 0.0
    pos = link_head(h[pairs[0]], h[pairs[1]])
    pick = torch.randint(len(candidates), (pairs.shape[1] * k,), generator=gen)
    neg_ing = candidates[pick.to(candidates.device)]
    neg = link_head(h[pairs[0].repeat_interleave(k)], h[neg_ing])
    scores = torch.cat([pos, neg])
    labels = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)])
    return F.binary_cross_entropy_with_logits(scores, labels)


def visible_contains(m1, hide_edges=frozenset()) -> torch.Tensor:
    keep = [e not in hide_edges for e in m1.contains_edge_ids]
    return m1.contains[:, torch.tensor(keep, dtype=torch.bool)] if keep else m1.contains


def ingredient_nodes(m1) -> torch.Tensor:
    return torch.tensor([i for i, n in enumerate(m1.node_ids) if n.startswith("ing:")],
                        dtype=torch.long)


def run(
    cfg: Mapping,
    m1,
    *,
    model: str,
    seed: int,
    out_dir: Path | None,
    resume: bool = False,
    hide_edges=frozenset(),
    device: str | None = None,
    log: Log = print,
) -> dict:
    """Train one model; return probs, emb, losses and the early-stopping summary."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")
    set_seeds(seed)
    y = m1.y
    majority = majority_classes(y[train_mask(m1)].numpy())
    out = {"model": model, "seed": seed, "majority": majority, "losses": [], "emb": None,
           "probs": None, "best_epoch": None, "best_val_macro_f1": None, "epochs_run": 0}
    if model == "most_frequent":
        probs = torch.zeros(len(m1.dish), len(NUTRIENTS), len(LEVELS))
        for j, c in enumerate(majority):
            probs[:, j, c] = 1.0
        out["probs"] = probs
        return out

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = m1.data.to(dev)
    y = y.to(dev)
    masks = {k: v.to(dev) for k, v in m1.masks.items()}
    dish = m1.dish.to(dev)
    pairs = visible_contains(m1, hide_edges).to(dev)
    candidates = ingredient_nodes(m1).to(dev)
    cw = class_weights(m1.y, train_mask(m1), bool(cfg.get("class_weights", True))).to(dev)
    in_dim = data.x.shape[1]
    hidden, dropout = int(cfg["hidden"]), float(cfg["dropout"])

    if model == "rgcn":
        net = M1(in_dim, hidden, int(cfg["layers"]), dropout)
    elif model == "mlp":
        net = MLPBaseline(in_dim, hidden, dropout)
        dish_input = mean_ingredient_features(data.x, pairs, data.num_nodes)[dish]
    else:
        net = DistMultOnly(in_dim, hidden)
    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg["lr"]))
    gen = torch.Generator().manual_seed(seed)

    def level_logits():
        if model == "rgcn":
            return net.levels(net(data)[dish])
        return net.levels(net(dish_input))

    val_rows = masks["fndds_val"] | masks["arab_val"]
    has_val = model != "distmult" and bool((y[val_rows] >= 0).any())
    epochs, every = int(cfg["epochs"]), int(cfg["checkpoint_every"])
    patience = int(cfg["early_stopping_patience"])
    link_w, arab_w = float(cfg["link_loss_weight"]), float(cfg["arab_loss_weight"])
    k = int(cfg["negatives_per_edge"])

    state = {"epoch": -1, "best_score": -float("inf"), "best_epoch": None, "bad": 0,
             "best_state": None, "losses": []}
    ckpt = Path(out_dir) / "model.pt" if out_dir is not None else None
    if resume and ckpt is not None and ckpt.exists():
        # load on the CPU: RNG states must stay CPU ByteTensors (weights are copied to dev)
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        net.load_state_dict(saved["state_dict"])
        opt.load_state_dict(saved["optimizer"])
        state.update(saved["early_stopping"])
        torch.set_rng_state(saved["rng"]["torch"].cpu())
        gen.set_state(saved["rng"]["gen"].cpu())
        if saved["rng"].get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in saved["rng"]["cuda"]])
        log(f"resumed from {ckpt} after epoch {state['epoch']}")

    def save() -> None:
        """Last weights + optimizer (to resume) and the best weights (to use)."""
        if ckpt is None:
            return
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "optimizer": opt.state_dict(),
                    "best_state_dict": state["best_state"], "epoch": state["epoch"],
                    "config": dict(cfg), "model": model, "early_stopping": state,
                    "rng": {"torch": torch.get_rng_state(), "gen": gen.get_state(),
                            "cuda": torch.cuda.get_rng_state_all()
                            if torch.cuda.is_available() else None}}, ckpt)

    for epoch in range(state["epoch"] + 1, epochs):
        if state.get("stopped"):
            break
        net.train()
        opt.zero_grad()
        loss = torch.zeros((), device=dev)
        if model in ("rgcn", "mlp"):
            loss = loss + level_loss(level_logits(), y, masks, cw, arab_w)
        if model in ("rgcn", "distmult"):
            h = net(data)
            loss = loss + (link_w if model == "rgcn" else 1.0) * link_loss(
                h, net.link, pairs, candidates, k, gen)
        loss.backward()
        opt.step()
        state["losses"].append(float(loss.detach()))
        state["epoch"] = epoch

        if has_val:
            net.eval()
            with torch.no_grad():
                pred = level_logits().argmax(-1)
            score = mean_macro_f1(y[val_rows].cpu().numpy(), pred[val_rows].cpu().numpy())
        else:
            score = float(epoch)  # no validation labels: the last epoch is the best
        if score > state["best_score"]:
            state.update(best_score=score, best_epoch=epoch, bad=0,
                         best_state=copy.deepcopy(net.state_dict()))
        else:
            state["bad"] += 1
        stop = has_val and state["bad"] >= patience
        state["stopped"] = stop
        if (epoch + 1) % every == 0 or stop:
            save()
        if stop:
            log(f"early stop at epoch {epoch} (best {state['best_epoch']})")
            break

    save()
    if state["best_state"] is not None:
        net.load_state_dict(state["best_state"])
    net.eval()
    with torch.no_grad():
        if model != "distmult":
            out["probs"] = torch.softmax(level_logits(), dim=-1).cpu()
        if model == "rgcn":
            out["emb"] = net(data).cpu()
    out.update(losses=state["losses"], best_epoch=state["best_epoch"],
               best_val_macro_f1=state["best_score"] if has_val else None,
               epochs_run=state["epoch"] + 1, net=net)
    return out


def prediction_rows(m1, probs: torch.Tensor, model_tag: str, arab_only: bool = True):
    """m1_level_predictions rows: dish, nutrient, predicted_level, p_low, p_medium, p_high,
    model (docs/DATA_CONTRACTS.md §5)."""
    rows = []
    for r, node in enumerate(m1.dish.tolist()):
        dish = m1.node_ids[node]
        if arab_only and not dish.startswith("dish:arab:"):
            continue
        for j, nutrient in enumerate(NUTRIENTS):
            p = probs[r, j].tolist()
            rows.append({"dish": dish, "nutrient": nutrient,
                         "predicted_level": LEVELS[int(np.argmax(p))],
                         "p_low": p[0], "p_medium": p[1], "p_high": p[2], "model": model_tag})
    return pd.DataFrame(rows)


def upsert_json(file: Path, entry: dict, key: tuple[str, ...]) -> None:
    """Add ``entry`` to the JSON list in ``file``, replacing an entry with the same key fields."""
    file = Path(file)
    items = json.loads(file.read_text(encoding="utf-8")) if file.exists() else []
    items = [e for e in items if any(e.get(f) != entry.get(f) for f in key)]
    items.append(entry)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_best(ckpt: Path, in_dim: int, device: str | None = None):
    """An R-GCN M1 rebuilt from a checkpoint's config with its best weights, in eval mode."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    saved = torch.load(ckpt, map_location=dev, weights_only=False)
    if saved.get("model", "rgcn") != "rgcn":
        raise ValueError(f"{ckpt} holds a {saved['model']} model, not rgcn")
    cfg = saved["config"]
    net = M1(in_dim, int(cfg["hidden"]), int(cfg["layers"]), float(cfg["dropout"])).to(dev)
    net.load_state_dict(saved["best_state_dict"] or saved["state_dict"])
    net.eval()
    return net


def pair_scorer(net, m1) -> Callable[[str, list[str]], np.ndarray]:
    """(dish, ingredient ids) -> sigmoid(DistMult) with one forward pass of ``net`` on ``m1``."""
    with torch.no_grad():
        h = net(m1.data.to(next(net.parameters()).device))

    def score(dish: str, ingredients: list[str]) -> np.ndarray:
        with torch.no_grad():
            i = torch.tensor([m1.index[x] for x in ingredients], dtype=torch.long,
                             device=h.device)
            d = h[m1.index[dish]].expand(len(ingredients), -1)
            return torch.sigmoid(net.link(d, h[i])).cpu().numpy()

    return score
