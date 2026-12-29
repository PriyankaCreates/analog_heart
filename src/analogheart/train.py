"""Training recipes: standard, and hardware-aware (weight-noise injection, clipping)."""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from .data import Dataset
from .evaluation import metrics, predict, threshold_at_specificity
from .models import ECGNet, clip_weights, set_train_eta


@dataclass
class Recipe:
    name: str = "standard"
    train_eta: float = 0.0  # weight-noise injection, std relative to max|W|
    clip_sigma: float = 0.0  # 0 = no clipping
    width: int = 32
    epochs: int = 20
    batch: int = 128
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 6


RECIPES = {
    "standard": Recipe("standard"),
    "noise5_clip": Recipe("noise5_clip", train_eta=0.05, clip_sigma=2.5),
    "noise10": Recipe("noise10", train_eta=0.10),
    "noise10_clip": Recipe("noise10_clip", train_eta=0.10, clip_sigma=2.5),
}
LABELS = {
    "standard": "Standard training",
    "noise5_clip": "Noise-aware (5%) + clipping",
    "noise10": "Noise-aware (10%), no clipping",
    "noise10_clip": "Noise-aware (10%) + clipping",
}


def _augment(xb: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Light, label-preserving augmentation: amplitude scaling and a random shift."""
    scale = 1 + 0.1 * torch.randn(xb.shape[0], 1, 1, generator=gen)
    shift = int(torch.randint(-50, 51, (1,), generator=gen))
    return torch.roll(xb * scale, shifts=shift, dims=-1)


def train(ds: Dataset, recipe: Recipe, seed: int = 0, verbose: bool = True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = ECGNet(width=recipe.width)
    set_train_eta(model, recipe.train_eta)
    opt = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=recipe.lr, total_steps=recipe.epochs * int(np.ceil(len(ds.train.y) / recipe.batch))
    )
    pos_w = torch.tensor((ds.train.y == 0).sum() / max(ds.train.y.sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    x = torch.from_numpy(ds.train.x)
    y = torch.from_numpy(ds.train.y).float()
    best, best_auc, bad, hist = None, -1.0, 0, []
    for ep in range(recipe.epochs):
        t = time.time()
        model.train()
        perm = torch.randperm(len(y), generator=gen)
        tot = 0.0
        for i in range(0, len(y), recipe.batch):
            b = perm[i : i + recipe.batch]
            opt.zero_grad()
            loss = loss_fn(model(_augment(x[b], gen)), y[b])
            loss.backward()
            opt.step()
            sched.step()
            if recipe.clip_sigma > 0:
                clip_weights(model, recipe.clip_sigma)
            tot += float(loss.detach()) * len(b)
        val_logit = predict(model, ds.val.x)
        auc = metrics(ds.val.y, val_logit, 0.0)["auroc"]
        hist.append({"epoch": ep, "loss": tot / len(y), "val_auroc": auc})
        if verbose:
            print(f"  [{recipe.name} s{seed}] ep {ep:2d} loss {tot/len(y):.4f} val AUROC {auc:.4f} ({time.time()-t:.1f}s)", flush=True)
        if auc > best_auc:
            best_auc, best, bad = auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= recipe.patience:
                break
    model.load_state_dict(best)
    model.eval()
    thr = threshold_at_specificity(ds.val.y, predict(model, ds.val.x), 0.90)
    return model, {"recipe": asdict(recipe), "seed": seed, "threshold": thr, "best_val_auroc": best_auc, "history": hist}


def save(model, info, path):
    torch.save({"state": model.state_dict(), "info": info}, path)


def load_model(path):
    ck = torch.load(path, weights_only=False)
    m = ECGNet(width=ck["info"]["recipe"]["width"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck["info"]
