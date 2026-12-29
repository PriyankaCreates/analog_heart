"""Train every recipe x seed (in parallel, one CPU thread per job).

    python scripts/train_models.py                    # PTB-XL, 4 recipes x 5 seeds
    python scripts/train_models.py --source synthetic --seeds 1 --epochs 3
"""
import _common
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import torch

from analogheart.data import load
from analogheart.train import RECIPES, save, train

_DS = None


def _job(args):
    global _DS
    name, seed, source, epochs = args
    torch.set_num_threads(1)
    if _DS is None:
        _DS = load(source)
    r = RECIPES[name] if epochs is None else replace(RECIPES[name], epochs=epochs)
    model, info = train(_DS, r, seed=seed)
    info["source"] = source
    path = _common.MODELS / source / f"{name}_s{seed}.pt"
    save(model, info, path)
    return name, seed, info["best_val_auroc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="ptb-xl")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--recipes", nargs="*", default=list(RECIPES))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    (_common.MODELS / a.source).mkdir(parents=True, exist_ok=True)
    jobs = [(r, s, a.source, a.epochs) for s in range(a.seeds) for r in a.recipes]
    jobs = [j for j in jobs if not (_common.MODELS / a.source / f"{j[0]}_s{j[1]}.pt").exists()]
    with ProcessPoolExecutor(a.jobs) as ex:
        for name, seed, auc in ex.map(_job, jobs):
            print(f"done {name} seed {seed}: val AUROC {auc:.4f}", flush=True)
    desc = load(a.source).describe()
    (_common.RESULTS / a.source).mkdir(parents=True, exist_ok=True)
    (_common.RESULTS / a.source / "dataset.json").write_text(json.dumps(desc, indent=2))


if __name__ == "__main__":
    main()
