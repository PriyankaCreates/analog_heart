"""Put every trained model on simulated analog chips and measure what breaks.

For each model and each severity level we draw several independent "chips"
(hardware instances) and score the test fold at the operating point chosen on
the validation fold with ideal weights (90% specificity), as a deployed device
would. For static faults we also score a per-chip recalibrated threshold.

    python scripts/run_sweeps.py                # all models in models/ptb-xl
    python scripts/run_sweeps.py --source synthetic --chips 2
"""
import _common
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from analogheart import hardware as hw
from analogheart.data import load
from analogheart.evaluation import metrics, predict, threshold_at_specificity
from analogheart.train import load_model

GAUSS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]
LEVELS = [2, 3, 4, 6, 8, 16, 32]
STUCK = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15]
TIMES = list(hw.SECONDS.items())
REDUNDANCY = [1, 2, 4, 8]
SA1_SHARE_REVERSED = 1.75 / (9.04 + 1.75)


# (family, severity, label, hardware model, fixes to score, chips (None = --chips))
# fixes: "thr" = re-pick the threshold per chip on labelled validation ECGs,
#        "bn"  = re-estimate batch-norm statistics per chip on unlabeled ECGs
def conditions():
    yield "digital", 0.0, "ideal weights", hw.Ideal(), ("bn",), 1
    for e in GAUSS:
        yield "gaussian", e, f"{e*100:g}%", hw.GaussianNoise(e), ("thr", "bn"), None
    for L in LEVELS:
        yield "quantization", L, f"{L} levels", hw.Quantization(L), ("bn",), 1
    for r in STUCK:
        yield "stuck_at", r, f"{r*100:g}%", hw.StuckAt(r), ("thr", "bn"), None
    for lab, t in TIMES:
        yield "pcm_gdc", t, lab, hw.PCM(t, gdc=True), ("bn",), None
        yield "pcm_nogdc", t, lab, hw.PCM(t, gdc=False), ("bn",), None
    for k in REDUNDANCY:
        yield "pcm_1y_redundant", k, f"x{k}", hw.Redundant(hw.PCM(hw.SECONDS["1 year"], gdc=True), k), (), None
    # sensitivity check on the stuck-device split: the same rates with the split
    # reversed (mostly stuck at zero conductance), since the source study is paywalled
    for r in STUCK:
        yield "stuck_at_sa0", r, f"{r*100:g}%", hw.StuckAt(r, sa1_share=SA1_SHARE_REVERSED), (), None


_DS = None


def _job(args):
    global _DS
    path, source, n_chips, families = args
    torch.set_num_threads(1)
    if _DS is None:
        _DS = load(source)
    ds = _DS
    model, info = load_model(path)
    thr = info["threshold"]
    # the label-free fix uses held-out ECGs the model never trained on (the
    # validation fold, without its labels) and ships with its own factory
    # threshold: BN statistics re-estimated on those ECGs with ideal weights,
    # then 90% specificity on the validation fold
    cal = ds.val.x
    with hw.bn_recalibrated(model, cal):
        thr_bn = threshold_at_specificity(ds.val.y, predict(model, ds.val.x), 0.90)
    rows = []
    for ci, (fam, sev, lab, h, fixes, chips) in enumerate(conditions()):
        if families and fam not in families:
            continue
        for chip in range(chips or n_chips):
            seed = 1_000_003 * ci + 7919 * chip + 17
            with hw.on_chip(model, h, seed):
                lt = predict(model, ds.test.x)
                row = {"recipe": info["recipe"]["name"], "seed": info["seed"], "family": fam, "severity": sev, "label": lab, "chip": chip}
                row.update(metrics(ds.test.y, lt, thr))
                row["mean_logit_normal"] = float(lt[ds.test.y == 0].mean())
                row["mean_logit_mi"] = float(lt[ds.test.y == 1].mean())
                row["threshold"] = thr
                if "thr" in fixes:
                    # fix 1 (needs labels): re-pick the threshold on this chip with the validation fold
                    t2 = threshold_at_specificity(ds.val.y, predict(model, ds.val.x), 0.90)
                    m2 = metrics(ds.test.y, lt, t2)
                    row["recal_sensitivity"] = m2["sensitivity"]
                    row["recal_specificity"] = m2["specificity"]
                if "bn" in fixes:
                    # fix 2 (label-free): re-estimate batch-norm statistics on this chip from unlabeled held-out ECGs
                    with hw.bn_recalibrated(model, cal):
                        m3 = metrics(ds.test.y, predict(model, ds.test.x), thr_bn)
                    row["bn_auroc"] = m3["auroc"]
                    row["bn_sensitivity"] = m3["sensitivity"]
                    row["bn_specificity"] = m3["specificity"]
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="ptb-xl")
    ap.add_argument("--chips", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--models", nargs="*", default=None, help="only these model stems")
    ap.add_argument("--families", nargs="*", default=None, help="only these fault families (rows then override the full sweep)")
    a = ap.parse_args()
    paths = sorted((_common.MODELS / a.source).glob("*.pt"))
    out = _common.RESULTS / a.source
    part = _common.MODELS / a.source / "sweeps"  # per-model results, so a rerun resumes
    part.mkdir(parents=True, exist_ok=True)
    suffix = "" if not a.families else "__" + "-".join(a.families)
    todo = [p for p in paths if not (part / f"{p.stem}{suffix}.csv").exists() and (a.models is None or p.stem in a.models)]
    with ProcessPoolExecutor(a.jobs) as ex:
        for p, r in zip(todo, ex.map(_job, [(p, a.source, a.chips, a.families) for p in todo])):
            pd.DataFrame(r).to_csv(part / f"{p.stem}{suffix}.csv", index=False)
            print(f"swept {p.name}{suffix}", flush=True)
    frames = []
    for p in paths:
        base = pd.read_csv(part / f"{p.stem}.csv")
        for extra in sorted(part.glob(f"{p.stem}__*.csv")):  # partial reruns replace their families
            e = pd.read_csv(extra)
            base = pd.concat([base[~base.family.isin(e.family.unique())], e], ignore_index=True)
        frames.append(base)
    raw = pd.concat(frames, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out / "sweeps_raw.csv.gz", index=False)
    print(f"wrote {len(raw)} rows")


if __name__ == "__main__":
    main()
