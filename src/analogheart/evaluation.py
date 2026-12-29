"""Clinically framed metrics: AUROC, sensitivity at a deployed operating point,
missed MIs, calibration."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


@torch.no_grad()
def predict(model, x: np.ndarray, batch: int = 512) -> np.ndarray:
    """Logits for an array of ECGs."""
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        out.append(model(torch.from_numpy(x[i : i + batch])).numpy())
    return np.concatenate(out)


def threshold_at_specificity(y: np.ndarray, logit: np.ndarray, spec: float = 0.90) -> float:
    """Smallest threshold whose specificity on (y, logit) is >= spec."""
    neg = np.sort(logit[y == 0])
    k = int(np.ceil(spec * len(neg))) - 1
    k = min(max(k, 0), len(neg) - 1)
    return float(neg[k])


def ece(y, p, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def metrics(y: np.ndarray, logit: np.ndarray, thr: float) -> dict:
    p = 1 / (1 + np.exp(-np.clip(logit, -50, 50)))
    pred = logit > thr
    tp = int((pred & (y == 1)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    fp = int((pred & (y == 0)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    finite = np.isfinite(logit)
    try:
        auroc = float(roc_auc_score(y[finite], logit[finite]))
        auprc = float(average_precision_score(y[finite], logit[finite]))
    except ValueError:
        auroc = auprc = float("nan")
    return {
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": sens,
        "specificity": spec,
        "f1": f1,
        "missed_mi_per_100": 100 * (1 - sens),
        "false_alarms_per_100": 100 * (1 - spec),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": ece(y, p),
    }


def bootstrap_ci(y, logit, thr, key="auroc", n=1000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(metrics(y[i], logit[i], thr)[key])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def mean_ci(values, alpha=0.05) -> tuple[float, float, float]:
    """Mean and t-interval across independent runs (seeds)."""
    from scipy import stats

    v = np.asarray(values, dtype=float)
    m = float(v.mean())
    if len(v) < 2:
        return m, m, m
    h = float(stats.t.ppf(1 - alpha / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return m, m - h, m + h
