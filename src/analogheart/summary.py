"""Aggregate chip-level sweep results: chips -> per-seed means -> mean and 95% CI across seeds."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import mean_ci

KEYS = ["auroc", "sensitivity", "specificity", "missed_mi_per_100", "false_alarms_per_100", "f1", "ece", "recal_sensitivity", "recal_specificity", "mean_logit_normal", "mean_logit_mi", "bn_auroc", "bn_sensitivity", "bn_specificity"]


def summarise(raw: pd.DataFrame) -> pd.DataFrame:
    keys = [k for k in KEYS if k in raw]
    per_seed = raw.groupby(["recipe", "family", "severity", "label", "seed"], sort=False)[keys].mean().reset_index()
    rows = []
    for (rec, fam, sev, lab), g in per_seed.groupby(["recipe", "family", "severity", "label"], sort=False):
        chips = raw[(raw.recipe == rec) & (raw.family == fam) & (raw.severity == sev)]
        row = {"recipe": rec, "family": fam, "severity": sev, "label": lab, "n_seeds": len(g), "n_chips": len(chips)}
        for k in keys:
            v = g[k].dropna()
            if len(v) == 0:
                continue
            m, lo, hi = mean_ci(v.values)
            row[k] = m
            row[k + "_lo"] = lo
            row[k + "_hi"] = hi
        # the unlucky chip: 5th percentile of AUROC / sensitivity, 95th of missed MIs, over all chips
        row["auroc_p5"] = float(np.quantile(chips["auroc"], 0.05))
        row["sensitivity_p5"] = float(np.quantile(chips["sensitivity"], 0.05))
        row["missed_mi_p95"] = float(np.quantile(chips["missed_mi_per_100"], 0.95))
        rows.append(row)
    return pd.DataFrame(rows)


def pick(s: pd.DataFrame, recipe: str, family: str, severity=None) -> pd.DataFrame:
    out = s[(s.recipe == recipe) & (s.family == family)]
    if severity is not None:
        out = out[np.isclose(out.severity.astype(float), float(severity))]
    return out
