"""figures/headline.png: the main finding on one chart (standard model on a PCM chip over time)."""
import _common
import json

import numpy as np
import pandas as pd

from analogheart.plots import SERIES, TEXT, TEXT2, line_ci, plt, save
from analogheart.summary import pick
from analogheart.train import LABELS

res = _common.RESULTS / "ptb-xl"
s = pd.read_csv(res / "summary.csv")
key = json.loads((res / "key_numbers.json").read_text())
best = key["best_recipe"]


def series(recipe, family, prefix=""):
    d = pick(s, recipe, family).copy()
    out = pd.DataFrame({"label": d.label.values})
    for suf in ["", "_lo", "_hi"]:
        out["auroc" + suf] = d[prefix + "auroc" + suf].values
    spec = prefix + "specificity"
    out["fa"] = 100 * (1 - d[spec].values)
    out["fa_lo"] = 100 * (1 - d[spec + "_hi"].values)
    out["fa_hi"] = 100 * (1 - d[spec + "_lo"].values)
    return out


lines = [
    (series("standard", "pcm_nogdc"), "Standard model, no drift compensation", SERIES[0], "o"),
    (series("standard", "pcm_nogdc", "bn_"), "Standard + batch-norm recalibrated on the chip (no labels)", SERIES[1], "s"),
    (series("standard", "pcm_gdc"), "Standard + global drift compensation", SERIES[2], "^"),
    (series(best, "pcm_gdc"), LABELS[best] + " + drift compensation", SERIES[3], "D"),
]
dig = pick(s, "standard", "digital").iloc[0]
x = np.arange(len(lines[0][0]))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for d, lab, c, m in lines:
    line_ci(axes[0], x, d, "auroc", c, lab, m)
    line_ci(axes[1], x, d, "fa", c, lab, m)
axes[0].axhline(dig.auroc, color=TEXT2, ls=":", lw=1.2)
axes[1].axhline(100 * (1 - dig.specificity), color=TEXT2, ls=":", lw=1.2)
axes[0].set_ylim(0.85, 1.0)
axes[0].set_title("Ranking ECGs (AUROC): slips slowly", loc="left")
axes[0].set_ylabel("test AUROC")
axes[1].set_title("The factory alarm threshold: breaks within a day", loc="left")
axes[1].set_ylabel("false alarms per 100 normal ECGs")
axes[1].set_ylim(-2, 102)
for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels(lines[0][0].label.values)
    ax.set_xlabel("time since the weights were programmed into phase-change memory")
axes[0].annotate("dotted: ideal digital weights", xy=(0.02, 0.03), xycoords="axes fraction", color=TEXT2, fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.07))
fig.suptitle(
    "A heart-attack detector on a simulated PCM chip still ranks ECGs well, but its alarm threshold drifts until it flags everyone\n"
    f"PTB-XL test fold, MI vs normal, threshold set at 90% specificity with ideal weights; {key['seeds']} seeds x {key['chips_per_point']} simulated chips per point, band = 95% CI across seeds",
    x=0.01, ha="left", fontsize=10.5, color=TEXT,
)
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, _common.FIGURES / "headline.png")
print("ok")
