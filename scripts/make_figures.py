"""Summaries, tables, key numbers and charts from results/<source>/sweeps_raw.csv."""
import _common
import argparse
import json

import numpy as np
import pandas as pd

from analogheart.plots import GRID, MARKERS, SERIES, TEXT, TEXT2, line_ci, plt, save
from analogheart.summary import pick, summarise
from analogheart.train import LABELS, RECIPES

ORDER = list(RECIPES)


def fmt(v, d=3):
    return f"{v:.{d}f}"


def ci(row, k, d=3, scale=1.0):
    return f"{row[k]*scale:.{d}f} [{row[k+'_lo']*scale:.{d}f}, {row[k+'_hi']*scale:.{d}f}]"


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="ptb-xl")
    a = ap.parse_args()
    res = _common.RESULTS / a.source
    fig_dir = _common.FIGURES if a.source == "ptb-xl" else _common.FIGURES / a.source
    raw = pd.read_csv(res / "sweeps_raw.csv.gz")
    s = summarise(raw)
    s.to_csv(res / "summary.csv", index=False)
    recipes = [r for r in ORDER if r in set(s.recipe)]
    color = {r: SERIES[i] for i, r in enumerate(ORDER)}
    mark = {r: MARKERS[i] for i, r in enumerate(ORDER)}
    tables = {}

    # ---- digital baseline
    rows = []
    for r in recipes:
        d = pick(s, r, "digital").iloc[0]
        rows.append({"Training": LABELS[r], "AUROC": ci(d, "auroc"), "Sensitivity": ci(d, "sensitivity", 1, 100) + "%",
                     "Specificity": ci(d, "specificity", 1, 100) + "%", "F1": ci(d, "f1"), "ECE": ci(d, "ece")})
    tables["digital_baseline"] = pd.DataFrame(rows)

    # ---- severity tables: AUROC and missed MIs per family
    fams = {"gaussian": "Weight noise (std / max weight)", "quantization": "Levels per device",
            "stuck_at": "Stuck devices", "stuck_at_sa0": "Stuck devices, split reversed (mostly stuck at zero)", "pcm_gdc": "PCM, time since programming (with drift compensation)",
            "pcm_nogdc": "PCM, time since programming (no drift compensation)", "pcm_1y_redundant": "PCM at 1 year, device pairs per weight"}
    for fam, title in fams.items():
        if fam not in set(s.family):
            continue
        rows = []
        for lab in pick(s, recipes[0], fam).label:
            row = {title: lab}
            for r in recipes:
                d = s[(s.recipe == r) & (s.family == fam) & (s.label == lab)].iloc[0]
                row[LABELS[r]] = f"{d['auroc']:.3f} / {d['false_alarms_per_100']:.0f} / {d['missed_mi_per_100']:.0f}"
            rows.append(row)
        tables[fam] = pd.DataFrame(rows)

    # ---- operating point & recalibration (standard model)
    rows = []
    for fam in ["gaussian", "stuck_at"]:
        for r in [recipes[0], recipes[-1]]:
            for _, d in pick(s, r, fam).iterrows():
                rows.append({"Fault": fam, "Severity": d.label, "Training": LABELS[r],
                             "Sens. fixed thr": f"{100*d.sensitivity:.1f}%", "Spec. fixed thr": f"{100*d.specificity:.1f}%",
                             "Sens. recalibrated": f"{100*d.recal_sensitivity:.1f}%", "Spec. recalibrated": f"{100*d.recal_specificity:.1f}%"})
    tables["operating_point"] = pd.DataFrame(rows)

    for k, t in tables.items():
        t.to_csv(res / f"{k}.csv", index=False)
        (res / f"{k}.md").write_text(md_table(t) + "\n")

    # ---- key numbers
    def g(r, fam, sev, key="auroc"):
        return float(pick(s, r, fam, sev)[key].iloc[0])

    std, best = "standard", None
    yr = 365 * 86400.0
    best = min(recipes[1:], key=lambda r: g(r, "pcm_gdc", yr, "false_alarms_per_100") + g(r, "pcm_gdc", yr, "missed_mi_per_100")) if len(recipes) > 1 else std
    key = {"source": a.source, "best_recipe": best, "chips_per_point": int(raw[raw.family == "gaussian"].chip.max() + 1),
           "seeds": int(raw.seed.nunique())}
    for r in recipes:
        kr = {}
        kr["digital_auroc"] = g(r, "digital", 0)
        kr["digital_sens"] = g(r, "digital", 0, "sensitivity")
        kr["digital_spec"] = g(r, "digital", 0, "specificity")
        for lab, t in [("1h", 3600.0), ("1d", 86400.0), ("1mo", 30 * 86400.0), ("1y", yr), ("10y", 10 * yr)]:
            for k2, col in [("auroc", "auroc"), ("missed", "missed_mi_per_100"), ("false_alarm", "false_alarms_per_100"), ("missed_p95", "missed_mi_p95"),
                            ("bn_auroc", "bn_auroc"), ("bn_sens", "bn_sensitivity"), ("bn_spec", "bn_specificity"), ("logit_normal", "mean_logit_normal")]:
                kr[f"pcm_{lab}_{k2}"] = g(r, "pcm_gdc", t, col)
                kr[f"pcm_nogdc_{lab}_{k2}"] = g(r, "pcm_nogdc", t, col)
        for e in [0.05, 0.10, 0.20]:
            kr[f"gauss_{e}_auroc"] = g(r, "gaussian", e)
            kr[f"gauss_{e}_missed"] = g(r, "gaussian", e, "missed_mi_per_100")
            kr[f"gauss_{e}_spec"] = g(r, "gaussian", e, "specificity")
            kr[f"gauss_{e}_recal_sens"] = g(r, "gaussian", e, "recal_sensitivity")
            kr[f"gauss_{e}_bn_sens"] = g(r, "gaussian", e, "bn_sensitivity")
            kr[f"gauss_{e}_bn_spec"] = g(r, "gaussian", e, "bn_specificity")
            kr[f"gauss_{e}_logit_normal"] = g(r, "gaussian", e, "mean_logit_normal")
            kr[f"gauss_{e}_auroc_p5"] = g(r, "gaussian", e, "auroc_p5")
        for L in [2, 3, 4, 8, 16]:
            kr[f"quant_{L}_auroc"] = g(r, "quantization", L)
            kr[f"quant_{L}_missed"] = g(r, "quantization", L, "missed_mi_per_100")
            kr[f"quant_{L}_spec"] = g(r, "quantization", L, "specificity")
        for f in [0.01, 0.02, 0.05, 0.10]:
            kr[f"stuck_{f}_auroc"] = g(r, "stuck_at", f)
            kr[f"stuck_{f}_missed"] = g(r, "stuck_at", f, "missed_mi_per_100")
            kr[f"stuck_{f}_recal_sens"] = g(r, "stuck_at", f, "recal_sensitivity")
            kr[f"stuck_{f}_spec"] = g(r, "stuck_at", f, "specificity")
            kr[f"stuck_{f}_bn_sens"] = g(r, "stuck_at", f, "bn_sensitivity")
            kr[f"stuck_{f}_bn_spec"] = g(r, "stuck_at", f, "bn_specificity")
            kr[f"stuck_{f}_auroc_p5"] = g(r, "stuck_at", f, "auroc_p5")
        if "stuck_at_sa0" in set(s.family):
            for f in [0.01, 0.02, 0.05, 0.10]:
                kr[f"stuck_sa0_{f}_auroc"] = g(r, "stuck_at_sa0", f)
                kr[f"stuck_sa0_{f}_spec"] = g(r, "stuck_at_sa0", f, "specificity")
        for lab, t in [("1y", yr), ("10y", 10 * yr)]:
            kr[f"pcm_{lab}_gdc_bn_spec"] = g(r, "pcm_gdc", t, "bn_specificity")
            kr[f"pcm_{lab}_gdc_bn_sens"] = g(r, "pcm_gdc", t, "bn_sensitivity")
        for k in [1, 2, 4, 8]:
            kr[f"red_{k}_missed"] = g(r, "pcm_1y_redundant", k, "missed_mi_per_100")
            kr[f"red_{k}_auroc"] = g(r, "pcm_1y_redundant", k)
            kr[f"red_{k}_false_alarm"] = g(r, "pcm_1y_redundant", k, "false_alarms_per_100")
        kr["digital_logit_normal"] = g(r, "digital", 0, "mean_logit_normal")
        key[r] = kr
    (res / "key_numbers.json").write_text(json.dumps(key, indent=2))

    # ---- charts
    def sev_axis(fam):
        d = pick(s, std, fam)
        return d.severity.astype(float).values, d.label.values

    # 1) sweep grid
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    panels = [("gaussian", "Random weight noise", "noise std as % of the largest weight", True),
              ("quantization", "Few conductance levels", "levels per device (log scale)", True),
              ("stuck_at", "Stuck devices", "share of devices stuck (log scale)", True),
              ("pcm_gdc", "Phase-change memory over time", "time since programming", False)]
    for ax, (fam, title, xl, numeric) in zip(axes.flat, panels):
        x, labs = sev_axis(fam)
        xx = x * 100 if fam == "gaussian" else (x if numeric else np.arange(len(x)))
        for r in recipes:
            line_ci(ax, xx, pick(s, r, fam), "auroc", color[r], LABELS[r], mark[r])
        ax.axhline(pick(s, std, "digital").auroc.iloc[0], color=TEXT2, ls=":", lw=1.2)
        if fam in ("quantization", "stuck_at"):
            ax.set_xscale("log")
            ax.set_xticks(x)
            ax.set_xticklabels(labs, rotation=0 if fam == "quantization" else 30)
            ax.minorticks_off()
            if fam == "quantization":
                ax.set_xticklabels([str(int(v)) for v in x])
        if not numeric:
            ax.set_xticks(xx)
            ax.set_xticklabels(labs)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xl)
        ax.set_ylabel("test AUROC")
        lo = float(min(pick(s, r, fam).auroc.min() for r in recipes))
        ax.set_ylim(max(0.5, lo - 0.02), 1.0)
    axes[0, 0].annotate("dotted: ideal digital weights", xy=(0.02, 0.03), xycoords="axes fraction", color=TEXT2, fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(recipes), bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(f"How MI detection degrades as weights get less ideal (mean of {key['seeds']} seeds x {key['chips_per_point']} chips each, band = 95% CI across seeds)", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, fig_dir / "sweeps_auroc.png")

    # 2) missed MIs over PCM time, both GDC states, standard vs best
    x, labs = sev_axis("pcm_gdc")
    xi = np.arange(len(x))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, fam, title in [(axes[0], "pcm_nogdc", "Without drift compensation"), (axes[1], "pcm_gdc", "With global drift compensation")]:
        for r in recipes:
            line_ci(ax, xi, pick(s, r, fam), "false_alarms_per_100", color[r], LABELS[r], mark[r])
        ax.axhline(100 * (1 - pick(s, std, "digital").specificity.iloc[0]), color=TEXT2, ls=":", lw=1.2)
        ax.set_xticks(xi)
        ax.set_xticklabels(labs)
        ax.set_title(title, loc="left")
        ax.set_xlabel("time since programming the PCM chip")
    axes[0].set_ylabel("false alarms per 100 normal ECGs (fixed threshold)")
    axes[0].legend(loc="upper left", fontsize=8)
    save(fig, fig_dir / "pcm_drift.png")

    # 3) operating point: specificity & sensitivity at fixed threshold vs recalibrated (gaussian)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    x, _ = sev_axis("gaussian")
    for r in [std, best]:
        d = pick(s, r, "gaussian")
        line_ci(axes[0], x * 100, d, "sensitivity", color[r], LABELS[r] + ", threshold fixed at the factory", mark[r])
        line_ci(axes[0], x * 100, d, "recal_sensitivity", color[r], LABELS[r] + ", threshold recalibrated per chip", mark[r], ls="--")
        line_ci(axes[1], x * 100, d, "specificity", color[r], LABELS[r] + ", fixed", mark[r])
        line_ci(axes[1], x * 100, d, "recal_specificity", color[r], LABELS[r] + ", recalibrated", mark[r], ls="--")
    for ax, t in [(axes[0], "Sensitivity (MIs caught)"), (axes[1], "Specificity (normals cleared)")]:
        ax.set_title(t, loc="left")
        ax.set_xlabel("weight noise, % of the largest weight")
        ax.yaxis.set_major_formatter(matplotlib_pct())
    axes[0].legend(fontsize=7.5, loc="lower left")
    save(fig, fig_dir / "operating_point.png")

    # 4) redundancy
    fig, ax = plt.subplots(figsize=(6, 3.8))
    x, labs = sev_axis("pcm_1y_redundant")
    for r in recipes:
        line_ci(ax, x, pick(s, r, "pcm_1y_redundant"), "false_alarms_per_100", color[r], LABELS[r], mark[r])
    ax.axhline(100 * (1 - pick(s, std, "digital").specificity.iloc[0]), color=TEXT2, ls=":", lw=1.2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(v)) for v in x])
    ax.minorticks_off()
    ax.set_xlabel("PCM device pairs averaged per weight")
    ax.set_ylabel("false alarms per 100 normal ECGs, 1 year in")
    ax.set_title("Averaging device pairs pulls the threshold back", loc="left")
    ax.legend(fontsize=8)
    save(fig, fig_dir / "redundancy.png")
    print(json.dumps({k: v for k, v in key.items() if not isinstance(v, dict)}, indent=1))


def matplotlib_pct():
    from matplotlib.ticker import FuncFormatter

    return FuncFormatter(lambda v, _: f"{100*v:.0f}%")


if __name__ == "__main__":
    main()
