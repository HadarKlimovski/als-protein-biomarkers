"""Figure 2 (revision) — unadjusted vs age + sex adjusted slope chart.

A redraw of `klimovski_et_al/manuscript_code/figure_3/
fig2c_slope_unadjusted_vs_adjusted.py` on the revised screens:

  Tel Aviv  unadjusted  figure_1_unadjusted/results/univariate_cox_unadj_TLV351_overlap630.csv
            adj2        results/univariate_cox_adj2_age_sex_cv5_TLV351_overlap630.csv
  Oxford    unadjusted  oxford/univariate_cox_unadj_OXF_cv5(in).csv
            adj2        oxford/univariate_cox_adj2_OXF_cv5(in).csv

adj2 = age at onset + sex in BOTH cohorts, so the adjustment is the same on
each side. All four screens are restricted to the 630 shared proteins and
BH-corrected within them.

Differences from the original chart
-----------------------------------
  * y is -log10 FDR (within the 630), not -log10 raw P, to match the Figure 2
    volcanoes; one dashed line at FDR 0.05 replaces the per-cohort BH cut-offs.
  * HRs are per SD, cohort Tel Aviv 351, time from blood draw.

Kept from the original: a grey line per protein significant (FDR < 0.05) in
either model of that cohort; GSN, IGFBP2 and MEGF10 highlighted and labelled,
coloured by their unadjusted Tel Aviv direction; "Tel Aviv | Oxford" group
labels; 2.4 x 2.2 in.

Exposes `plot_slope_chart(ax)`.

Output:
    figure_2_adjusted/figures/slope_unadj_vs_adj2_630.{pdf,png}
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from statsmodels.stats.multitest import multipletests

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
REV = os.path.join(ROOT, "proteomics/revisions")
HERE = os.path.dirname(os.path.abspath(__file__))

TLV_UNADJ = os.path.join(REV, "figure_1_unadjusted/results",
                         "univariate_cox_unadj_TLV351_overlap630.csv")
TLV_ADJ = os.path.join(HERE, "results",
                       "univariate_cox_adj2_age_sex_cv5_TLV351_overlap630.csv")
OXF_UNADJ = os.path.join(REV, "oxford", "univariate_cox_unadj_OXF_cv5(in).csv")
OXF_ADJ = os.path.join(REV, "oxford", "univariate_cox_adj2_OXF_cv5(in).csv")
OVERLAP_TXT = os.path.join(REV, "data/new _data_for_revisions/oxford",
                           "overlap_630_proteins.txt")
OUT_DIR = os.path.join(HERE, "figures")
ARIAL_DIR = os.environ.get("ARIAL_DIR", "")  # optional Arial .ttf folder

RISK_COLOR = "#BC4D43"
PROTECTIVE_COLOR = "#2f7e85"
NONSIG_COLOR = "#BBBBBB"
REFLINE_COLOR = "0.4"
REFLINE_STYLE = "--"
REFLINE_WIDTH = 0.6
SPINE_WIDTH = 0.5

AXIS_LABEL_FONTSIZE = 5
TICK_FONTSIZE = 5
TITLE_FONTSIZE = 6
LABEL_FONTSIZE = 4

FDR_THRESHOLD = 0.05
REPLICATED = ["GSN", "IGFBP2", "MEGF10"]


def _screen(path):
    """One screen on the 630: protein -> HR_per_SD, q (BH within the 630)."""
    ov = {ln.strip() for ln in open(OVERLAP_TXT) if ln.strip()}
    d = pd.read_csv(path)
    d = d[d["protein"].isin(ov)].dropna(subset=["p"])
    d = d.drop_duplicates("protein").copy()
    d["q"] = multipletests(d["p"], method="fdr_bh")[1]
    return d.set_index("protein")[["HR_per_SD", "q"]]


def _place_labels(ax, label_entries, x_dot, x_text, forbidden_ys=None):
    """Right-hand labels, nudged apart and off the reference line."""
    if not label_entries:
        return
    label_entries = sorted(label_entries, key=lambda t: t[0])
    min_gap, line_pad = 0.30, 0.18
    orig_ys = [y for y, _, _ in label_entries]
    ys = list(orig_ys)
    for k in range(1, len(ys)):
        if ys[k] - ys[k - 1] < min_gap:
            ys[k] = ys[k - 1] + min_gap
    for zone_y in (forbidden_ys or []):
        for k in range(len(ys)):
            if abs(ys[k] - zone_y) < line_pad:
                ys[k] = (zone_y + line_pad if orig_ys[k] >= zone_y
                         else zone_y - line_pad)
        for k in range(1, len(ys)):
            if ys[k] - ys[k - 1] < min_gap:
                ys[k] = ys[k - 1] + min_gap
    for (orig_y, name, color), y in zip(label_entries, ys):
        ax.plot([x_dot, x_text - 0.01], [orig_y, y], color=color,
                linewidth=0.4, alpha=0.7, zorder=4, solid_capstyle="round")
        ax.text(x_text, y, name, fontsize=LABEL_FONTSIZE, color=color,
                va="center", ha="left", zorder=5, fontweight="bold")


def plot_slope_chart(ax):
    tu, ta = _screen(TLV_UNADJ), _screen(TLV_ADJ)
    ou, oa = _screen(OXF_UNADJ), _screen(OXF_ADJ)

    def neglog(q):
        return -np.log10(np.clip(q, 1e-300, None))

    def sig(d):
        return set(d.index[d["q"] < FDR_THRESHOLD])

    cohorts = [
        ("Tel Aviv", tu, ta, 0),
        ("Oxford", ou, oa, 2),
    ]
    # Direction colour from the unadjusted Tel Aviv HR, as in the original.
    def dir_color(p):
        return RISK_COLOR if tu.loc[p, "HR_per_SD"] >= 1 else PROTECTIVE_COLOR

    line = neglog(FDR_THRESHOLD)
    for name, u, a, x0 in cohorts:
        universe = sorted((sig(u) | sig(a)) & set(u.index) & set(a.index))
        background = [p for p in universe if p not in REPLICATED]
        for p in background:
            ys = [neglog(u.loc[p, "q"]), neglog(a.loc[p, "q"])]
            ax.plot([x0, x0 + 1], ys, color=NONSIG_COLOR, linewidth=0.5,
                    alpha=0.7, zorder=1)
            ax.scatter([x0, x0 + 1], ys, s=3, color=NONSIG_COLOR, alpha=0.7,
                       zorder=1)
        labels = []
        for p in REPLICATED:
            if p not in u.index or p not in a.index:
                continue
            ys = [neglog(u.loc[p, "q"]), neglog(a.loc[p, "q"])]
            c = dir_color(p)
            ax.plot([x0, x0 + 1], ys, color=c, linewidth=1.2, alpha=0.95,
                    zorder=3)
            ax.scatter([x0, x0 + 1], ys, s=7, color=c, zorder=4)
            labels.append((ys[1], p, c))
        _place_labels(ax, labels, x_dot=x0 + 1, x_text=x0 + 1.12,
                      forbidden_ys=[line])
        ax.hlines(line, x0 - 0.3, x0 + 1.3, colors=REFLINE_COLOR,
                  linestyles=REFLINE_STYLE, linewidth=REFLINE_WIDTH, zorder=0)
        ax.text(x0 + 0.5, 1.02, name, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=TITLE_FONTSIZE)
        print(f"{name}: unadj FDR<{FDR_THRESHOLD} {len(sig(u))} | adj2 "
              f"{len(sig(a))} | lines {len(universe)} "
              f"(lost {len(sig(u) - sig(a))}, gained {len(sig(a) - sig(u))})")
        for p in REPLICATED:
            print(f"  {p}: q {u.loc[p, 'q']:.2g} -> {a.loc[p, 'q']:.2g}")

    ax.axvline(1.5, color=REFLINE_COLOR, linestyle=REFLINE_STYLE,
               linewidth=REFLINE_WIDTH, zorder=0)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["Unadjusted", "Adjusted", "Unadjusted", "Adjusted"],
                       fontsize=TICK_FONTSIZE)
    ax.set_ylabel("−log10(FDR-adjusted P value)", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylim(bottom=0)
    ax.set_xlim(-0.3, 3.8)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, width=SPINE_WIDTH)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for f in ("arial.ttf", "arialbd.ttf"):
        path = os.path.join(ARIAL_DIR, f)
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
    })
    fig, ax = plt.subplots(figsize=(2.4, 2.2))
    plot_slope_chart(ax)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "slope_unadj_vs_adj2_630")
    fig.savefig(out + ".pdf", dpi=400, bbox_inches="tight")
    fig.savefig(out + ".png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}.{{pdf,png}}")


if __name__ == "__main__":
    main()
