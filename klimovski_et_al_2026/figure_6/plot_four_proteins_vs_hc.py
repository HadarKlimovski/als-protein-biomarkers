"""
UK Biobank plasma Olink: every diagnosis against healthy controls.
Four panels - GSN, IGFBP2, MEGF10, NEFL - in one row, Nature Medicine style.

Same geometry, colours and point treatment as the Figure 6a panel
(plot_four_proteins_ukbb.py). The one difference is the reference group:
here the brackets run from HC to each diagnosis, so the figure reads as
"does each disease differ from controls" rather than "is MND specific".

Statistics
----------
Welch's t-test, diagnosis versus HC, on the same per-sample NPX values that
panel a draws (Andrew_analysis/ukbb/disease_points.csv). Benjamini-Hochberg is
applied across the FOUR proteins within each contrast - a different family from
the nine-protein correction in case_control_de.xlsx, so the q values drawn here
do not match that workbook. The recomputed values are written next to the
figure as ukbb_four_proteins_vs_hc_q.csv.

UNADJUSTED: disease_points.csv carries no age or sex, and the AD, dementia and
Parkinson's groups are markedly older than the healthy control pool, so part of
every difference is age at draw.

No omnibus test is shown: every comparison is a diagnosis against HC.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "style", "nature_medicine.mplstyle")
DDIR = os.path.join(ROOT, "proteomics/revisions/Andrew_analysis/ukbb")
OUTDIR = os.path.join(ROOT, "proteomics/revisions/figure_6")

plt.style.use(STYLE)

GENES = ["GSN", "IGFBP2", "MEGF10", "NEFL"]

# x-axis order; HC is the reference every q value is measured against
ORDER = ["HC", "MND", "AD", "Dem", "PD"]
COMPARATORS = ["MND", "AD", "Dem", "PD"]

# label -> group name in disease_points.csv
GROUP_COL = {
    "MND": "MND",
    "HC": "HC",
    "AD": "Alzheimers",
    "Dem": "Dementia",
    "PD": "Parkinsons",
}
FULL_NAME = {"MND": "Motor neuron disease", "AD": "Alzheimer's disease",
             "Dem": "Dementia (all cause)", "PD": "Parkinson's disease"}

# light fill / dark outline, median and points take the dark shade - identical
# to the panel a palette so the two panels read as one figure
COLORS = {
    "MND": ("#A99BD5", "#654CB3"),
    "HC":  ("#CBCBCB", "#8C8C8C"),   # neutral grey - the reference group
    "AD":  ("#9AAFC3", "#1F4E79"),   # deep navy
    "Dem": ("#A8CDE3", "#3E8FC1"),   # azure
    "PD":  ("#C9E2F0", "#86BFDD"),   # sky
}

Q_SIG = 0.05

# data region shown on the shared axis; points beyond are clipped
Y_LIMS = (-5.0, 5.0)
# the axis runs above Y_LIMS to hold the bracket stack (data units)
Y_TOP = 8.0
BRACKET_BASE = 4.5
BRACKET_STEP = 0.72
TEXT_COLOR = "black"
STAT_FONTSIZE = 7

JITTER = 0.20
# at most this many dots per group; boxes and stats still use every sample
PLOT_CAP = 250
PT_SIZE = 2.5
PT_ALPHA = 0.50

RNG = np.random.default_rng(0)


def welch_vs_hc(pts):
    """Each diagnosis vs HC, Welch + BH over the four proteins per contrast."""
    frames = []
    for grp in COMPARATORS:
        rows = []
        for gene in GENES:
            d = pts[pts["gene"] == gene]
            a = d.loc[d["group"] == GROUP_COL[grp], "npx"].to_numpy()
            h = d.loc[d["group"] == "HC", "npx"].to_numpy()
            t, pval = stats.ttest_ind(a, h, equal_var=False)
            diff = a.mean() - h.mean()
            se = np.sqrt(a.var(ddof=1) / a.size + h.var(ddof=1) / h.size)
            hsd = h.std(ddof=1)
            rows.append({
                "Contrast": f"{grp} vs HC",
                "Diagnosis": FULL_NAME[grp],
                "Protein": gene,
                "n cases": a.size,
                "n HC": h.size,
                "Mean NPX (cases)": round(a.mean(), 4),
                "Mean NPX (HC)": round(h.mean(), 4),
                "Difference (cases - HC)": round(diff, 4),
                "SE": round(se, 4),
                "HC SD": round(hsd, 4),
                "Effect (HC SD)": round(diff / hsd, 4),
                "95% CI low (HC SD)": round((diff - 1.96 * se) / hsd, 4),
                "95% CI high (HC SD)": round((diff + 1.96 * se) / hsd, 4),
                "Direction in cases": "higher" if diff > 0 else "lower",
                "Welch t": round(t, 4),
                "P": pval,
            })
        f = pd.DataFrame(rows)
        f["q (BH over 4 proteins)"] = multipletests(f["P"], method="fdr_bh")[1]
        f["Significant (q < 0.05)"] = np.where(
            f["q (BH over 4 proteins)"] < 0.05, "yes", "no")
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def bracket_label(q):
    """FDR stars, the same convention as the tertile panel (plot_tertile_boxes.py)."""
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < Q_SIG:
        return "*"
    return "ns"


def main():
    pts = pd.read_csv(os.path.join(DDIR, "disease_points.csv"))

    qtab = welch_vs_hc(pts)
    qpath = os.path.join(OUTDIR, "ukbb_four_proteins_vs_hc_q.csv")
    qtab.to_csv(qpath, index=False)
    qlook = {(r["Protein"], r["Contrast"].split(" vs ")[0]):
             r["q (BH over 4 proteins)"] for _, r in qtab.iterrows()}

    print(qtab[["Contrast", "Protein", "Effect (HC SD)", "P",
                "q (BH over 4 proteins)"]].to_string(index=False))

    fig, axes = plt.subplots(1, len(GENES), figsize=(7.2, 2.6), sharey=True)

    g_lo, _ = Y_LIMS

    for ax, gene in zip(axes, GENES):
        sub = pts[pts["gene"] == gene]
        data = [sub.loc[sub["group"] == GROUP_COL[g], "npx"].values for g in ORDER]

        # every sample, jittered, in the light fill colour; rasterised to keep
        # the PDF small. The box sits on top but is left unfilled so the cloud
        # stays visible through it.
        for i, (g, vals) in enumerate(zip(ORDER, data)):
            shown = vals
            if shown.size > PLOT_CAP:
                shown = vals[RNG.choice(vals.size, PLOT_CAP, replace=False)]
            x = i + RNG.uniform(-JITTER, JITTER, size=shown.size)
            ax.scatter(x, shown, s=PT_SIZE, c=COLORS[g][0], alpha=PT_ALPHA,
                       linewidths=0, zorder=1, rasterized=True)

        bp = ax.boxplot(
            data,
            positions=np.arange(len(ORDER)),
            widths=0.62,
            patch_artist=True,
            showfliers=False,          # all points already drawn above
            zorder=3,
            medianprops=dict(linewidth=0.9),
            whiskerprops=dict(linewidth=0.6),
            capprops=dict(linewidth=0.6),
        )

        for i, g in enumerate(ORDER):
            dark = COLORS[g][1]
            bp["boxes"][i].set(facecolor="none", edgecolor=dark, linewidth=0.7,
                               zorder=3)
            bp["medians"][i].set(color=dark, zorder=4)
            for k in ("whiskers", "caps"):
                for art in bp[k][2 * i:2 * i + 2]:
                    art.set(color=dark, zorder=3)

        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(np.arange(len(ORDER)))
        ax.set_xticklabels(ORDER)
        ax.tick_params(axis="x", length=2, width=0.6)
        ax.tick_params(axis="both", labelsize=7)

        ax.set_ylim(g_lo, Y_TOP)
        ax.set_yticks(np.arange(-4, 9, 2))

        # significance brackets: HC to each diagnosis, shortest span lowest.
        # Every comparison is shown, significant or not.
        for j, comp in enumerate(COMPARATORS):
            q = qlook[(gene, comp)]
            y = BRACKET_BASE + j * BRACKET_STEP
            x0, x1 = ORDER.index("HC"), ORDER.index(comp)
            ax.plot([x0, x0, x1, x1], [y - 0.13, y, y, y - 0.13],
                    lw=0.5, color=TEXT_COLOR, solid_capstyle="butt", zorder=6)
            ax.text((x0 + x1) / 2.0, y + 0.06, bracket_label(q),
                    ha="center", va="bottom", fontsize=STAT_FONTSIZE,
                    color=TEXT_COLOR, zorder=6)

        # gene identity - not a panel title
        ax.text(0.5, 1.04, gene, transform=ax.transAxes, ha="center",
                va="bottom", fontsize=7, fontweight="bold")

    axes[0].set_ylabel("Plasma Olink level (NPX, normalised)", fontsize=7)
    for ax in axes[1:]:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", left=False, labelleft=False)

    fig.tight_layout(w_pad=1.4)
    # 2026-11-23: printed label as in panels b and c; the label above only
    # reserves the left margin so the panel layout does not shift
    axes[0].set_ylabel("Plasma Olink", fontsize=7)
    out = os.path.join(OUTDIR, "ukbb_four_proteins_vs_hc")
    # fixed 7.2 in canvas (no tight crop), matching panel a, so the two can be
    # assembled at 1:1 and every font prints at its nominal size
    fig.savefig(out + ".pdf", dpi=400)
    fig.savefig(out + ".png", dpi=400)
    plt.close(fig)
    print("wrote", out + ".pdf/.png")
    print("wrote", qpath)


if __name__ == "__main__":
    main()
