"""
UK Biobank MND cases against their own 1:5 age- and sex-matched controls, in
three time-before-diagnosis tertiles (FAR / MID / NEAR), four proteins.

Box values come from de_points.csv (one row per person). The label above each
pair - effect in control SD and FDR stars - comes from de_stats.csv, i.e. the
linear model adjusted for age and sex, not a test on the plotted boxes.

Cases are coloured by the protein's Tel Aviv survival direction
(risk = HR > 1, protective = HR < 1), controls are grey.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "style", "nature_medicine.mplstyle")
DDIR = os.path.join(ROOT, "proteomics/revisions/figure_6")

plt.style.use(STYLE)

# same order as panels a and b
GENES = ["GSN", "IGFBP2", "MEGF10", "NEFL"]
BINS = ["FAR", "MID", "NEAR"]

RISK = "#BC4D43"
PROTECTIVE = "#2f7e85"
# Tel Aviv adjusted Cox direction (figure_2_adjusted results)
CASE_COL = {"GSN": PROTECTIVE, "IGFBP2": RISK, "MEGF10": RISK, "NEFL": RISK}
CONTROL_COL = "#BBBBBB"   # non-significant grey of figs 1-2

BOX_W = 0.34
PAIR_OFFSET = 0.19
FONT = 7
PT_SIZE = 2.0
PT_ALPHA = 0.45
JITTER = 0.07


def stars(q):
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return "ns"


def main():
    pts = pd.read_csv(os.path.join(DDIR, "de_points.csv"))
    st = pd.read_csv(os.path.join(DDIR, "de_stats.csv")).set_index(["gene", "bin"])
    tb = pd.read_csv(os.path.join(DDIR, "time_bins.csv")).set_index("bin")

    rng = np.random.default_rng(0)
    # a little taller than panel b (7.2 x 1.95) to pay for the two-line
    # x ticks, so the plotting area comes out the same size as b
    fig, axes = plt.subplots(1, len(GENES), figsize=(7.2, 2.05))

    for ax, gene in zip(axes, GENES):
        g = pts[pts["gene"] == gene]
        tops = []
        for i, b in enumerate(BINS):
            for grp, dx, col in (("control", -PAIR_OFFSET, CONTROL_COL),
                                 ("case", PAIR_OFFSET, CASE_COL[gene])):
                v = g.loc[(g["bin"] == b) & (g["group"] == grp), "value"].to_numpy()
                tops.append(v.max())
                ax.scatter(i + dx + rng.uniform(-JITTER, JITTER, len(v)), v,
                           s=PT_SIZE, color=col, alpha=PT_ALPHA, linewidths=0,
                           zorder=1, rasterized=True)
                ax.boxplot(v, positions=[i + dx], widths=BOX_W, showfliers=False,
                           patch_artist=True, zorder=2,
                           boxprops=dict(facecolor="none", edgecolor=col, lw=0.8),
                           medianprops=dict(color=col, lw=1.2),
                           whiskerprops=dict(color=col, lw=0.8),
                           capprops=dict(color=col, lw=0.8))

        # labels sit above the highest point in the panel
        y0 = max(tops)
        span = y0 - ax.get_ylim()[0]
        for i, b in enumerate(BINS):
            s = st.loc[(gene, b)]
            yb = y0 + 0.06 * span
            ax.plot([i - PAIR_OFFSET, i + PAIR_OFFSET], [yb, yb], color="black", lw=0.6)
            ax.text(i, yb + 0.02 * span,
                    f"{s['beta_per_control_sd']:+.2f} SD\n{stars(s['fdr'])}",
                    ha="center", va="bottom", fontsize=FONT - 1, linespacing=1.1)
        ax.set_ylim(top=y0 + 0.30 * span)
        # whole-number ticks, as at the taller panel size
        ax.yaxis.set_major_locator(MultipleLocator(2))

        ax.set_xticks(range(len(BINS)))
        ax.set_xticklabels([f"{b.capitalize()}\n{tb.loc[b, 'median_years']:.1f} y"
                            for b in BINS])
        ax.set_xlim(-0.6, len(BINS) - 0.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="both", labelsize=FONT)
        ax.tick_params(axis="x", length=0)
        ax.text(0.5, 1.02, gene, transform=ax.transAxes, ha="center",
                va="bottom", fontsize=FONT, fontweight="bold")

    def patch(c):
        return Patch(facecolor="none", edgecolor=c, lw=0.8)

    handles = [patch(CONTROL_COL), (patch(PROTECTIVE), patch(RISK))]
    # legend on the x-label line, bottom right: at this height there is no
    # empty space left under the NEFL boxes
    fig.legend(handles, ["HC", "Pre-diagnosis MND"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
               loc="lower right", bbox_to_anchor=(1.0, 0.0), ncol=2,
               fontsize=FONT - 1, frameon=False, borderaxespad=0.1,
               handlelength=1.6, columnspacing=1.2).set_in_layout(False)

    # two-line placeholder: reserves the same left margin as panel b, so the
    # axes of b and c line up; the printed label is set after tight_layout
    axes[0].set_ylabel("Plasma Olink level\n(NPX, normalised)", fontsize=FONT)
    # kept out of tight_layout, which otherwise reserves its height a second
    # time on top of rect and leaves a blank band under the tick labels
    fig.supxlabel("Median years before diagnosis", fontsize=FONT,
                  y=0.02).set_in_layout(False)

    fig.tight_layout(w_pad=1.4, rect=(0, 0.06, 1, 1))
    axes[0].set_ylabel("Plasma Olink", fontsize=FONT)
    out = os.path.join(DDIR, "ukbb_four_proteins_tertile_boxes")
    # fixed 7.2 in canvas (no tight crop) so Figure 6 is assembled at 1:1
    # and every font prints at its nominal size
    fig.savefig(out + ".pdf", dpi=400)
    fig.savefig(out + ".png", dpi=400)
    plt.close(fig)
    print("wrote", out + ".pdf/.png")


if __name__ == "__main__":
    main()
