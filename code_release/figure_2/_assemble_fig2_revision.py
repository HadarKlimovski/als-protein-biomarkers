"""Assemble revised Figure 2 — three panels, volcanoes on top, slope below.

  a  Tel Aviv volcano, age + sex adjusted   volcano_fig2_adjusted.py
  b  Oxford volcano, age + sex adjusted     volcano_fig2_adjusted.py
  c  Tel Aviv / Oxford / pooled HR forest   pooled_hr_forest_tlv_oxford.py
  d  unadjusted -> adjusted slope chart     slope_unadj_vs_adj2_630.py

Each panel is drawn by its own plot function straight into this figure (NOT
imshow-of-PNGs), so all text stays vector and at face-value size in the PDF.
The two volcanoes keep the 2.4 x 2.2 in cells they were designed at; the
pooled forest (c) and the slope chart (d) share the row beneath them.

Font: Arial registered from the `nova` conda env (the cluster has no system
Arial), as in Figure 1.

Output:
    figure_2_adjusted/figures/fig2_revision.{pdf,png}
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, gridspec

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from volcano_fig2_adjusted import (plot_volcano_tlv_adj2,
                                   plot_volcano_oxford_adj2)
from slope_unadj_vs_adj2_630 import plot_slope_chart
from pooled_hr_forest_tlv_oxford import plot_pooled_forest

ARIAL_DIR = os.environ.get("ARIAL_DIR", "")  # optional Arial .ttf folder
STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "style", "nature_medicine.mplstyle")
OUT_DIR = os.path.join(HERE, "figures")

FIGSIZE = (4.8, 4.4)  # two 2.4 x 2.2 in volcanoes over a full-width slope
PANEL_LETTER_SIZE = 6


def main():
    for f in ("arial.ttf", "arialbd.ttf"):
        path = os.path.join(ARIAL_DIR, f)
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
    plt.style.use(STYLE)   # as in the Figure 1 assembler
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 400,
    })

    fig = plt.figure(figsize=FIGSIZE)
    gs = gridspec.GridSpec(
        2, 2, figure=fig, wspace=0.45, hspace=0.50,
        left=0.10, right=0.98, top=0.94, bottom=0.08,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    plot_volcano_tlv_adj2(ax_a)

    ax_b_hi, _ = plot_volcano_oxford_adj2(fig, gs[0, 1])

    bottom = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs[1, :], width_ratios=[1.0, 1.45], wspace=0.55)
    ax_c = fig.add_subplot(bottom[0, 0])
    plot_pooled_forest(ax_c, fs=5)
    ax_d = fig.add_subplot(bottom[0, 1])
    plot_slope_chart(ax_d)

    # Letters in figure coordinates, one height per row: panel b's top axis
    # is only the short upper part of the broken axis.
    for letter, ax, row_ax in [("a", ax_a, ax_a), ("b", ax_b_hi, ax_a),
                               ("c", ax_c, ax_c), ("d", ax_d, ax_c)]:
        fig.text(ax.get_position().x0 - 0.09, row_ax.get_position().y1 + 0.035,
                 letter, fontsize=PANEL_LETTER_SIZE, fontweight="bold",
                 va="top", ha="left")

    out = os.path.join(OUT_DIR, "fig2_revision")
    fig.savefig(out + ".pdf", dpi=400, bbox_inches="tight")
    fig.savefig(out + ".png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}.{{pdf,png}}")


if __name__ == "__main__":
    main()
