"""Assemble revised Figure 1 — four panels, 2 x 2.

  a  Tel Aviv volcano                    volcano_tlv_revision.py
  b  Oxford volcano (broken axis)        ../oxford/volcano_oxford_overlap630.py
  c  Tel Aviv vs Oxford, 20 sig in both  hr_correlation_tlv_oxford.py
  d  Tel Aviv vs Oxford, all 630         hr_correlation_tlv_oxford.py

Each panel is drawn by its own plot function straight into this figure (NOT
imshow-of-PNGs), so all text stays vector and at face-value size in the PDF.
Every cell is 2.4 x 2.2 in, the size each panel was designed at, so the
hand-placed labels in panel c keep their positions.

Font: the cluster has no system Arial, so the standalone panels fall back to
DejaVu Sans. Arial is registered here from the `nova` conda env's font files,
so the assembled figure is in real Arial.

Output:
    figure_1_unadjusted/figures/fig1_revision.{pdf,png}
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, gridspec

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
HERE = os.path.dirname(os.path.abspath(__file__))
OXF_DIR = HERE  # volcano_oxford_overlap630.py sits next to this file in the release
for d in (HERE, OXF_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

from volcano_tlv_revision import plot_volcano_tlv_revision
from volcano_oxford_overlap630 import plot_volcano_oxford
from hr_correlation_tlv_oxford import (plot_hr_correlation_20,
                                       plot_hr_correlation_630)

STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "style", "nature_medicine.mplstyle")
ARIAL_DIR = os.environ.get("ARIAL_DIR", "")  # optional Arial .ttf folder
OUT_DIR = os.path.join(HERE, "figures")

FIGSIZE = (4.8, 4.4)  # 2 x 2 cells of 2.4 x 2.2 in
PANEL_LETTER_SIZE = 6


def main():
    for f in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
        path = os.path.join(ARIAL_DIR, f)
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
    plt.style.use(STYLE)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 400,
    })
    print("font:", font_manager.findfont("Arial"))

    fig = plt.figure(figsize=FIGSIZE)
    gs = gridspec.GridSpec(
        2, 2, figure=fig, wspace=0.45, hspace=0.50,
        left=0.10, right=0.98, top=0.94, bottom=0.08,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    plot_volcano_tlv_revision(ax_a)

    ax_b_hi, _ = plot_volcano_oxford(fig, gs[0, 1])

    ax_c = fig.add_subplot(gs[1, 0])
    plot_hr_correlation_20(ax_c)

    ax_d = fig.add_subplot(gs[1, 1])
    plot_hr_correlation_630(ax_d)

    # Letters in figure coordinates, one height per row: panel b's top axis is
    # only the short upper part of the broken axis, so anchoring to its axes
    # would put "b" lower than "a".
    for letter, ax, row_ax in [("a", ax_a, ax_a), ("b", ax_b_hi, ax_a),
                               ("c", ax_c, ax_c), ("d", ax_d, ax_c)]:
        fig.text(ax.get_position().x0 - 0.09, row_ax.get_position().y1 + 0.035,
                 letter, fontsize=PANEL_LETTER_SIZE, fontweight="bold",
                 va="top", ha="left")

    out = os.path.join(OUT_DIR, "fig1_revision")
    fig.savefig(out + ".pdf", dpi=400, bbox_inches="tight")
    fig.savefig(out + ".png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}.{{pdf,png}}")


if __name__ == "__main__":
    main()
