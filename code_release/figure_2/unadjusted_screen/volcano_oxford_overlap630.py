"""Oxford UNADJUSTED Cox volcano on the 630-protein shared panel, with NEFL.

The revision counterpart of `figures/figure_1/volcano_oxford.py`, and the
companion to `figure_1_unadjusted/volcano_tlv_revision.py`: same 630 proteins,
same BH family on both sides, same labelling rule, same colours - only the
cohort on the axes changes.

NEFL
----
NEFL is not measured in Tel Aviv at all: it is not in the published 1218-protein
panel and is not even a column in `tel_aviv_cohort_351.csv`. So it cannot be in
the 630 and cannot be part of the replication comparison. It is added exactly as
the published panel adds it - appended AFTER the BH correction, carrying its own
q from Oxford's full 4051-protein screen (FDR 2.35e-23, -log10 = 22.6). The 630
proteins' q-values are untouched by its presence.

Broken y-axis
-------------
NEFL sits 13 units above TNFRSF12A, the next strongest protein. A single linear
axis would push the entire shared panel into the bottom third, so the axis is
broken, as in the published figure: a low block covering the 630 and a short
high block holding NEFL alone. The Tel Aviv panel keeps a plain (0, 6) axis -
the two panels deliberately do NOT share a y-range.

Labelling rule, unchanged from the Tel Aviv panel: a protein is labelled only
if it passes FDR < 0.05 in BOTH cohorts AND agrees in direction. Significant in
both but pointing opposite ways is a contradiction, not a replication - PTK7 is
the one such case and is excluded. NEFL is labelled in bold, as the published
panel does, since it is an addition rather than a replicated protein.

Axes
----
x is Oxford's log2 hazard ratio per within-cohort SD, on the SAME (-1.2, 1.2)
range as the Tel Aviv panel so the two can be read against each other. The
range is set by NEFL at 1.15; the 630 themselves only reach 0.68 (TNFRSF12A).
Both cohorts z-score within themselves, so the x-axes are the same standardised
scale - but NOT the same absolute scale, since Oxford is Olink NPX and Tel Aviv
is DIA-MS log2.

Exposes `plot_volcano_oxford(fig, subplot_spec)` for the figure assembler,
matching the published panel's signature: it carves the given GridSpec cell
into a nested 2-row layout for the broken-axis effect.

Input:
    oxford/results/univariate_cox_unadj_OXF_overlap630.csv
    oxford/univariate_cox_unadj_OXF_cv5(in).csv          (for the NEFL row)
    figure_1_unadjusted/results/univariate_cox_unadj_TLV351_overlap630.csv

Output:
    figure_1_unadjusted/figures/volcano_oxford_overlap630.{pdf,png}
    (alongside the Tel Aviv panel, so the pair sits in one folder)

Run:
    python volcano_oxford_overlap630.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import gridspec as _gridspec
import seaborn as sns

from statsmodels.stats.multitest import multipletests

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
HERE = os.path.dirname(os.path.abspath(__file__))

OXF_CSV = os.path.join(HERE, "results",
                       "univariate_cox_unadj_OXF_overlap630.csv")
OXF_FULL_CSV = os.path.join(HERE, "univariate_cox_unadj_OXF_cv5(in).csv")
TLV_CSV = os.path.join(ROOT, "proteomics/revisions/figure_1_unadjusted",
                       "results", "univariate_cox_unadj_TLV351_overlap630.csv")
OVERLAP_TXT = os.path.join(
    ROOT, "proteomics/revisions/data/new _data_for_revisions/oxford",
    "overlap_630_proteins.txt")
OUT_DIR = os.path.join(ROOT, "proteomics/revisions/figure_1_unadjusted", "figures")

# Added to the panel after the BH correction, on its own q. Bold-labelled.
EXTRA = "NEFL"

RISK_COLOR = "#BC4D43"
PROTECTIVE_COLOR = "#2f7e85"
NONSIG_COLOR = "#BBBBBB"
REFLINE_COLOR = "0.4"
REFLINE_STYLE = "--"
REFLINE_WIDTH = 0.6
SPINE_WIDTH = 0.5

FDR_THRESHOLD = 0.05
# Shared with the Tel Aviv panel so the two x-axes are identical. 1.15 is
# NEFL's log2 hazard ratio per SD - the widest point on either panel - padded
# so its marker and label do not sit on the frame.
XLIM = (-1.2, 1.2)
Y_LOW = (0, 10)      # the 630 shared proteins; TNFRSF12A tops out at 9.2
Y_HIGH = (22, 24)    # NEFL alone, at 22.6
AXIS_LABEL_FONTSIZE = 5
TICK_FONTSIZE = 5
TITLE_FONTSIZE = 6
LABEL_FONTSIZE = 4

# Lower-axis label positions: protein -> (text x, text y, ha, leader).
LABEL_POS_LO = {
    # isolated risk dots, labelled in place
    "TNFRSF12A": (0.71, 9.14, "left", False),
    "IGFBP2":    (0.568, 6.45, "center", False),
    "ITIH3":     (0.50, 4.83, "right", False),
    # risk cluster, right column (top to bottom by dot height); starts at
    # 5.70 so the lowest label (APOF) clears the FDR line at 1.30
    "LRG1":      (0.78, 5.70, "left", True),
    "LTBP2":     (0.78, 5.18, "left", True),
    "EFNA1":     (0.78, 4.66, "left", True),
    "PTX3":      (0.78, 4.14, "left", True),
    "FGL1":      (0.78, 3.62, "left", True),
    "SUSD5":     (0.78, 3.10, "left", True),
    "CD14":      (0.78, 2.58, "left", True),
    "REG1A":     (0.78, 2.06, "left", True),
    "APOF":      (0.78, 1.54, "left", True),
    # low risk dots, left column above the volcano arm
    "EPHB4":     (0.24, 3.00, "right", True),
    "VSIG4":     (0.24, 2.40, "right", True),
    "VCAN":      (0.24, 1.80, "right", True),
    # protective, column left of the dots
    "GSN":       (-0.50, 3.20, "right", True),
    "GHR":       (-0.50, 2.60, "right", True),
    "APOL1":     (-0.50, 2.00, "right", True),
    "KIT":       (-0.50, 1.40, "right", True),
}
# Upper-axis (NEFL) label: left of its dot so the text does not cover it.
LABEL_POS_HI = {
    "NEFL":      (1.10, 22.60, "right", False),
}


def _tel_aviv():
    """Tel Aviv unadjusted Cox results on the 630, for the replication flag."""
    tlv = pd.read_csv(TLV_CSV)[["protein", "HR_per_SD", "p", "FDR_overlap630"]]
    tlv = tlv.dropna(subset=["p", "HR_per_SD"])
    tlv["log2HR_tlv"] = np.log2(tlv["HR_per_SD"].astype(float))
    return tlv.rename(columns={"protein": "Protein",
                               "p": "p_tlv",
                               "FDR_overlap630": "FDR_tlv"})


def _load():
    ov = {ln.strip() for ln in open(OVERLAP_TXT) if ln.strip()}
    df = pd.read_csv(OXF_CSV).rename(columns={"protein": "Protein",
                                              "HR_per_SD": "hazard_ratio"})
    df = df[df["Protein"].isin(ov)].drop_duplicates("Protein")
    df = df.dropna(subset=["p", "hazard_ratio"]).reset_index(drop=True)
    # Recomputed here rather than trusted from the file so this panel still
    # holds if the shared panel is ever redefined upstream.
    df["FDR_overlap"] = multipletests(df["p"], method="fdr_bh")[1]

    # NEFL is appended AFTER the correction, on its own 4051-wide q, so the 630
    # proteins' q-values are unaffected by its presence. Same as the published
    # panel does.
    full = pd.read_csv(OXF_FULL_CSV).rename(
        columns={"protein": "Protein", "HR_per_SD": "hazard_ratio"})
    extra = full[full["Protein"] == EXTRA].copy()
    if len(extra) and EXTRA not in set(df["Protein"]):
        extra["FDR_overlap"] = extra["FDR"].values
        df = pd.concat([df, extra], ignore_index=True)

    df["log2HR"] = np.log2(df["hazard_ratio"].astype(float))
    df["neglog10FDR"] = -np.log10(
        df["FDR_overlap"].astype(float).clip(lower=1e-300))

    df = df.merge(_tel_aviv(), on="Protein", how="left")
    df["sig_oxford"] = df["FDR_overlap"] < FDR_THRESHOLD
    df["sig_tlv"] = df["FDR_tlv"] < FDR_THRESHOLD
    df["sig_both"] = df["sig_oxford"] & df["sig_tlv"].fillna(False)
    # Direction agreement is checked, not assumed - see the module docstring.
    df["concordant"] = np.sign(df["log2HR"]) == np.sign(df["log2HR_tlv"])
    df["replicated"] = df["sig_both"] & df["concordant"]
    return df


def plot_volcano_oxford(fig, subplot_spec):
    df = _load()
    sig_line = -np.log10(FDR_THRESHOLD)
    is_sig = df["FDR_overlap"] < FDR_THRESHOLD
    # NEFL is labelled although it is not a replicated protein - it is not
    # measurable in Tel Aviv, so it can never satisfy the replication rule.
    is_labeled = df["replicated"] | (df["Protein"] == EXTRA)

    df_nonsig   = df[~is_sig & ~is_labeled]
    df_red      = df[is_sig & (df["hazard_ratio"] > 1) & ~is_labeled]
    df_blue     = df[is_sig & (df["hazard_ratio"] < 1) & ~is_labeled]
    df_lab_red  = df[is_labeled & (df["hazard_ratio"] > 1)]
    df_lab_blue = df[is_labeled & (df["hazard_ratio"] < 1)]

    inner = _gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=subplot_spec,
        height_ratios=[1, 3], hspace=0.08,
    )
    ax_hi = fig.add_subplot(inner[0])
    ax_lo = fig.add_subplot(inner[1], sharex=ax_hi)

    for ax in (ax_hi, ax_lo):
        ax.scatter(df_nonsig["log2HR"], df_nonsig["neglog10FDR"],
                   color=NONSIG_COLOR, alpha=0.5, edgecolors="none", s=7,
                   zorder=2)
        ax.scatter(df_red["log2HR"], df_red["neglog10FDR"],
                   color=RISK_COLOR, alpha=0.5, edgecolors="none", s=7,
                   zorder=3)
        ax.scatter(df_blue["log2HR"], df_blue["neglog10FDR"],
                   color=PROTECTIVE_COLOR, alpha=0.5, edgecolors="none", s=7,
                   zorder=3)
        ax.scatter(df_lab_red["log2HR"], df_lab_red["neglog10FDR"],
                   color=RISK_COLOR, alpha=1.0, edgecolors="none", s=7,
                   zorder=4)
        ax.scatter(df_lab_blue["log2HR"], df_lab_blue["neglog10FDR"],
                   color=PROTECTIVE_COLOR, alpha=1.0, edgecolors="none", s=7,
                   zorder=4)
        ax.set_xlim(*XLIM)

    ax_lo.axhline(sig_line, color=REFLINE_COLOR, linestyle=REFLINE_STYLE,
                  linewidth=REFLINE_WIDTH, zorder=1)

    ax_hi.set_ylim(*Y_HIGH)
    ax_lo.set_ylim(*Y_LOW)

    ax_hi.spines["bottom"].set_visible(False)
    ax_hi.spines["top"].set_visible(False)
    ax_hi.spines["right"].set_visible(False)
    ax_lo.spines["top"].set_visible(False)
    ax_lo.spines["right"].set_visible(False)
    ax_hi.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    df_labels = df[is_labeled].copy()
    # Lower axis: every label placed by hand. adjust_text piled the risk
    # cluster (many proteins tied at FDR 2.67 / 2.73 around log2HR 0.37-0.42)
    # into overlapping text. Crowded labels go into columns with leader lines,
    # ordered by their dots' height so leaders do not cross; isolated dots are
    # labelled in place. NEFL (upper axis) sits just left of its dot.
    for _, row in df_labels.iterrows():
        y_val = float(row["neglog10FDR"])
        x_val = float(row["log2HR"])
        name = str(row["Protein"])
        fw = "bold" if name == EXTRA else "normal"
        if Y_LOW[0] <= y_val <= Y_LOW[1]:
            if name not in LABEL_POS_LO:
                print(f"WARNING: no hand position for {name}; placed at dot")
            tx, ty, ha, leader = LABEL_POS_LO.get(
                name, (x_val, y_val, "left", False))
            ax_lo.annotate(
                name, xy=(x_val, y_val), xytext=(tx, ty),
                fontsize=LABEL_FONTSIZE, fontweight=fw, color="black",
                ha=ha, va="center", zorder=4,
                arrowprops=(dict(arrowstyle="-", color="0.55", lw=0.4,
                                 shrinkA=1.5, shrinkB=2.5)
                            if leader else None),
            )
        elif Y_HIGH[0] <= y_val <= Y_HIGH[1]:
            tx, ty, ha, _ = LABEL_POS_HI.get(name, (x_val, y_val, "left", False))
            ax_hi.text(tx, ty, name, fontsize=LABEL_FONTSIZE, fontweight=fw,
                       color="black", ha=ha, va="center", zorder=4)

    ax_hi.set_title("Oxford", fontsize=TITLE_FONTSIZE)
    ax_lo.set_xlabel("log2(Hazard Ratio per SD)",
                     fontsize=AXIS_LABEL_FONTSIZE)

    ax_lo.set_xticks(np.arange(-1.0, 1.01, 0.5))
    ax_hi.set_yticks(list(Y_HIGH))
    ax_lo.set_yticks(np.arange(Y_LOW[0], Y_LOW[1] + 1, 2))
    for ax in (ax_hi, ax_lo):
        ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, width=SPINE_WIDTH)
        for spine in ax.spines.values():
            spine.set_linewidth(SPINE_WIDTH)

    # Shared y-label centred on the panel, across the break. Neither axis owns
    # it, so it is placed in figure coordinates - which means it has to clear
    # the tick labels by measurement, not by a guessed offset. The ticks must
    # already be set and the canvas drawn for their extents to be real.
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    x_ticks_left = min(
        inv.transform((ax.yaxis.get_tightbbox(fig.canvas.get_renderer()).x0,
                       0))[0]
        for ax in (ax_hi, ax_lo))
    bbox_hi = ax_hi.get_position()
    bbox_lo = ax_lo.get_position()
    y_mid = 0.5 * (bbox_hi.y1 + bbox_lo.y0)
    fig.text(x_ticks_left - 0.02, y_mid, "−log10(FDR-adjusted P value)",
             va="center", ha="center", rotation="vertical",
             fontsize=AXIS_LABEL_FONTSIZE)

    # Re-assert hidden spines after layout
    ax_hi.spines["bottom"].set_visible(False)
    ax_hi.spines["top"].set_visible(False)
    ax_hi.spines["right"].set_visible(False)
    ax_lo.spines["top"].set_visible(False)
    ax_lo.spines["right"].set_visible(False)

    # Break marks + x=0 dashed reference carried across the broken-axis gap
    fig.canvas.draw()
    spine_lw = ax_lo.spines["left"].get_linewidth()
    x_spine = ax_lo.get_position().x0
    y_bot_hi = ax_hi.get_position().y0
    y_top_lo = ax_lo.get_position().y1
    dx, dy = 0.006, 0.006
    for ycenter in (y_bot_hi, y_top_lo):
        mark = Line2D([x_spine - dx, x_spine + dx],
                      [ycenter - dy, ycenter + dy],
                      transform=fig.transFigure, color="k",
                      linewidth=spine_lw, clip_on=False)
        fig.add_artist(mark)

    ax_lo.axvline(0, color=REFLINE_COLOR, linestyle=REFLINE_STYLE,
                  linewidth=REFLINE_WIDTH, zorder=1)
    ax_hi.axvline(0, color=REFLINE_COLOR, linestyle=REFLINE_STYLE,
                  linewidth=REFLINE_WIDTH, zorder=1)
    x_zero_fig = ax_lo.transData.transform((0, 0))[0]
    x_zero_fig = fig.transFigure.inverted().transform((x_zero_fig, 0))[0]
    gap = Line2D([x_zero_fig, x_zero_fig], [y_top_lo, y_bot_hi],
                 transform=fig.transFigure, color=REFLINE_COLOR,
                 linestyle=REFLINE_STYLE, linewidth=REFLINE_WIDTH,
                 clip_on=False, zorder=1)
    fig.add_artist(gap)

    n_panel = int((df["Protein"] != EXTRA).sum())
    nefl = df[df["Protein"] == EXTRA]
    print(f"{n_panel} shared proteins plotted, plus {EXTRA}")
    if len(nefl):
        r = nefl.iloc[0]
        print(f"  {EXTRA}: log2HR {r.log2HR:.2f}, own-q {r.FDR_overlap:.3g}, "
              f"-log10 {r.neglog10FDR:.1f} (above the break)")
    print(f"Oxford FDR<{FDR_THRESHOLD}: {int(df['sig_oxford'].sum())} | "
          f"Tel Aviv FDR<{FDR_THRESHOLD}: {int(df['sig_tlv'].sum())} | "
          f"BOTH: {int(df['sig_both'].sum())}")
    print(f"labelled (significant in both AND concordant): "
          f"{int(df['replicated'].sum())}")
    print("  " + ", ".join(
        df.loc[df["replicated"]].sort_values("FDR_overlap")["Protein"]))
    disc = df.loc[df["sig_both"] & ~df["concordant"], "Protein"]
    print("EXCLUDED, significant in both but direction-discordant: "
          + (", ".join(disc) if len(disc) else "none"))
    return ax_hi, ax_lo


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.rcParams.update({
        "font.family": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 400,
    })
    fig = plt.figure(figsize=(2.4, 2.2))
    gs = _gridspec.GridSpec(1, 1, figure=fig)
    plot_volcano_oxford(fig, gs[0])
    out = os.path.join(OUT_DIR, "volcano_oxford_overlap630")
    fig.savefig(out + ".png", bbox_inches="tight", dpi=400)
    fig.savefig(out + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved: {out}.{{png,pdf}}")


if __name__ == "__main__":
    main()
