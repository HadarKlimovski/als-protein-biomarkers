"""Figure 2 (revision) — adjusted univariate Cox volcanoes, Tel Aviv and Oxford.

The adjusted counterpart of Figure 1's volcano pair
(`figure_1_unadjusted/volcano_tlv_revision.py`,
`oxford/volcano_oxford_overlap630.py`): same 630 shared proteins, same per-SD
scaling, same BH-FDR family, same axes and encoding - only the models differ.

  Both cohorts adj2: age at onset + sex, so the adjustment is identical.
  Tel Aviv  `cox_univariate_adj2_age_sex.py`, n = 351, 320 deaths.
  Oxford    `univariate_cox_adj2_OXF_cv5(in)`, n = 377, 256 deaths.
  (adj5 is not used in either cohort; in Oxford missing covariates cut it to
  n = 235.)

Encoding (as Figure 1)
----------------------
  x  log2 hazard ratio per SD; y  -log10 BH-FDR within the 630.
  * proteins with FDR < 0.05 in that cohort: coloured by direction, alpha 0.5
  * significant in BOTH cohorts and concordant in direction (GSN, IGFBP2,
    MEGF10): full opacity and labelled - the only labels
  * everything else grey
  * Oxford only: NEFL (not measured in Tel Aviv) above a broken y-axis, on its
    own 4051-wide q, appended after the 630 are corrected.

Exposes `plot_volcano_tlv_adj2(ax)` and `plot_volcano_oxford_adj2(fig, spec)`.

Output:
    figure_2_adjusted/figures/volcano_tlv_adj2_630.{pdf,png}
    figure_2_adjusted/figures/volcano_oxford_adj2_630.{pdf,png}
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, gridspec
from matplotlib.lines import Line2D
from statsmodels.stats.multitest import multipletests

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
REV = os.path.join(ROOT, "proteomics/revisions")
HERE = os.path.dirname(os.path.abspath(__file__))

TLV_CSV = os.path.join(HERE, "results",
                       "univariate_cox_adj2_age_sex_cv5_TLV351_overlap630.csv")
OXF_CSV = os.path.join(REV, "oxford", "univariate_cox_adj2_OXF_cv5(in).csv")
OVERLAP_TXT = os.path.join(REV, "data/new _data_for_revisions/oxford",
                           "overlap_630_proteins.txt")
OUT_DIR = os.path.join(HERE, "figures")
ARIAL_DIR = os.environ.get("ARIAL_DIR", "")  # optional Arial .ttf folder

EXTRA = "NEFL"

RISK_COLOR = "#BC4D43"
PROTECTIVE_COLOR = "#2f7e85"
NONSIG_COLOR = "#BBBBBB"
REFLINE_COLOR = "0.4"
REFLINE_STYLE = "--"
REFLINE_WIDTH = 0.6
SPINE_WIDTH = 0.5

FDR_THRESHOLD = 0.05
# Shared by both panels; NEFL (log2HR 1.11 per SD in Oxford) is the widest.
XLIM = (-1.2, 1.2)
TLV_YLIM = (0, 5)        # PEBP4 tops Tel Aviv adj2 at 4.41
OXF_Y_LOW = (0, 8)       # TNFRSF12A tops the 630 at 7.17
OXF_Y_HIGH = (19, 20)    # NEFL alone, at 19.4
AXIS_LABEL_FONTSIZE = 5
TICK_FONTSIZE = 5
TITLE_FONTSIZE = 6
LABEL_FONTSIZE = 4

# Hand-placed labels: protein -> (text x, text y, ha, leader).
TLV_LABEL_POS = {
    "MEGF10": (0.40, 2.38, "left", False),
    "IGFBP2": (0.55, 1.60, "left", True),
    "GSN":    (-0.41, 2.85, "right", False),
}
OXF_LABEL_POS = {
    "GSN":    (-0.49, 4.32, "right", False),
    "MEGF10": (0.36, 3.10, "center", False),
    "IGFBP2": (0.70, 2.39, "left", True),
}
OXF_LABEL_POS_HI = {
    "NEFL":   (1.05, 19.44, "right", False),
}


def _overlap():
    return {ln.strip() for ln in open(OVERLAP_TXT) if ln.strip()}


def _tlv():
    df = pd.read_csv(TLV_CSV)
    df = df[df["protein"].isin(_overlap())].dropna(subset=["p", "HR_per_SD"])
    df = df.drop_duplicates("protein").reset_index(drop=True)
    df["q"] = multipletests(df["p"], method="fdr_bh")[1]
    return df[["protein", "HR_per_SD", "p", "q"]]


def _oxf(with_extra=True):
    full = pd.read_csv(OXF_CSV)
    df = full[full["protein"].isin(_overlap())].dropna(subset=["p", "HR_per_SD"])
    df = df.drop_duplicates("protein").reset_index(drop=True)
    df["q"] = multipletests(df["p"], method="fdr_bh")[1]
    df = df[["protein", "HR_per_SD", "p", "q"]]
    if with_extra and EXTRA not in set(df["protein"]):
        # Appended after the correction, on its own 4051-wide q.
        extra = full.loc[full["protein"] == EXTRA,
                         ["protein", "HR_per_SD", "p", "FDR"]]
        df = pd.concat([df, extra.rename(columns={"FDR": "q"})],
                       ignore_index=True)
    return df


def _annotate(this, other):
    """Add plot columns and the replication flag (sig in both + concordant)."""
    this = this.copy()
    this["log2HR"] = np.log2(this["HR_per_SD"].astype(float))
    this["neglog10FDR"] = -np.log10(this["q"].astype(float).clip(lower=1e-300))
    o = other.rename(columns={"HR_per_SD": "HR_other", "q": "q_other"})
    this = this.merge(o[["protein", "HR_other", "q_other"]], on="protein",
                      how="left")
    this["sig"] = this["q"] < FDR_THRESHOLD
    this["sig_both"] = this["sig"] & (this["q_other"] < FDR_THRESHOLD)
    this["concordant"] = (np.sign(np.log(this["HR_per_SD"]))
                          == np.sign(np.log(this["HR_other"])))
    this["replicated"] = this["sig_both"] & this["concordant"]
    return this


def _scatter(ax, df, is_labeled):
    is_sig = df["sig"]
    groups = [
        (df[~is_sig & ~is_labeled], NONSIG_COLOR, 0.5, 2),
        (df[is_sig & (df["HR_per_SD"] > 1) & ~is_labeled], RISK_COLOR, 0.5, 3),
        (df[is_sig & (df["HR_per_SD"] < 1) & ~is_labeled], PROTECTIVE_COLOR,
         0.5, 3),
        (df[is_labeled & (df["HR_per_SD"] > 1)], RISK_COLOR, 1.0, 4),
        (df[is_labeled & (df["HR_per_SD"] < 1)], PROTECTIVE_COLOR, 1.0, 4),
    ]
    for d, color, alpha, z in groups:
        ax.scatter(d["log2HR"], d["neglog10FDR"], color=color, alpha=alpha,
                   edgecolors="none", s=7, zorder=z)


def _label(ax, df, positions):
    for _, row in df.iterrows():
        name = str(row["protein"])
        x0, y0 = float(row["log2HR"]), float(row["neglog10FDR"])
        if name not in positions:
            print(f"WARNING: no hand position for {name}; placed at dot")
        tx, ty, ha, leader = positions.get(name, (x0, y0, "left", False))
        ax.annotate(
            name, xy=(x0, y0), xytext=(tx, ty), fontsize=LABEL_FONTSIZE,
            fontweight="bold" if name == EXTRA else "normal", color="black",
            ha=ha, va="center", zorder=5,
            arrowprops=(dict(arrowstyle="-", color="0.55", lw=0.4,
                             shrinkA=1.5, shrinkB=2.5) if leader else None),
        )


def _style(ax):
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, width=SPINE_WIDTH)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)


def _report(name, df):
    rep = df.loc[df["replicated"]].sort_values("q")["protein"]
    disc = df.loc[df["sig_both"] & ~df["concordant"], "protein"]
    n630 = int((df["protein"] != EXTRA).sum())
    print(f"{name}: {n630} shared proteins | FDR<{FDR_THRESHOLD}: "
          f"{int(df.loc[df['protein'] != EXTRA, 'sig'].sum())} | "
          f"sig in both: {int(df['sig_both'].sum())}")
    print(f"  labelled (sig in both + concordant): {', '.join(rep)}")
    print("  EXCLUDED, sig in both but discordant: "
          + (", ".join(disc) if len(disc) else "none"))


def plot_volcano_tlv_adj2(ax):
    df = _annotate(_tlv(), _oxf(with_extra=False))
    is_labeled = df["replicated"]
    _scatter(ax, df, is_labeled)
    ax.axhline(-np.log10(FDR_THRESHOLD), color=REFLINE_COLOR,
               linestyle=REFLINE_STYLE, linewidth=REFLINE_WIDTH, zorder=1)
    ax.axvline(0, color=REFLINE_COLOR, linestyle=REFLINE_STYLE,
               linewidth=REFLINE_WIDTH, zorder=1)
    _label(ax, df[is_labeled], TLV_LABEL_POS)
    ax.set_xlim(*XLIM)
    ax.set_xticks(np.arange(-1.0, 1.01, 0.5))
    ax.set_ylim(*TLV_YLIM)
    ax.set_yticks(np.arange(TLV_YLIM[0], TLV_YLIM[1] + 1, 1))
    ax.set_xlabel("log2(Hazard Ratio per SD)", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("−log10(FDR-adjusted P value)",
                  fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_title("Tel Aviv", fontsize=TITLE_FONTSIZE)
    _style(ax)
    _report("Tel Aviv adj2", df)
    return ax


def plot_volcano_oxford_adj2(fig, subplot_spec):
    df = _annotate(_oxf(with_extra=True), _tlv())
    # NEFL is labelled although it cannot replicate: it is not measured in
    # Tel Aviv.
    is_labeled = df["replicated"] | (df["protein"] == EXTRA)

    inner = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=subplot_spec, height_ratios=[1, 3], hspace=0.08)
    ax_hi = fig.add_subplot(inner[0])
    ax_lo = fig.add_subplot(inner[1], sharex=ax_hi)
    for ax in (ax_hi, ax_lo):
        _scatter(ax, df, is_labeled)
        ax.set_xlim(*XLIM)
        ax.axvline(0, color=REFLINE_COLOR, linestyle=REFLINE_STYLE,
                   linewidth=REFLINE_WIDTH, zorder=1)
    ax_lo.axhline(-np.log10(FDR_THRESHOLD), color=REFLINE_COLOR,
                  linestyle=REFLINE_STYLE, linewidth=REFLINE_WIDTH, zorder=1)
    ax_hi.set_ylim(*OXF_Y_HIGH)
    ax_lo.set_ylim(*OXF_Y_LOW)

    lab = df[is_labeled]
    in_lo = lab["neglog10FDR"].between(*OXF_Y_LOW)
    in_hi = lab["neglog10FDR"].between(*OXF_Y_HIGH)
    _label(ax_lo, lab[in_lo], OXF_LABEL_POS)
    _label(ax_hi, lab[in_hi], OXF_LABEL_POS_HI)

    ax_hi.set_title("Oxford", fontsize=TITLE_FONTSIZE)
    ax_lo.set_xlabel("log2(Hazard Ratio per SD)",
                     fontsize=AXIS_LABEL_FONTSIZE)
    ax_lo.set_xticks(np.arange(-1.0, 1.01, 0.5))
    ax_hi.set_yticks(list(OXF_Y_HIGH))
    ax_lo.set_yticks(np.arange(OXF_Y_LOW[0], OXF_Y_LOW[1] + 1, 2))
    for ax in (ax_hi, ax_lo):
        _style(ax)
    ax_hi.spines["bottom"].set_visible(False)
    ax_hi.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    # Shared y-label across the break, placed clear of the tick labels by
    # measurement (the canvas must be drawn for the extents to be real).
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    x_left = min(inv.transform((ax.yaxis.get_tightbbox(renderer).x0, 0))[0]
                 for ax in (ax_hi, ax_lo))
    y_mid = 0.5 * (ax_hi.get_position().y1 + ax_lo.get_position().y0)
    fig.text(x_left - 0.02, y_mid, "−log10(FDR-adjusted P value)",
             va="center", ha="center", rotation="vertical",
             fontsize=AXIS_LABEL_FONTSIZE)

    # Break marks on the y-axis, and the x = 0 line carried across the gap.
    x_spine = ax_lo.get_position().x0
    y_bot_hi = ax_hi.get_position().y0
    y_top_lo = ax_lo.get_position().y1
    d = 0.006
    for yc in (y_bot_hi, y_top_lo):
        fig.add_artist(Line2D([x_spine - d, x_spine + d], [yc - d, yc + d],
                              transform=fig.transFigure, color="k",
                              linewidth=SPINE_WIDTH, clip_on=False))
    x0 = inv.transform((ax_lo.transData.transform((0, 0))[0], 0))[0]
    fig.add_artist(Line2D([x0, x0], [y_top_lo, y_bot_hi],
                          transform=fig.transFigure, color=REFLINE_COLOR,
                          linestyle=REFLINE_STYLE, linewidth=REFLINE_WIDTH,
                          clip_on=False, zorder=1))

    _report("Oxford adj2", df)
    nefl = df[df["protein"] == EXTRA]
    if len(nefl):
        r = nefl.iloc[0]
        print(f"  {EXTRA}: log2HR {r.log2HR:.2f}, own q {r.q:.3g}, "
              f"-log10 {r.neglog10FDR:.1f} (above the break)")
    return ax_hi, ax_lo


def _setup():
    for f in ("arial.ttf", "arialbd.ttf"):
        path = os.path.join(ARIAL_DIR, f)
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 400,
    })


def _save(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out + ".pdf", dpi=400, bbox_inches="tight")
    fig.savefig(out + ".png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}.{{pdf,png}}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    _setup()

    fig, ax = plt.subplots(figsize=(2.4, 2.2))
    plot_volcano_tlv_adj2(ax)
    fig.tight_layout()
    _save(fig, "volcano_tlv_adj2_630")

    fig = plt.figure(figsize=(2.4, 2.2))
    gs = gridspec.GridSpec(1, 1, figure=fig, left=0.2, right=0.97,
                           top=0.9, bottom=0.18)
    plot_volcano_oxford_adj2(fig, gs[0])
    _save(fig, "volcano_oxford_adj2_630")


if __name__ == "__main__":
    main()
