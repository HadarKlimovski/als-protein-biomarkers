"""Figure 1 Panel A (revision) — Tel Aviv univariate Cox volcano, unadjusted.

A redraw of `figures/figure_1/volcano_tlv.py` on the revised unadjusted screen
(`cox_univariate_unadj_TLV351.py`): cohort tel_aviv_cohort_351.csv, survival
from blood draw, proteins z-scored so hazard ratios are per SD, BH-FDR across
the 630 proteins shared with Oxford.

Oxford source
-------------
The Oxford side now comes from the current Oxford run
(`oxford/univariate_cox_unadj_OXF_cv5(in).csv`, 4051 proteins), via
`oxford/results/univariate_cox_unadj_OXF_overlap630.csv`, NOT from the older
`serum_cox_unadjusted.csv` (5416 proteins) the published panel used. Two
consequences worth knowing when this panel is compared to the published one:

  * the shared panel shrinks from 668 to 630. The 40 proteins lost are in the
    old Oxford table but absent from the new run; they are not TLV losses.
  * `beta_oxford` is now a log hazard ratio per within-cohort SD, the same
    scale as the Tel Aviv x-axis. In the old table it was per NPX unit, so
    only its SIGN was ever comparable. Direction agreement is unaffected.

Labelling, colours, dot sizes, opacities, reference lines and figure size are
taken unchanged from the published panel: the proteins significant after FDR in BOTH Tel Aviv and Oxford AND
agreeing in direction are labelled and drawn at full opacity; other significant proteins are coloured at
alpha 0.5; everything else is grey.

Two limits could not be inherited, both because the published panel was built
for hazard ratios per unit of log2 DIA-MS intensity and these are per SD:

  * XLIM was (-2, 2). Per-SD log2 hazard ratios are smaller, so the range is
    now (-1.2, 1.2) - set by NEFL on the Oxford companion panel (1.15) rather
    than by this panel's own data, so the two x-axes match exactly.
  * YLIM was (0, 5). IGFBP2 now reaches -log10(FDR) = 5.26, so a hard ceiling
    of 5 would clip the most significant protein off the panel. It is raised
    one unit to (0, 6); the floor and the tick step are unchanged.

This panel does NOT share a y-range with the Oxford companion. NEFL puts Oxford
at 22.6 and it uses a broken axis; forcing both onto one scale would squash the
whole Tel Aviv result into the bottom quarter of its panel.

Exposes `plot_volcano_tlv_revision(ax)` for the figure assembler.

Output:
    figure_1_unadjusted/figures/volcano_tlv_revision.{pdf,png}
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from adjustText import adjust_text
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
TLV_CSV = os.path.join(HERE, "results",
                       "univariate_cox_unadj_TLV351_overlap630.csv")
OUT_DIR = os.path.join(HERE, "figures")

# Oxford serum univariate Cox results, current run, already restricted to the
# shared panel by `oxford/recompute_oxford_fdr_overlap630.py`: coef is a log
# hazard ratio per within-cohort SD, `p` the full-cohort Wald p, `FDR` Oxford's
# own BH across all 4051 proteins it measured, `FDR_overlap630` the same
# p-values re-corrected within the 630 shared with Tel Aviv.
#
# OXFORD_FDR chooses which Oxford FDR defines "significant in Oxford":
#   "within_630"  BH across the 630 shared proteins, i.e. the SAME family Tel
#                 Aviv is corrected in. Symmetric, and the default - comparing
#                 two different correction families would not be a like-for-
#                 like statement. Gives 65 Oxford hits.
#   "supplied_q"  use Oxford's own FDR over all 4051 proteins. Stricter on
#                 their side: 51 of their hits fall in the shared panel.
OXFORD_FDR = "within_630"

OXF_CSV = (ROOT + "/"
           "proteomics/revisions/oxford/results/"
           "univariate_cox_unadj_OXF_overlap630.csv")
OVERLAP_TXT = (ROOT + "/"
               "proteomics/revisions/data/new _data_for_revisions/oxford/"
               "overlap_630_proteins.txt")
BOTH_CSV = os.path.join(HERE, "results", "tlv_vs_oxford_fdr_both.csv")

RISK_COLOR = "#BC4D43"
PROTECTIVE_COLOR = "#2f7e85"
NONSIG_COLOR = "#BBBBBB"
REFLINE_COLOR = "0.4"
REFLINE_STYLE = "--"
REFLINE_WIDTH = 0.6
SPINE_WIDTH = 0.5

FDR_THRESHOLD = 0.05
YLIM = (0, 6)
# Shared with the Oxford companion panel so the two x-axes are identical.
# 1.15 is NEFL's log2 hazard ratio per SD - the widest point on either panel -
# padded so its marker and label do not sit on the frame. Tel Aviv's own data
# only spans -0.45 to 0.47, so this range is set by Oxford, not by this panel.
XLIM = (-1.2, 1.2)
AXIS_LABEL_FONTSIZE = 5
TICK_FONTSIZE = 5
TITLE_FONTSIZE = 6
LABEL_FONTSIZE = 4


def _oxford():
    """Oxford serum Cox results restricted to the 630, with an FDR column."""
    ov = {ln.strip() for ln in open(OVERLAP_TXT) if ln.strip()}
    ox = pd.read_csv(OXF_CSV)[["protein", "coef", "p", "FDR",
                               "FDR_overlap630"]]
    ox = ox.dropna(subset=["p"])
    ox = ox[ox["protein"].isin(ov)].drop_duplicates("protein").reset_index(
        drop=True)
    # FDR_overlap630 is recomputed here rather than trusted from the file so
    # this panel still holds if the shared panel is ever redefined upstream.
    ox["FDR_within_630"] = multipletests(ox["p"], method="fdr_bh")[1]
    ox["FDR_oxford"] = (ox["FDR_within_630"] if OXFORD_FDR == "within_630"
                        else ox["FDR"])
    return ox.rename(columns={"protein": "Protein", "coef": "beta_oxford",
                              "p": "p_oxford"})


def _load():
    df = pd.read_csv(TLV_CSV).rename(columns={"protein": "Protein",
                                              "HR_per_SD": "hazard_ratio",
                                              "FDR_overlap630": "FDR_overlap"})
    df = df.dropna(subset=["p", "hazard_ratio", "FDR_overlap"]).copy()
    df["log2HR"] = np.log2(df["hazard_ratio"].astype(float))
    df["neglog10FDR"] = -np.log10(
        df["FDR_overlap"].astype(float).clip(lower=1e-300))

    ox = _oxford()
    df = df.merge(ox, on="Protein", how="left")
    df["sig_tlv"] = df["FDR_overlap"] < FDR_THRESHOLD
    df["sig_oxford"] = df["FDR_oxford"] < FDR_THRESHOLD
    df["sig_both"] = df["sig_tlv"] & df["sig_oxford"].fillna(False)
    # Direction agreement is checked, not assumed: a protein significant in both
    # but pointing opposite ways is a contradiction, not a replication, so it is
    # NOT labelled. PTK7 is the one such case here - protective in Tel Aviv
    # (HR 0.85), risk in Oxford (beta +0.43) - and it is excluded on that basis.
    df["concordant"] = (
        np.sign(df["log2HR"]) == np.sign(df["beta_oxford"]))
    df["replicated"] = df["sig_both"] & df["concordant"]
    return df


def plot_volcano_tlv_revision(ax):
    df = _load()
    sig_line = -np.log10(FDR_THRESHOLD)
    is_sig = df["FDR_overlap"] < FDR_THRESHOLD
    is_labeled = df["replicated"]
    df_nonsig   = df[~is_sig & ~is_labeled]
    df_red      = df[is_sig & (df["hazard_ratio"] > 1) & ~is_labeled]
    df_blue     = df[is_sig & (df["hazard_ratio"] < 1) & ~is_labeled]
    df_lab_red  = df[is_labeled & (df["hazard_ratio"] > 1)]
    df_lab_blue = df[is_labeled & (df["hazard_ratio"] < 1)]

    # Background dots: alpha 0.5. Labeled dots: full opacity, drawn on top.
    ax.scatter(df_nonsig["log2HR"], df_nonsig["neglog10FDR"],
               color=NONSIG_COLOR, alpha=0.5, edgecolors="none", s=7, zorder=2)
    ax.scatter(df_red["log2HR"], df_red["neglog10FDR"],
               color=RISK_COLOR, alpha=0.5, edgecolors="none", s=7, zorder=3)
    ax.scatter(df_blue["log2HR"], df_blue["neglog10FDR"],
               color=PROTECTIVE_COLOR, alpha=0.5, edgecolors="none", s=7, zorder=3)
    ax.scatter(df_lab_red["log2HR"], df_lab_red["neglog10FDR"],
               color=RISK_COLOR, alpha=1.0, edgecolors="none", s=7, zorder=4)
    ax.scatter(df_lab_blue["log2HR"], df_lab_blue["neglog10FDR"],
               color=PROTECTIVE_COLOR, alpha=1.0, edgecolors="none", s=7, zorder=4)

    ax.axhline(sig_line, color=REFLINE_COLOR, linestyle=REFLINE_STYLE,
               linewidth=REFLINE_WIDTH, zorder=1)
    ax.axvline(0, color=REFLINE_COLOR, linestyle=REFLINE_STYLE,
               linewidth=REFLINE_WIDTH, zorder=1)

    # Fixed ceiling, as in the published panel (`figures/figure_1/volcano_tlv.py`,
    # YLIM (0, 5)), raised one unit because IGFBP2 reaches -log10(FDR) = 5.3 on
    # the 630 panel and would otherwise sit on the frame. The Oxford companion
    # does NOT share this range: NEFL puts it at 22.6, so that panel uses a
    # broken axis instead.
    ax.set_xlim(*XLIM)
    ax.set_xticks(np.arange(-1.0, 1.01, 0.5))
    ax.set_ylim(*YLIM)
    ax.set_yticks(np.arange(int(YLIM[0]), int(YLIM[1]) + 1, 1))

    # ITIH3 and REG1A sit on the same point (log2HR 0.365/0.366, identical
    # BH-FDR). adjust_text left ITIH3 unlinked beside GRN's dot, so it read
    # as labelling GRN. They are labelled by hand as one stacked pair with a
    # single leader to the shared dot, pulled away from GRN.
    PAIR = ["ITIH3", "REG1A"]
    df_pair = df[df["Protein"].isin(PAIR) & is_labeled]
    df_labels = df[is_labeled & ~df["Protein"].isin(PAIR)].copy()
    if len(df_pair):
        ax.annotate(
            "\n".join(df_pair.sort_values("Protein")["Protein"]),
            xy=(float(df_pair["log2HR"].mean()),
                float(df_pair["neglog10FDR"].mean())),
            xytext=(0.60, 3.80), fontsize=LABEL_FONTSIZE, color="black",
            ha="left", va="center", linespacing=1.1, zorder=4,
            arrowprops=dict(arrowstyle="-", color="0.55", lw=0.4,
                            shrinkA=1.5, shrinkB=2.5),
        )
    # Place labels at their dot, then let adjust_text push them apart and
    # draw short leader lines back to dots only for labels that had to move.
    texts = [
        ax.text(float(r["log2HR"]), float(r["neglog10FDR"]),
                str(r["Protein"]), fontsize=LABEL_FONTSIZE,
                color="black", zorder=4)
        for _, r in df_labels.iterrows()
    ]
    adjust_text(
        texts, ax=ax,
        x=df_labels["log2HR"].values, y=df_labels["neglog10FDR"].values,
        expand_text=(1.2, 1.4), expand_points=(1.4, 1.6),
        force_text=(0.5, 0.7), force_points=(0.3, 0.5),
        arrowprops=dict(arrowstyle="-", color="0.55", lw=0.4, shrinkA=4),
    )

    ax.set_xlabel("log2(Hazard Ratio per SD)", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("−log10(FDR-adjusted P value)", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_title("Tel Aviv", fontsize=TITLE_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, width=SPINE_WIDTH)
    sns.despine(ax=ax)
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)

    os.makedirs(os.path.dirname(BOTH_CSV), exist_ok=True)
    out = df.loc[df["sig_tlv"] | df["sig_oxford"],
                 ["Protein", "hazard_ratio",
                  "FDR_overlap", "beta_oxford", "p_oxford", "FDR", "FDR_within_630",
                  "FDR_oxford",
                  "sig_tlv", "sig_oxford", "sig_both", "concordant", "replicated"]]
    out.sort_values("FDR_overlap").to_csv(BOTH_CSV, index=False)

    print(f"Oxford FDR source: {OXFORD_FDR}")
    print(f"Tel Aviv FDR<{FDR_THRESHOLD}: {int(df['sig_tlv'].sum())} | "
          f"Oxford FDR<{FDR_THRESHOLD}: {int(df['sig_oxford'].sum())} | "
          f"BOTH: {int(df['sig_both'].sum())}")
    print(f"labelled (significant in both AND concordant): "
          f"{int(is_labeled.sum())}")
    print("  " + ", ".join(df.loc[is_labeled].sort_values("FDR_overlap")["Protein"]))
    disc = df.loc[df["sig_both"] & ~df["concordant"], "Protein"]
    print("EXCLUDED, significant in both but direction-discordant: "
          + (", ".join(disc) if len(disc) else "none"))
    print(f"wrote {BOTH_CSV}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.rcParams.update({
        "font.family": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 400,
    })
    fig, ax = plt.subplots(figsize=(2.4, 2.2))
    plot_volcano_tlv_revision(ax)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "volcano_tlv_revision")
    fig.savefig(out + ".png", bbox_inches="tight", dpi=400)
    fig.savefig(out + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}.{{png,pdf}}")


if __name__ == "__main__":
    main()
