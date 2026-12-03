"""Bootstrap stability selection figure + permutation-null supplementary figure.

Rebuild of Fig_stability_selection_style_v2.pdf (made outside this repo) from
the 9 Nov 2026 handoff results, in the Figure 1 style, with the threshold
line kept but its "Null threshold xx%" text removed.

Data (Klimovski_revision_handoff_20261109/03_results/), age at onset + sex
adjusted screen, Olink-overlap protein sets:
    Tel Aviv  tel_aviv_350/olink_overlap_protein_set/11_bootstrap_stability/
    Oxford    oxford_380/olink_screen_overlap_717/11_bootstrap_stability/
      stability.csv        per protein: hr_full, pct_fdr05 (% of 1000
                           bootstrap screens with FDR < 0.05), above_null
      permutation_null.csv per permutation (100): max_pct_fdr05, the highest
                           selection frequency of ANY protein in 200
                           bootstraps of the permuted data
Null threshold = 95th percentile of max_pct_fdr05 (checked against the
handoff reports: Tel Aviv 83.0 %, Oxford 76.0 %). Selected = pct_fdr05 above
it (the handoff's `above_null`).

Main figure (lowercase letters):
  a  Tel Aviv: log2 HR per SD vs % bootstrap samples with FDR < 0.05
  b  Oxford: same
  c  Venn of proteins above the null threshold in each cohort
Supplementary figure (single panel):
  Permutation null, Tel Aviv and Oxford as two vertical box plots of
  max_pct_fdr05 over the 100 permutations, every permutation shown as a dot
  in the cohort colour; dashed line at each cohort's 95th percentile;
  observed GSN, IGFBP2, MEGF10 frequencies as cohort-coloured dots with
  black labels, right of each box.

Output:
    figure_1_unadjusted/figures/stability_selection_20261109.{pdf,png,jpg}
    figure_1_unadjusted/figures/supp_stability_null_20261109.{pdf,png,jpg}
"""
import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, gridspec
from matplotlib.patches import Circle

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "proteomics/revisions/"
                   "Klimovski_revision_handoff_20261109/03_results")
STAB = {
    "Tel Aviv": os.path.join(RES, "tel_aviv_350/olink_overlap_protein_set/"
                             "11_bootstrap_stability"),
    "Oxford": os.path.join(RES, "oxford_380/olink_screen_overlap_717/"
                           "11_bootstrap_stability"),
}
EXPECTED_THRESHOLD = {"Tel Aviv": 83.0, "Oxford": 76.0}  # handoff reports
STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "style", "nature_medicine.mplstyle")
ARIAL_DIR = os.environ.get("ARIAL_DIR", "")  # optional Arial .ttf folder
OUT_DIR = os.path.join(HERE, "figures")

# ---- style (Figure 1) ------------------------------------------------------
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
PANEL_LETTER_SIZE = 6
LEADER = dict(arrowstyle="-", color="0.55", lw=0.4, shrinkA=0, shrinkB=2.5)
TLV_COLOR = "#4A6F8F"   # cohort colours (Venn)
OXF_COLOR = "#3F7F52"

SHARED = ["GSN", "IGFBP2", "MEGF10"]
XLIM = (-0.68, 0.68)
XTICKS = [-0.6, -0.3, 0.0, 0.3, 0.6]
YLIM = (-2, 105)

# Hand-placed labels: protein -> (text x, text y, ha). Every label has a
# leader that ends at the middle of the label's near edge.
LABEL_POS = {
    "Tel Aviv": {
        "PEBP4":  (-0.46, 102.5, "left"),
        "GSN":    (-0.27, 96.5, "left"),
        "AFM":    (-0.22, 87.5, "left"),
        "MEGF10": (0.46, 97.0, "left"),
        "IGFBP2": (0.46, 89.5, "left"),
        "IL1RAP": (0.46, 78.0, "left"),
    },
    "Oxford": {
        "GSN":    (-0.40, 102.5, "left"),
        "MEGF10": (0.24, 92.0, "right"),
        "IGFBP2": (0.52, 85.0, "left"),
    },
}


def _setup():
    for f in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
        path = os.path.join(ARIAL_DIR, f)
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
    plt.style.use(STYLE)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
    })


def load(cohort):
    d = pd.read_csv(os.path.join(STAB[cohort], "stability.csv"))
    d["x"] = np.log2(d["hr_full"])
    null = pd.read_csv(os.path.join(STAB[cohort], "permutation_null.csv"))
    thr = float(np.percentile(null["max_pct_fdr05"], 95))
    if abs(thr - EXPECTED_THRESHOLD[cohort]) > 0.05:
        raise SystemExit(f"{cohort}: threshold {thr} != handoff "
                         f"{EXPECTED_THRESHOLD[cohort]}")
    sel = d["pct_fdr05"] > thr
    if set(d.loc[sel, "protein"]) != set(d.loc[d["above_null"], "protein"]):
        raise SystemExit(f"{cohort}: selected set differs from above_null")
    d["selected"] = sel
    return d, null, thr


def _finish(ax):
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, width=SPINE_WIDTH)
    ax.spines[["top", "right"]].set_visible(False)
    for s in ax.spines.values():
        s.set_linewidth(SPINE_WIDTH)


# ---- panels a, b -----------------------------------------------------------
def plot_stability(ax, cohort, d, thr, other_selected):
    """Selected in both cohorts: full colour, bold label. Selected here only:
    Tel Aviv - full colour, labelled (as in the original figure); Oxford -
    pale, unlabelled (14 proteins). Not selected: grey."""
    shared = d["selected"] & d["protein"].isin(other_selected)
    only = d["selected"] & ~shared
    hr_up = d["hr_full"] > 1
    ax.scatter(d.loc[~d.selected, "x"], d.loc[~d.selected, "pct_fdr05"],
               color=NONSIG_COLOR, alpha=0.5, edgecolors="none", s=7,
               zorder=2)
    only_alpha = 1.0 if cohort == "Tel Aviv" else 0.5
    for mask, alpha, z in [(only, only_alpha, 3), (shared, 1.0, 4)]:
        for up, col in [(True, RISK_COLOR), (False, PROTECTIVE_COLOR)]:
            m = mask & (hr_up == up)
            ax.scatter(d.loc[m, "x"], d.loc[m, "pct_fdr05"], color=col,
                       alpha=alpha, edgecolors="none", s=7, zorder=z)
    ax.axhline(thr, color=REFLINE_COLOR, linestyle=REFLINE_STYLE,
               linewidth=REFLINE_WIDTH, zorder=1)
    ax.axvline(0, color=REFLINE_COLOR, linestyle=REFLINE_STYLE,
               linewidth=REFLINE_WIDTH, zorder=1)

    labelled = shared | (only & (cohort == "Tel Aviv"))
    for r in d[labelled].itertuples():
        tx, ty, ha = LABEL_POS[cohort][r.protein]
        gap = -0.012 if ha == "left" else 0.012
        ax.annotate("", xy=(r.x, r.pct_fdr05), xytext=(tx + gap, ty),
                    arrowprops=LEADER, zorder=4)
        ax.text(tx, ty, r.protein, fontsize=LABEL_FONTSIZE, ha=ha,
                va="center", zorder=5,
                fontweight="bold" if r.protein in SHARED else "normal")

    ax.set_xlim(*XLIM); ax.set_xticks(XTICKS)
    ax.set_ylim(*YLIM); ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("log2(Hazard Ratio per SD)", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("Bootstrap samples with FDR < 0.05 (%)",
                  fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_title(cohort, fontsize=TITLE_FONTSIZE)
    _finish(ax)


# ---- panel c ---------------------------------------------------------------
def plot_named_venn(ax, tlv, oxf):
    """Hollow Venn of the selected proteins, names written in each region."""
    r, sep = 1.75, 2.35
    cx_t, cx_o = -sep / 2, sep / 2
    for cx, col in [(cx_t, TLV_COLOR), (cx_o, OXF_COLOR)]:
        ax.add_patch(Circle((cx, 0), r, fill=False, edgecolor=col,
                            linewidth=1.0))
    both = sorted(tlv & oxf)
    t_only = sorted(tlv - oxf)
    o_only = sorted(oxf - tlv)
    dy = 0.30

    def column(names, x, bold=False, top=None):
        n = len(names)
        y0 = (n - 1) * dy / 2 if top is None else top
        for k, nm in enumerate(names):
            ax.text(x, y0 - k * dy, nm, ha="center", va="center",
                    fontsize=5, fontweight="bold" if bold else "normal")

    column(t_only, cx_t - 0.55)
    column(both, 0.0, bold=True)
    half = (len(o_only) + 1) // 2
    top = (half - 1) * dy / 2
    column(o_only[:half], cx_o - 0.12, top=top)
    column(o_only[half:], cx_o + 0.82, top=top)
    ax.text(cx_t, -r - 0.35, f"Tel Aviv (n = {len(tlv)})", ha="center",
            va="top", fontsize=TITLE_FONTSIZE)
    ax.text(cx_o, -r - 0.35, f"Oxford (n = {len(oxf)})", ha="center",
            va="top", fontsize=TITLE_FONTSIZE)
    ax.set_xlim(cx_t - r - 0.1, cx_o + r + 0.1)
    ax.set_ylim(-r - 0.9, r + 0.1)
    ax.set_aspect("equal")
    ax.axis("off")


# ---- supplementary: permutation null ---------------------------------------
def plot_null(ax, cohort, d, null, thr):
    vals = null["max_pct_fdr05"].values
    bins = np.arange(0, 102.5, 5)
    ax.hist(vals, bins=bins, color=NONSIG_COLOR, edgecolor="white",
            linewidth=0.4, zorder=2)
    ax.axvline(thr, color=REFLINE_COLOR, linestyle=REFLINE_STYLE,
               linewidth=REFLINE_WIDTH, zorder=3)
    ymax = ax.get_ylim()[1] * 1.55
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    obs = d.set_index("protein").loc[SHARED]
    # Observed frequencies of the three shared proteins: one row each above
    # the histogram (highest frequency on top), a coloured marker at the
    # observed value and the name just left of it on a white box.
    order = obs.sort_values("pct_fdr05", ascending=False)
    for k, (p, r) in enumerate(order.iterrows()):
        col = RISK_COLOR if r["hr_full"] > 1 else PROTECTIVE_COLOR
        y = ymax * (0.92 - 0.08 * k)
        ax.plot([r["pct_fdr05"]], [y], marker="v", markersize=3.5,
                color=col, linestyle="none", zorder=4)
        ax.text(r["pct_fdr05"] - 2.0, y, p, fontsize=LABEL_FONTSIZE,
                fontweight="bold", ha="right", va="center", color=col,
                zorder=5, bbox=dict(facecolor="white", edgecolor="none",
                                    pad=0.2))
    ax.set_xlim(0, 102)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Highest selection frequency of any protein\n"
                  "in a permuted dataset (%)", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("Permutations", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_title(cohort, fontsize=TITLE_FONTSIZE)
    _finish(ax)
    print(f"{cohort}: null max median {np.median(vals):.1f}, 95th pct "
          f"{thr:.1f}, max {vals.max():.1f}; " + ", ".join(
              f"{p} {obs.loc[p, 'pct_fdr05']:.1f}" for p in SHARED))


def _save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out + ".pdf", dpi=400, bbox_inches="tight")
    fig.savefig(out + ".png", dpi=400, bbox_inches="tight")
    fig.savefig(out + ".jpg", dpi=400, bbox_inches="tight",
                facecolor="white", pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"saved: {out}.{{pdf,png,jpg}}")


def main():
    _setup()
    data = {c: load(c) for c in STAB}
    sel = {c: set(data[c][0].loc[data[c][0].selected, "protein"])
           for c in STAB}
    for c in STAB:
        print(f"{c}: threshold {data[c][2]:.1f}%, selected "
              f"{len(sel[c])}: {', '.join(sorted(sel[c]))}")
    print("selected in both:", ", ".join(sorted(sel["Tel Aviv"]
                                                & sel["Oxford"])))

    # ---- main figure ----
    W, H = 4.8, 4.4
    fig = plt.figure(figsize=(W, H))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.45, hspace=0.45,
                           left=0.10, right=0.98, top=0.94, bottom=0.04,
                           height_ratios=[1, 1])
    ax_a = fig.add_subplot(gs[0, 0])
    plot_stability(ax_a, "Tel Aviv", data["Tel Aviv"][0], data["Tel Aviv"][2],
                   sel["Oxford"])
    ax_b = fig.add_subplot(gs[0, 1])
    plot_stability(ax_b, "Oxford", data["Oxford"][0], data["Oxford"][2],
                   sel["Tel Aviv"])
    ax_c = fig.add_subplot(gs[1, :])
    plot_named_venn(ax_c, sel["Tel Aviv"], sel["Oxford"])
    for letter, cell in [("a", gs[0, 0]), ("b", gs[0, 1]), ("c", gs[1, 0])]:
        pos = cell.get_position(fig)
        fig.text(pos.x0 - 0.09, pos.y1 + 0.035, letter,
                 fontsize=PANEL_LETTER_SIZE, fontweight="bold",
                 va="top", ha="left")
    _save(fig, "stability_selection_20261109")

    # ---- same three panels in one row (a, b, c), Venn cell a bit wider ----
    W, H = 6.9, 2.2
    fig = plt.figure(figsize=(W, H))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.36,
                           width_ratios=[1, 1, 1.3],
                           left=0.48 / W, right=1 - 0.096 / W,
                           top=1 - 0.264 / H, bottom=0.352 / H)
    ax_a = fig.add_subplot(gs[0, 0])
    plot_stability(ax_a, "Tel Aviv", data["Tel Aviv"][0], data["Tel Aviv"][2],
                   sel["Oxford"])
    ax_b = fig.add_subplot(gs[0, 1])
    plot_stability(ax_b, "Oxford", data["Oxford"][0], data["Oxford"][2],
                   sel["Tel Aviv"])
    ax_c = fig.add_subplot(gs[0, 2])
    plot_named_venn(ax_c, sel["Tel Aviv"], sel["Oxford"])
    for k, letter in enumerate("abc"):
        pos = gs[0, k].get_position(fig)
        fig.text(pos.x0 - 0.432 / W, pos.y1 + 0.154 / H, letter,
                 fontsize=PANEL_LETTER_SIZE, fontweight="bold",
                 va="top", ha="left")
    _save(fig, "stability_selection_row_20261109")

    # ---- supplementary figure: permutation null, single panel ----
    fig, ax = plt.subplots(figsize=(2.2, 2.2))
    plot_null_box(ax, data)
    _save(fig, "supp_stability_null_20261109")


def plot_null_box(ax, data):
    """Permutation null per cohort, styled after the example's panel B:
    vertical box (hollow, grey) with every permutation as a jittered dot in
    the cohort colour; dashed line at that cohort's 95th percentile."""
    rng = np.random.default_rng(1)
    cols = {"Tel Aviv": TLV_COLOR, "Oxford": OXF_COLOR}
    xs = {"Tel Aviv": 0.0, "Oxford": 1.0}
    for c, x in xs.items():
        d, null, thr = data[c]
        vals = null["max_pct_fdr05"].values
        ax.boxplot(vals, positions=[x], widths=0.5, showfliers=False,
                   patch_artist=True, zorder=2,
                   boxprops=dict(facecolor="none", edgecolor="0.45",
                                 linewidth=0.6),
                   medianprops=dict(color="0.45", linewidth=1.0),
                   whiskerprops=dict(color="0.45", linewidth=0.6),
                   capprops=dict(linewidth=0))
        ax.scatter(x + rng.uniform(-0.2, 0.2, len(vals)), vals,
                   color=cols[c], alpha=0.8, edgecolors="none", s=6,
                   zorder=3)
        ax.plot([x - 0.4, x + 0.4], [thr, thr], color=REFLINE_COLOR,
                linestyle=REFLINE_STYLE, linewidth=REFLINE_WIDTH, zorder=4)
        # Observed selection frequency of the three shared proteins: a dot
        # right of the box in the cohort colour (full opacity, slightly
        # larger), black name beside it. Names are nudged apart (min 4.5
        # points) where the values nearly coincide.
        obs = d.set_index("protein").loc[SHARED].sort_values(
            "pct_fdr05", ascending=False)
        y_lab = []
        for v in obs["pct_fdr05"]:
            y_lab.append(min(v, y_lab[-1] - 4.5) if y_lab else v)
        for (p, r), yl in zip(obs.iterrows(), y_lab):
            ax.scatter([x + 0.36], [r["pct_fdr05"]], marker="o", s=9,
                       color=cols[c], edgecolors="none", zorder=5)
            ax.plot([x + 0.39, x + 0.43], [r["pct_fdr05"], yl],
                    color="0.55", linewidth=0.4, zorder=4)
            ax.text(x + 0.45, yl, p, fontsize=LABEL_FONTSIZE,
                    fontweight="bold", color="black", ha="left",
                    va="center", zorder=5)
        print(f"{c}: null max median {np.median(vals):.1f}, 95th pct "
              f"{thr:.1f}, max {vals.max():.1f}; " + ", ".join(
                  f"{p} {obs.loc[p, 'pct_fdr05']:.1f}" for p in SHARED))
    ax.set_xlim(-0.6, 1.95)
    ax.set_xticks(list(xs.values()))
    ax.set_xticklabels(list(xs.keys()), fontsize=TICK_FONTSIZE)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Highest selection frequency\nof any protein (%)",
                  fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_xlabel("100 permutations", fontsize=AXIS_LABEL_FONTSIZE)
    _finish(ax)


if __name__ == "__main__":
    main()
