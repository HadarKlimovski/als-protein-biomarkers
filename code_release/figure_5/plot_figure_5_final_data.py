"""Figure 5 rebuilt on the final cohort data (Fig4_pathway_enrichment_package,
11 Nov 2026). Same layout and style as figure_5.pdf of 10 Nov:

  a  NES Tel Aviv vs Oxford, immune vs non-immune, four labelled pathways
  b  odds ratio for a positive NES, immune vs non-immune, Tel Aviv and Oxford
     (two-sided Fisher within cohort)
  c  the 20 non-redundant pathways with P < 0.05 in both Tel Aviv and Oxford,
     concordant sign, Tel Aviv vs Oxford dumbbell. Of the 26 that pass, 6
     near-duplicates are removed (package redundancy rule: >=80% of the pooled
     leading edge inside a kept broader term, or leading-edge Jaccard >= 0.70)

Changes from 10 Nov: new data, immune colour #ea7e2d, panel c with 20 rows
on tighter row spacing so the page stays under 170 mm.

Inputs are the package's plot-ready CSVs only (no statistics here except a
Fisher re-check of panel b). Outputs go to figure_5/final_data/; the 10 Nov
files are left untouched.
"""

import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "style", "nature_medicine.mplstyle")
FIG5 = os.path.join(ROOT, "proteomics/revisions/figure_5")
DATA = os.path.join(FIG5, "Fig4_pathway_enrichment_package/data")
OUTDIR = os.path.join(FIG5, "final_data")
os.makedirs(OUTDIR, exist_ok=True)

IMMUNE = "#ea7e2d"
NONIMMUNE = "#BEBEBE"
RISK = "#BC4D43"
PROTECTIVE = "#2f7e85"
FONT = 7
TOP_PANEL = (3.447, 2.1)   # a and b share the top row, as on 10 Nov
C_PANEL = (7.2, 3.15)      # 20 rows, same row spacing as the 26-row version

plt.style.use(STYLE)


def save(fig, name):
    out = os.path.join(OUTDIR, name)
    fig.savefig(out + ".pdf", dpi=400)   # uncropped: assembled at 1:1
    fig.savefig(out + ".png", dpi=400)
    plt.close(fig)
    print("saved:", out + ".pdf/.png")
    return out + ".pdf"


# ---------------------------------------------------------------- panel a
df = pd.read_csv(os.path.join(DATA, "panel_a_NES_TelAviv_vs_Oxford.csv"))
imm = df["immune"].astype(bool)
r, r_p = stats.pearsonr(df["NES_TelAviv"], df["NES_Oxford"])
print("a: n=%d immune=%d non-immune=%d  Pearson r=%.3f P=%.2g"
      % (len(df), imm.sum(), (~imm).sum(), r, r_p))

HIGHLIGHT = "GOBP_POSITIVE_REGULATION_OF_INFLAMMATORY_RESPONSE"
# pathway, label, text anchor (data coords), ha, size, leader start (box frac)
LABELS = [
    (HIGHLIGHT, "Positive regulation of\ninflammatory response",
     -1.0, 2.1, "center", 6.0, (1.0, 0.5)),
    ("GOBP_NEUTROPHIL_MIGRATION",
     "Neutrophil migration", 2.5, -0.20, "right", 6.0, (1.0, 0.5)),
    ("GOBP_ACTIVATION_OF_INNATE_IMMUNE_RESPONSE",
     "Innate immune activation", 0.05, 0.19, "left", 6.0, (0.5, 0.5)),
    ("REACTOME_CYTOKINE_SIGNALING_IN_IMMUNE_SYSTEM",
     "Cytokine signaling", 2.5, 2.2, "right", 6.0, (0.5, 0.5)),
]

fig, ax = plt.subplots(figsize=TOP_PANEL)
ax.axhline(0, color="0.6", lw=0.6, zorder=1)
ax.axvline(0, color="0.6", lw=0.6, zorder=1)
ax.scatter(df.loc[~imm, "NES_TelAviv"], df.loc[~imm, "NES_Oxford"], s=2.0,
           c=NONIMMUNE, linewidths=0, zorder=2,
           label="Non-immune (n=%s)" % format((~imm).sum(), ","))
ax.scatter(df.loc[imm, "NES_TelAviv"], df.loc[imm, "NES_Oxford"], s=5.0,
           c=IMMUNE, linewidths=0, zorder=3,
           label="Immune-related (n=%s)" % format(imm.sum(), ","))
hit = df[df["pathway"] == HIGHLIGHT]
ax.scatter(hit["NES_TelAviv"], hit["NES_Oxford"], s=26, facecolors="none",
           edgecolors="black", linewidths=0.6, zorder=4)
ax.set_xlim(-2.5, 2.5)
ax.set_ylim(-2.5, 2.5)
ax.set_xticks(range(-2, 3))
ax.set_yticks(range(-2, 3))
for pw, text, lx, ly, ha, fs, relpos in LABELS:
    row = df[df["pathway"] == pw]
    if not len(row):
        print("WARNING: not found -", pw)
        continue
    px, py = float(row["NES_TelAviv"].iloc[0]), float(row["NES_Oxford"].iloc[0])
    print("   %-50s TLV %.2f  OXF %.2f" % (pw, px, py))
    ax.annotate(text, xy=(px, py), xytext=(lx, ly), fontsize=fs, ha=ha,
                va="center", fontweight="bold", linespacing=1.0,
                arrowprops=dict(arrowstyle="-", color="0.45", lw=0.4, shrinkA=0,
                                shrinkB=2, relpos=relpos), zorder=5)
ax.set_xlabel("NES, Tel Aviv", fontsize=FONT)
ax.set_ylabel("NES, Oxford", fontsize=FONT)
ax.tick_params(axis="both", labelsize=FONT)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", markerscale=2, handletextpad=0.2, fontsize=FONT - 1,
          borderpad=0.2, labelspacing=0.3)
fig.tight_layout(pad=0.4)
pdf_a = save(fig, "panel_a_nes_telaviv_oxford")

# ---------------------------------------------------------------- panel b
# Odds ratio for an immune pathway having a positive NES, against a non-immune
# one, within each cohort. Replaced the % positive-NES bars on 2026-11-16;
# Sheffield dropped at the same time. OR, CI and Fisher P come from the package
# CSV and are re-checked here. The bar version's PDF is left on disk.
t = pd.read_csv(os.path.join(DATA, "panel_b_immune_proportion_positive.csv"))
t["name"] = t["cohort"].str.split(" (", regex=False).str[0]
ROWS_B = ["Tel Aviv", "Oxford"]      # top to bottom, panel a's axis order
t = t.set_index("name").loc[ROWS_B]

fig, ax = plt.subplots(figsize=TOP_PANEL)
ax.axvline(1, color="0.6", lw=0.6, ls="--", zorder=1)
y = np.arange(len(t))[::-1]          # first row at the top
for yi, (c, rr) in zip(y, t.iterrows()):
    a, n_i = int(rr["n_immune_pos"]), int(rr["n_immune"])
    b, n_n = int(rr["n_nonimmune_pos"]), int(rr["n_nonimmune"])
    odds, p = stats.fisher_exact([[a, n_i - a], [b, n_n - b]])
    assert np.isclose(p, rr["fisher_P"], rtol=1e-6), (c, p)
    assert np.isclose(odds, rr["OR"], rtol=1e-4), (c, odds)
    lo, hi = float(rr["OR_lo"]), float(rr["OR_hi"])
    ax.plot([lo, hi], [yi, yi], color=IMMUNE, lw=0.9, solid_capstyle="butt",
            zorder=2)
    ax.plot([odds], [yi], marker="o", markersize=3.5, markerfacecolor=IMMUNE,
            markeredgecolor=IMMUNE, markeredgewidth=0.9, zorder=3)
    ax.text(odds, yi + 0.16, "P = %.0e" % p, ha="center", va="bottom",
            fontsize=FONT - 1)
    print("b: %-10s OR %.2f (%.2f-%.2f) Fisher P=%.2g  "
          "[immune %d/%d, non-immune %d/%d positive]"
          % (c, odds, lo, hi, p, a, n_i, b, n_n))
ax.set_xlim(0.8, 4.8)
ax.set_xticks([1, 2, 3, 4])
ax.minorticks_off()
ax.set_yticks(y)
ax.set_yticklabels(list(t.index), fontsize=FONT)
ax.set_ylim(-0.6, len(t) - 0.4)
ax.set_xlabel("Odds ratio, immune vs non-immune", fontsize=FONT)
ax.tick_params(axis="both", labelsize=FONT)
ax.tick_params(axis="y", length=0)
ax.spines[["top", "right", "left"]].set_visible(False)
fig.tight_layout(pad=0.4)
pdf_b = save(fig, "panel_b_immune_or_forest")

# ---------------------------------------------------------------- panel c
cand = pd.read_csv(os.path.join(DATA, "panel_c_all_candidates_with_redundancy.csv"))
assert len(cand) == 26
print("c: removed as redundant:")
print(cand.loc[~cand["kept"], ["pathway", "redundant_with"]].to_string(index=False))
sel = cand[cand["kept"]].copy()
assert len(sel) == 20
assert ((sel["pval_TelAviv"] < 0.05) & (sel["pval_Oxford"] < 0.05)).all()
assert (sel["NES_TelAviv"] * sel["NES_Oxford"] > 0).all()

FIX = {"Nf kappab": "NF-κB", "nf kappab": "NF-κB", "tlr": "TLR", "Tlr": "TLR",
       "mapk": "MAPK", "Mapk": "MAPK", "cell cell": "cell-cell",
       "Cell cell": "Cell-cell",
       "tumor necrosis factor mediated": "tumor necrosis factor-mediated",
       "Tumor necrosis factor mediated": "Tumor necrosis factor-mediated"}


def pretty(p):
    s = p.split("_", 1)[1].replace("_", " ").lower()
    s = s[0].upper() + s[1:]
    for k, v in FIX.items():
        s = s.replace(k, v)
    return s


sel["label"] = sel["pathway"].map(pretty)
sel["mean_nes"] = sel[["NES_TelAviv", "NES_Oxford"]].mean(axis=1)
risk = sel[sel["mean_nes"] > 0].sort_values("mean_nes", ascending=False)
# user request 2026-11-11: Muscle contraction first, rest by mean NES
risk = risk.loc[risk["pathway"].eq("REACTOME_MUSCLE_CONTRACTION").sort_values(ascending=False, kind="stable").index]
prot = sel[sel["mean_nes"] < 0].sort_values("mean_nes", ascending=False)
rows = pd.concat([risk.assign(y=[-i for i in range(len(risk))], color=RISK),
                  prot.assign(y=[-(len(risk) + i) for i in range(len(prot))],
                              color=PROTECTIVE)])
print("c: %d positive, %d negative" % (len(risk), len(prot)))
print(rows[["label", "NES_TelAviv", "pval_TelAviv", "NES_Oxford",
            "pval_Oxford"]].to_string(index=False))

fig, ax = plt.subplots(figsize=C_PANEL)
ax.axvline(0, color="0.6", lw=0.6, zorder=1)
for _, rr in rows.iterrows():
    ax.plot([rr["NES_TelAviv"], rr["NES_Oxford"]], [rr["y"], rr["y"]],
            color=rr["color"], lw=0.8, zorder=2)
    ax.plot(rr["NES_TelAviv"], rr["y"], "o", ms=3.5, color=rr["color"], zorder=3)
    ax.plot(rr["NES_Oxford"], rr["y"], "o", ms=3.5, markerfacecolor="white",
            markeredgecolor=rr["color"], markeredgewidth=0.8, zorder=3)
ax.set_yticks(rows["y"])
ax.set_yticklabels(rows["label"])
ax.set_ylim(min(rows["y"]) - 0.7, 0.7)
ax.set_xlim(-2.6, 2.6)
ax.set_xticks(range(-2, 3))
ax.set_xlabel("NES", fontsize=FONT)
ax.tick_params(axis="both", labelsize=FONT)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=3.5, color="0.3", label="Tel Aviv"),
                   Line2D([], [], marker="o", ls="", ms=3.5, markerfacecolor="white",
                          markeredgecolor="0.3", markeredgewidth=0.8, label="Oxford")],
          loc="lower right", handletextpad=0.2, borderpad=0.2, fontsize=FONT - 1)
fig.tight_layout()
pdf_c = save(fig, "panel_c_replicated_pathways_dumbbell")
rows.drop(columns=["color"]).to_csv(
    os.path.join(OUTDIR, "panel_c_plotted_order.csv"), index=False)

# ---------------------------------------------------------------- assemble
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assemble_figure_5 import assemble  # noqa: E402  (same assembler as 10 Nov)

assemble({"a": pdf_a, "b": pdf_b, "c": pdf_c}, [["a", "b"], ["c"]],
         OUTDIR, "figure_5_final_data")
