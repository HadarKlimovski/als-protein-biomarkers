# -*- coding: utf-8 -*-
"""Cross-cohort pathway enrichment figure (a, b, c) on the FINAL 2026-11-11 GSEA tables.
Inputs read by absolute path; no GSEA is rerun. Immune regex frozen (copied verbatim).
Panel c redundancy rule: see README.md. UK English."""
import math
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

ROOT = os.environ.get("GSEA_ROOT", os.getcwd())  # folder holding GSEA/ and figures_positive/, see README
RES = ROOT + "/GSEA/results/rerun_final_20261111/"
OUT = ROOT + "/figures_positive/Fig_pathway_enrichment_final_20261111/"
TEL = RES + "gsea_TEL_full_M0.csv"
OXF = RES + "gsea_OXF_full_M0.csv"
SHF = ROOT + "/GSEA/results/survival_gsea_fresh_SHF/gsea_SHF_survival_M1.csv"

IMMUNE_KW = ("IMMUNE", "INFLAMMAT", "NEUTROPHIL", "CYTOKINE", "INTERLEUKIN", "COMPLEMENT",
             "TOLL", "MACROPHAG", "MICROGLI", "PHAGOCYT", "LEUKOCYTE", "INNATE",
             "CHEMOKINE", "INTERFERON")


def is_immune(p):
    return any(k in p for k in IMMUNE_KW) and p != "GOBP_CYTOKINESIS"


CONTAIN = 0.80   # share of a term's leading-edge genes (Tel Aviv union Oxford) found in a kept term
JACCARD = 0.70   # near-identical leading edges

LW = 0.5
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": LW,
    "xtick.major.width": LW, "ytick.major.width": LW, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.labelsize": 7, "pdf.fonttype": 42,
})
BROWN, ORANGE, GREY, LGREY = "#8B4513", "#E8832A", "#8C8C8C", "#C8C8C8"
RED, TEAL = "#BC4D43", "#2f7e85"
REN = {"NES_T": "NES_TelAviv", "pval_T": "pval_TelAviv", "padj_T": "padj_TelAviv",
       "NES_O": "NES_Oxford", "pval_O": "pval_Oxford", "padj_O": "padj_Oxford"}


def load(p):
    d = pd.read_csv(p).dropna(subset=["NES", "pval"])
    d = d[np.isfinite(d.NES)]
    return d.set_index("pathway")


t, o, s = load(TEL), load(OXF), load(SHF)

# ---- panel a
sh = t.join(o, lsuffix="_T", rsuffix="_O", how="inner")
sh["immune"] = [is_immune(p) for p in sh.index]
r, rp = stats.pearsonr(sh.NES_T, sh.NES_O)
sh[["immune", "NES_T", "pval_T", "padj_T", "NES_O", "pval_O", "padj_O"]].rename(columns=REN).to_csv(
    OUT + "panel_a_NES_TelAviv_vs_Oxford.csv")

# ---- panel b
rows = []
for name, d in (("Tel Aviv (MS)", t), ("Oxford (Olink)", o), ("Sheffield (Olink)", s)):
    msk = np.array([is_immune(p) for p in d.index])
    im, ni = d[msk].NES, d[~msk].NES
    a, b, c_, e = (im > 0).sum(), (im <= 0).sum(), (ni > 0).sum(), (ni <= 0).sum()
    orr, pf = stats.fisher_exact([[a, b], [c_, e]])
    se = math.sqrt(1 / a + 1 / b + 1 / c_ + 1 / e)
    rows.append(dict(cohort=name, n_immune=len(im), n_immune_pos=a, pct_immune_pos=100 * a / len(im),
                     n_nonimmune=len(ni), n_nonimmune_pos=c_, pct_nonimmune_pos=100 * c_ / len(ni),
                     OR=orr, OR_lo=math.exp(math.log(orr) - 1.96 * se), OR_hi=math.exp(math.log(orr) + 1.96 * se),
                     fisher_P=pf))
B = pd.DataFrame(rows)
B.to_csv(OUT + "panel_b_immune_proportion_positive.csv", index=False)

# ---- panel c
c = sh[(sh.pval_T < .05) & (sh.pval_O < .05) & (np.sign(sh.NES_T) == np.sign(sh.NES_O))].copy()
le = {p: set(str(t.loc[p, "leadingEdge"]).split(";")) | set(str(o.loc[p, "leadingEdge"]).split(";"))
      for p in c.index}
c["size"] = [max(t.loc[p, "size"], o.loc[p, "size"]) for p in c.index]
c["maxP"] = c[["pval_T", "pval_O"]].max(axis=1)
order = c.sort_values(["size", "maxP"], ascending=[False, True]).index
kept, drop_log = [], {}
for p in order:
    hit = None
    for k in kept:
        inter = len(le[p] & le[k])
        cont, jac = inter / len(le[p]), inter / len(le[p] | le[k])
        if cont >= CONTAIN or jac >= JACCARD:
            hit = (k, cont, jac)
            break
    if hit:
        drop_log[p] = hit
    else:
        kept.append(p)
c["kept"] = [p in kept for p in c.index]
c["redundant_with"] = [drop_log[p][0] if p in drop_log else "" for p in c.index]
c["leading_edge_containment"] = [drop_log[p][1] if p in drop_log else np.nan for p in c.index]
c["leading_edge_jaccard"] = [drop_log[p][2] if p in drop_log else np.nan for p in c.index]
c.drop(columns=["immune"]).rename(columns=REN).sort_values("NES_TelAviv").to_csv(
    OUT + "panel_c_all_candidates_with_redundancy.csv")
import sys
ALL = "--all" in sys.argv  # unfiltered panel c: every P<0.05-in-both pathway, no redundancy removal
SUF = "_unfiltered" if ALL else ""
ck = (c if ALL else c[c.kept]).sort_values("NES_T")
ck.rename(columns=REN)[list(REN.values())].to_csv(OUT + "panel_c_plotted_pathways%s.csv" % SUF)
print("shared", len(sh), "r=%.3f P=%.3g" % (r, rp), "| candidates", len(c), "kept", len(ck),
      "| FDR<0.05 both (all shared):", ((sh.padj_T < .05) & (sh.padj_O < .05)).sum(),
      "| candidates with padj<0.05 in Tel Aviv / Oxford:", (c.padj_T < .05).sum(), (c.padj_O < .05).sum())
print(B.round(4).to_string())
# =====================================================================
# Plotting in the ORIGINAL manuscript layout (image in the manuscript Google Doc, 2026-11):
#   top row:  a  Tel Aviv vs Oxford NES scatter, four labelled immune pathways, one circled
#             b  forest plot of the within-cohort immune vs non-immune odds ratio (95% CI)
#   bottom:   c  full-width dot plot, P < 0.05 in both cohorts with concordant direction
# Flags: --all     panel c unfiltered (no redundancy removal)
#        --shf     add Sheffield as a third row in panel b
# US spelling for pathway names, as in the original figure.
SHF_ROW = "--shf" in sys.argv
SUF = ("_unfiltered" if ALL else "") + ("_with_sheffield" if SHF_ROW else "")


def pretty_us(p):
    for pre in ("GOBP_", "REACTOME_", "KEGG_"):
        if p.startswith(pre):
            p = p[len(pre):]
    p = p.replace("_", " ").lower().capitalize()
    for a_, b_ in (("nf kappab", "NF-\u03baB"), ("Mapk", "MAPK"), ("mapk", "MAPK"), ("tlr", "TLR"),
                   ("Tumor necrosis factor mediated", "Tumor necrosis factor-mediated"),
                   ("cell cell", "cell-cell"), ("Cell cell", "Cell-cell"), ("elastic fibres", "elastic fibres")):
        p = p.replace(a_, b_)
    return p


ck = ck.assign(mean_NES=(ck.NES_T + ck.NES_O) / 2).sort_values("mean_NES")
n_c = len(ck)
TOP_IN, GAP_IN, BOT_IN, ROW_IN = 2.35, 0.95, 0.42, 0.16
H = 0.15 + TOP_IN + GAP_IN + ROW_IN * n_c + BOT_IN
fig = plt.figure(figsize=(7.2, H))
top_h = TOP_IN / H
gap = GAP_IN / H
bot_c = BOT_IN / H
top_y0 = 1 - 0.15 / H - top_h

# ---- a
ax = fig.add_axes([0.075, top_y0, 0.39, top_h])
ni_, im_ = sh[~sh.immune], sh[sh.immune]
ax.axhline(0, color=GREY, lw=0.8, zorder=1)
ax.axvline(0, color=GREY, lw=0.8, zorder=1)
ax.scatter(ni_.NES_T, ni_.NES_O, s=4, c=LGREY, lw=0, zorder=2, label="Non-immune (n=%s)" % format(len(ni_), ","))
ax.scatter(im_.NES_T, im_.NES_O, s=9, c="#A0522D", lw=0, zorder=3, label="Immune-related (n=%d)" % len(im_))
LAB = [("GOBP_POSITIVE_REGULATION_OF_INFLAMMATORY_RESPONSE", "Positive regulation of\ninflammatory response", (-0.45, 2.15), "center", True),
       ("REACTOME_CYTOKINE_SIGNALING_IN_IMMUNE_SYSTEM", "Cytokine signaling", (1.75, 2.2), "center", False),
       ("GOBP_ACTIVATION_OF_INNATE_IMMUNE_RESPONSE", "Innate immune activation", (1.05, 0.18), "center", False),
       ("GOBP_NEUTROPHIL_MIGRATION", "Neutrophil migration", (1.68, -0.18), "center", False)]
for pw, txt, xy, ha, circ in LAB:
    if pw not in sh.index:
        continue
    px, py = sh.loc[pw, "NES_T"], sh.loc[pw, "NES_O"]
    ax.annotate(txt, xy=(px, py), xytext=xy, ha=ha, va="center", fontsize=6.3, fontweight="bold",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.45", shrinkA=1, shrinkB=2), zorder=5)
    if circ:
        ax.scatter([px], [py], s=55, facecolors="none", edgecolors="black", linewidths=0.8, zorder=6)
ax.set_xlim(-2.5, 2.5)
ax.set_ylim(-2.5, 2.5)
ax.set_xlabel("NES, Tel Aviv")
ax.set_ylabel("NES, Oxford")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=6.3, handletextpad=0.2, markerscale=1.6, borderaxespad=0.1)

# ---- b
axb = fig.add_axes([0.6, top_y0, 0.385, top_h])
Bp = B if SHF_ROW else B[~B.cohort.str.startswith("Sheffield")]
Bp = Bp.reset_index(drop=True)     # row 0 = Tel Aviv at the bottom, Oxford above, as in the original
ypos = np.arange(len(Bp))
axb.axvline(1, color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
for i, rr in Bp.iterrows():
    axb.hlines(i, rr.OR_lo, rr.OR_hi, color="#A0522D", lw=1.2, zorder=2)
    axb.scatter(rr.OR, i, s=26, c="#A0522D", zorder=3, lw=0)
    m, e = ("%.0e" % rr.fisher_P).split("e")
    axb.text(5.85, i, "P = %se%s" % (m, e), va="center", ha="left", fontsize=6.3)
axb.set_yticks(ypos)
axb.set_yticklabels([c.split(" (")[0] for c in Bp.cohort], fontsize=7)
axb.tick_params(axis="y", length=0, pad=6)
axb.set_ylim(-0.6, len(Bp) - 0.4)
axb.set_xlim(0.8, 6.9)
axb.set_xticks([1, 2, 3, 4, 5, 6])
axb.set_xlabel("Odds ratio, immune vs non-immune")
axb.spines[["top", "right", "left"]].set_visible(False)

# ---- c
c_h = ROW_IN * n_c / H
axc = fig.add_axes([0.42, bot_c, 0.565, c_h])
y = np.arange(n_c)
col = [RED if v > 0 else TEAL for v in ck.NES_T]
for yi, (a1, a2), cc in zip(y, zip(ck.NES_T, ck.NES_O), col):
    axc.hlines(yi, a1, a2, color=cc, lw=0.9, zorder=1)
axc.scatter(ck.NES_T, y, s=22, c=col, zorder=3, lw=0.8, edgecolors=col)
axc.scatter(ck.NES_O, y, s=22, facecolors="white", edgecolors=col, linewidths=0.9, zorder=3)
axc.axvline(0, color=GREY, lw=0.8, zorder=0)
axc.set_yticks(y)
axc.set_yticklabels([pretty_us(p) for p in ck.index], fontsize=7)
axc.set_xlim(-2.6, 2.6)
axc.set_xticks([-2, -1, 0, 1, 2])
axc.set_xlabel("NES")
axc.set_ylim(-0.6, n_c - 0.4)
axc.spines[["top", "right"]].set_visible(False)
axc.legend(handles=[Line2D([], [], marker="o", ls="", ms=4.5, mfc="0.3", mec="0.3", label="Tel Aviv"),
                    Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec="0.3", label="Oxford")],
           loc="lower right", frameon=False, fontsize=6.5, handletextpad=0.2)

fig.text(0.005, 1 - 0.02 / H, "a", fontsize=11, fontweight="bold", va="top")
fig.text(0.53, 1 - 0.02 / H, "b", fontsize=11, fontweight="bold", va="top")
fig.text(0.005, bot_c + c_h + 0.3 / H, "c", fontsize=11, fontweight="bold", va="top")
for ext in ("png", "pdf"):
    fig.savefig(OUT + "Fig_pathway_enrichment_original_layout%s.%s" % (SUF, ext),
                dpi=300 if ext == "png" else None, facecolor="white")
print("saved", OUT + "Fig_pathway_enrichment_original_layout%s.png" % SUF)
