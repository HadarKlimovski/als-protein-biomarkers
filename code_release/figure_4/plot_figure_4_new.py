"""Figure 4 (12 November 2026 package): internal and external validation of the
three-protein model, redrawn from Marcel's source_data CSVs.

a  Internal validation, gain over the baseline model. Three sections (Tel Aviv
   over clinical, Oxford over clinical, Oxford over clinical + NfL) x four rows
   (+ GSN, + IGFBP2, + MEGF10, all three) x three columns (delta C-index,
   delta AUC at 2 years, reduction in integrated Brier score 6-36 months).
   Point = gain of the out-of-fold predictions (5 x 20-fold CV); coloured bar =
   bootstrap 95% CI (1,000 resamples). The 95% permutation range of the gain
   (1,000 permutations inside the training folds) is not drawn; it is written to
   _values.csv and still enters the axis limits;
   p = permutation p, floor 1/1001 -> shown as p = 1 x 10^-3. Dashed line = no gain,
   "baseline" = value of the model without the proteins.
b  External validation, absolute values of the frozen models applied unchanged
   in the other cohort. Open = frozen clinical model, filled = frozen model with
   the three proteins, bars = bootstrap 95% CI, p = two-sided paired bootstrap p
   (1,000 resamples) with the +1 correction, 2 (k + 1) / 1,001, where the stored
   p = 2 k / 1,000. Figure and _values.csv both carry the corrected p.
c  Kaplan-Meier survival from sampling, Tel Aviv model in Oxford, by Tel Aviv
   tertile cutoffs, with the three-group log-rank test (df = 2, whole follow-up).

Colour = cohort the data come from: Tel Aviv #4A6F8F, Oxford #3F7F52.
Titling: a = Internal validation, b = External validation, next to the panel letter;
each section headed by its cohort (a) or by model -> target cohort (b); c is headed
"Tel Aviv model -> Oxford" and is centred on the page, with the grouping rule top right. Metric names sit under the x axis.
Nature Medicine spec: 180 mm wide, Arial, labels 7 pt, panel letters 8 pt.

Input:  figure_5/fig4_new/Klimovski_fig4_new/source_data/*.csv (Marcel, 12 Nov)
Output: proteomics/revisions/figure_4/figure_4_new.{pdf,png} + _values.csv
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "style", "nature_medicine.mplstyle")
SRC = (ROOT + "/proteomics/"
       "revisions/figure_4/fig4_new/Klimovski_fig4_new/source_data")
OUTDIR = os.path.join(ROOT, "proteomics/revisions/figure_4")

TEL, OXF = "#4A6F8F", "#3F7F52"
KM = ["#5B8DB8", "#D9A441", "#B5483A"]
LAB_PT, TICK_PT, SMALL_PT, LETTER = 7, 6.5, 6, 8    # panel letters 8 pt
P_PT, KM_PT, RULE_PT = 5.8, 7, 7.5                  # p values, KM text, grouping rule
# left edge of the p column (axes fraction): one line through a and b, clear of the bars
P_X = {"C": 0.777, "AUC_24": 0.848, "IBS": 0.769}

plt.style.use(STYLE)
for f in ("arial.ttf", "arialbd.ttf"):
    p = os.path.join(os.environ.get("ARIAL_DIR", ""), f)
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42})

# ------------------------------------------------------------------ data
A = pd.read_csv(os.path.join(SRC, "panel_a_internal.csv"))
B = pd.read_csv(os.path.join(SRC, "panel_b_external.csv"))
KMC = pd.read_csv(os.path.join(SRC, "panel_c_d_km_curves.csv"))
RISK = pd.read_csv(os.path.join(SRC, "panel_c_d_at_risk.csv"))
GRP = pd.read_csv(os.path.join(SRC, "panel_c_d_groups.csv"))

SETS = ["GSN", "IGFBP2", "MEGF10", "GSN+IGFBP2+MEGF10"]
A_SECT = [("tel", "Tel Aviv", None, TEL),
          ("oxford", "Oxford", None, OXF),
          ("oxford_nfl", "Oxford + NfL", None, OXF)]
A_MET = [("C", "Δ C-index", 0.04, 1),
         ("AUC_24", "Δ AUC at 2 years", 0.05, 1),
         ("IBS", "\u0394 Integrated Brier score\n(6–36 months)", 0.01, -1)]
B_SECT = [("oxford", "Tel Aviv model \u2192 Oxford", None, OXF),
          ("tel", "Oxford model \u2192 Tel Aviv", None, TEL)]
B_MET = [("C", "C-index", 0.05),
         ("AUC_24", "AUC at 2 years", 0.05),
         ("IBS", "Integrated Brier score\n(6–36 months)", 0.02)]
B_ROWS = [("clinical", "Clinical", False),
          ("clin_GSN_IGFBP2_MEGF10", "+ GSN + IGFBP2 + MEGF10", True)]


def arow(sec, st, met):
    r = A[(A.sec == sec) & (A["set"] == st) & (A.metric == met)]
    assert len(r) == 1, (sec, st, met, len(r))
    return r.iloc[0]


def brow(target, config, met):
    r = B[(B.target == target) & (B.config == config) & (B.metric == met)]
    assert len(r) == 1, (target, config, met, len(r))
    return r.iloc[0]


def num(v, nd=2):
    """Nature style: no leading zero."""
    if abs(v) < 10 ** (-nd) / 2:
        return "0"
    s = ("%." + str(nd) + "f") % abs(v)
    return ("-" if v < 0 else "") + s.lstrip("0")


def pfmt(p):
    """One significant figure x 10^n below .01 (1/1001 -> 1 x 10^-3), else 3 decimals."""
    if p >= 0.01:
        return "p = " + ("%.3f" % p).lstrip("0")
    mant, exp = ("%.0e" % p).split("e")
    return "p = %s\u00d710$^{\\mathregular{%d}}$" % (mant, int(exp))


def boot_p(p, n_boot=1000):
    """Stored two-sided p = 2k/B -> 2(k + 1)/(B + 1), which is never zero."""
    k = round(p * n_boot / 2)
    return min(1.0, 2 * (k + 1) / (n_boot + 1))


def axis_range(vals, step, pad_right=0.40):
    lo, hi = min(vals), max(vals)
    span = hi - lo
    xlo, xhi = lo - 0.06 * span, hi + pad_right * span
    k0, k1 = int(np.ceil(xlo / step)), int(np.floor((xhi - 0.14 * span) / step))
    ticks = [i * step for i in range(k0, k1 + 1)]
    return (xlo, xhi), ticks


def forest_axes(fig, x, y, w, h, n, pad):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.set_ylim(-0.5, n - 0.5 + pad)
    ax.set_yticks(range(n))
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=TICK_PT, pad=1.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    return ax


# ------------------------------------------------------------------ layout (inches)
W = 7.087                                   # 180 mm
LAB = 1.45                                  # left strip: row labels only
AXW, CG = 1.70, 0.22
BLOCK = 3 * AXW + 2 * CG                    # the three metric columns together
PAN_HEAD = 0.19                             # panel heading (panel letter sits in it)
SEC_HEAD = 0.19                             # section subheading
SEC_LINE2 = 0.155                           # offset of an optional second line
CD_HEAD = SEC_HEAD + 0.16                   # header, then the letter
XTICK_H, XLAB_H = 0.22, 0.26
A_ROW, B_ROW = 0.175, 0.21
SECPAD, SECGAP = 0.10, 0.18
A_SH = 4 * A_ROW + SECPAD
B_SH = 2 * B_ROW + SECPAD
A_H = PAN_HEAD + 3 * (SEC_HEAD + A_SH) + 2 * SECGAP + XTICK_H + XLAB_H
B_H = PAN_HEAD + 2 * (SEC_HEAD + B_SH) + SECGAP + XTICK_H + XLAB_H
KM_W, KM_H = 3.15, 1.53                     # about 2:1; page stays within 247 mm
KM_LABELS = 0.65                            # risk-table labels left of the axes
KM_LEFT = (W - KM_W + KM_LABELS) / 2        # c with its labels centred on the page
AT_ROW, AT_HEAD = 0.135, 0.15
AT_H = AT_HEAD + 3 * AT_ROW
CD_H = CD_HEAD + KM_H + 0.26 + AT_H
TOP, BOT, GAP_AB, GAP_BC = 0.08, 0.10, 0.26, 0.30
H = TOP + A_H + GAP_AB + B_H + GAP_BC + CD_H + BOT


def letter(fig, lt, y, x=0.03, title=None):
    fig.text(x / W, y / H, lt, fontsize=LETTER, fontweight="bold", ha="left", va="top")
    if title:
        fig.text((x + 0.15) / W, (y - 0.005) / H, title, fontsize=LAB_PT,
                 fontweight="bold", ha="left", va="top")


def sec_title(fig, xc, y, bold, light=None):
    fig.text(xc / W, (y - 0.01) / H, bold, fontsize=LAB_PT, fontweight="bold",
             ha="center", va="top")
    if light:
        fig.text(xc / W, (y - SEC_LINE2) / H, light, fontsize=LAB_PT, color="0.15",
                 ha="center", va="top")


def xlabels(fig, y, mets):
    for mi, title in enumerate(mets):
        fig.text((LAB + mi * (AXW + CG) + AXW / 2) / W, (y - 0.02) / H, title,
                 fontsize=LAB_PT, ha="center", va="top", linespacing=1.35)


def main():
    fig = plt.figure(figsize=(W, H))
    vals = []

    # ============================================================ a  internal
    y = H - TOP
    letter(fig, "a", y, title="Improvement over clinical")
    y -= PAN_HEAD
    xr, tk = {}, {}
    for met, _, step, sign in A_MET:
        v = [0.0]
        for sec, _, _, _ in A_SECT:
            for st in SETS:
                r = arow(sec, st, met)
                v += [sign * r["gain"], sign * r["lo"], sign * r["hi"],
                      sign * r["nlo"], sign * r["nhi"]]
        xr[met], tk[met] = axis_range(v, step)
    for si, (sec, sbold, slight, col) in enumerate(A_SECT):
        stitle = sbold + (", " + slight if slight else "")
        sec_title(fig, LAB + BLOCK / 2, y,
                  sbold, slight)
        y -= SEC_HEAD + A_SH
        for mi, (met, _, step, sign) in enumerate(A_MET):
            ax = forest_axes(fig, LAB + mi * (AXW + CG), y, AXW, A_SH, 4,
                             SECPAD / A_ROW)
            ax.axvline(0, color="0.45", lw=0.6, ls=(0, (3, 2)), zorder=1)
            base = arow(sec, SETS[0], met)["clinical"]
            ax.text(0 + 0.015 * (xr[met][1] - xr[met][0]), 3.5 + SECPAD / A_ROW * 0.45,
                    "baseline %.3f" % base, fontsize=SMALL_PT - 0.5, color="0.45",
                    ha="left", va="center")
            for i, st in enumerate(SETS):
                yy = 3 - i
                r = arow(sec, st, met)
                g, lo, hi = sign * r["gain"], sign * r["lo"], sign * r["hi"]
                nlo, nhi = sorted([sign * r["nlo"], sign * r["nhi"]])
                combo = st == "GSN+IGFBP2+MEGF10"
                ax.plot(sorted([lo, hi]), [yy, yy], lw=1.5 if combo else 1.2, color=col,
                        zorder=3, solid_capstyle="butt")
                ax.plot(g, yy, "o", ms=5.2 if combo else 4.3, color=col,
                        markeredgewidth=0, zorder=4)
                ax.text(P_X[met], (yy + 0.5) / (4 + SECPAD / A_ROW), pfmt(r["pn"]),
                        transform=ax.transAxes, fontsize=P_PT, color="0.48",
                        ha="left", va="center")
                vals.append(dict(panel="a " + stitle,
                                 model="+ " + st.replace("+", " + "), metric=met,
                                 baseline=base, value=r["with_proteins"], gain=g,
                                 lo=min(lo, hi), hi=max(lo, hi), null_lo=nlo,
                                 null_hi=nhi, p=r["pn"], permuted=r["nsrc"]))
            ax.set_xlim(xr[met])
            ax.set_xticks(tk[met])
            ax.set_xticklabels([num(t, 2) for t in tk[met]] if si == len(A_SECT) - 1
                               else [])
            ax.set_yticklabels(["+ " + s.replace("+", " + ") for s in SETS][::-1]
                               if mi == 0 else [], fontsize=LAB_PT)
        y -= SECGAP
    y += SECGAP - XTICK_H
    xlabels(fig, y, [m[1] for m in A_MET])
    y -= XLAB_H

    # ============================================================ b  external
    y -= GAP_AB
    letter(fig, "b", y, title="External validation")
    y -= PAN_HEAD
    xrb, tkb = {}, {}
    for met, _, step in B_MET:
        v = []
        for tgt, _, _, _ in B_SECT:
            for cfg, _, _ in B_ROWS:
                r = brow(tgt, cfg, met)
                v += [r["estimate"], r["lo"], r["hi"]]
        xrb[met], tkb[met] = axis_range(v, step, pad_right=0.34)
    for si, (tgt, sbold, slight, col) in enumerate(B_SECT):
        stitle = sbold + (", " + slight if slight else "")
        sec_title(fig, LAB + BLOCK / 2, y,
                  sbold, slight)
        y -= SEC_HEAD + B_SH
        for mi, (met, _, step) in enumerate(B_MET):
            ax = forest_axes(fig, LAB + mi * (AXW + CG), y, AXW, B_SH, 2,
                             SECPAD / B_ROW)
            for i, (cfg, rlab, filled) in enumerate(B_ROWS):
                yy = 1 - i
                r = brow(tgt, cfg, met)
                ax.plot([r["lo"], r["hi"]], [yy, yy], lw=1.5 if filled else 1.2,
                        color=col, zorder=3, solid_capstyle="butt")
                ax.plot(r["estimate"], yy, "o", ms=5.2 if filled else 4.5, zorder=4,
                        mfc=col if filled else "white", mec=col, mew=1.0)
                if filled:
                    ax.text(P_X[met], (yy + 0.5) / (2 + SECPAD / B_ROW), pfmt(boot_p(r["p"])),
                            transform=ax.transAxes, fontsize=P_PT, color="0.48",
                            ha="left", va="center")
                vals.append(dict(panel="b " + stitle, model=rlab,
                                 metric=met, value=r["estimate"], lo=r["lo"],
                                 hi=r["hi"], p=boot_p(r["p"]) if filled else np.nan))  # clinical row: no test
            ax.set_xlim(xrb[met])
            ax.set_xticks(tkb[met])
            ax.set_xticklabels([num(t, 2) for t in tkb[met]] if si == len(B_SECT) - 1
                               else [])
            ax.set_yticklabels([r[1] for r in B_ROWS][::-1] if mi == 0 else [],
                               fontsize=LAB_PT)
        y -= SECGAP
    y += SECGAP - XTICK_H
    xlabels(fig, y, [m[1] for m in B_MET])
    y -= XLAB_H

    # ============================================================ c  Kaplan-Meier
    y -= GAP_BC
    panels = sorted(KMC["panel"].unique())[:1]        # c only; the source also holds d
    legend_titles = ["Tel Aviv score tertiles"]
    cuts = ["fixed (Tel Aviv tertiles)"]
    sec_title(fig, KM_LEFT + KM_W / 2, y, "Tel Aviv model \u2192 Oxford")
    for pi, (pname, cut) in enumerate(zip(panels, cuts)):
        x0 = KM_LEFT
        letter(fig, "c", y - SEC_HEAD)
        ax = fig.add_axes([x0 / W, (y - CD_HEAD - KM_H) / H, KM_W / W, KM_H / H])
        sub = KMC[KMC.panel == pname]
        labs = list(pd.unique(sub.sort_values("group")["group_label"]))
        gn = GRP[GRP.cutoffs == cut].set_index("group")["n"].to_dict()
        order = ["Low", "Mid", "High"]
        for gi, lab in enumerate(labs):
            s = sub[sub.group_label == lab].sort_values("time")
            s = s[s.time <= 60]
            # pointwise 95% CI (log-log, from survfit) as a shaded band behind
            # the curve; the band is stepped so it tracks the curve exactly
            ax.fill_between(s["time"], 100 * s["lower"], 100 * s["upper"],
                            step="post", color=KM[gi], alpha=0.15, lw=0,
                            zorder=1)
            ax.step(s["time"], 100 * s["surv"], where="post", color=KM[gi], lw=1.0,
                    label=lab, zorder=3)
        g = GRP[GRP.cutoffs == cut].iloc[0]
        ax.text(0.98, 1.0, legend_titles[pi], transform=ax.transAxes, fontsize=RULE_PT,
                fontweight="bold", color="0.15", ha="right", va="top")
        # log-rank across three groups (survdiff): with df = 2, p = exp(-chi2 / 2)
        assert (GRP.cutoffs == cut).sum() == 3
        lr_p = float(g["logrank_p"])
        mant, exp = ("%.2e" % lr_p).split("e")
        ax.text(0.98, 0.885, "Log-rank \u03c7\u00b2 = %.1f, p = %s\u00d710$^{\\mathregular{%d}}$"
                % (-2 * np.log(lr_p), mant, int(exp)),
                transform=ax.transAxes, fontsize=KM_PT, color="0.25", ha="right",
                va="top")
        ax.set_xlim(-1, 61)
        ax.set_ylim(-2, 103)
        ax.set_xticks(range(0, 61, 12))
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=TICK_PT)
        ax.tick_params(axis="x", labelsize=TICK_PT, pad=1.5)
        ax.set_xlabel("Months from sampling", fontsize=LAB_PT, labelpad=1.5)
        if pi == 0:
            ax.set_ylabel("Survival", fontsize=LAB_PT, labelpad=2)
        ax.spines[["top", "right"]].set_visible(False)
        # at-risk table
        ar = RISK[RISK.panel == pname]
        yt = y - CD_HEAD - KM_H - 0.26
        axr = fig.add_axes([x0 / W, (yt - AT_H) / H, KM_W / W, AT_H / H])
        axr.set_xlim(-1, 61)
        axr.set_ylim(-3.4, 0.6)
        axr.axis("off")
        axr.text(0, 0, "Number at risk", fontsize=KM_PT, color="0.35", ha="left",
                 va="center")
        for gi, lab in enumerate(labs):
            s = ar[ar.group_label == lab]
            axr.text(-0.035, -1 - gi, lab,
                     transform=axr.get_yaxis_transform(), fontsize=KM_PT,
                     color=KM[gi], ha="right", va="center")
            for _, r in s.iterrows():
                axr.text(r["time"], -1 - gi, str(r["n_risk"]), fontsize=KM_PT,
                         color=KM[gi], ha="center", va="center")
    y -= CD_H

    out = os.path.join(OUTDIR, "figure_4_new")
    fig.savefig(out + ".pdf", dpi=400)
    fig.savefig(out + ".png", dpi=400)
    fig.savefig(out + ".jpg", dpi=400, pil_kwargs={"quality": 95})
    plt.close(fig)
    pd.DataFrame(vals).to_csv(out + "_values.csv", index=False)
    print("saved:", out + ".pdf/.png  (%.0f x %.0f mm)" % (W * 25.4, H * 25.4))
    print(pd.DataFrame(vals).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
