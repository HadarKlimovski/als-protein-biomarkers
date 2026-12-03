"""
pooled_hr_forest_tlv_oxford.py  --  pooled Tel Aviv + Oxford hazard ratios
==========================================================================
Inverse-variance meta-analysis of the age+sex adjusted per-SD Cox hazard
ratios for GSN, IGFBP2 and MEGF10, from the two Figure 2 screens:

  Tel Aviv  results/univariate_cox_adj2_age_sex_cv5_TLV351_overlap630.csv
            (DIA-MS, n = 351, 320 deaths)
  Oxford    oxford/univariate_cox_adj2_OXF_cv5(in).csv
            (Olink NPX, n = 377, 256 deaths)

Both are Cox(time ~ protein_z + age_onset + sex), protein z-scored within its
own cohort, so the pooled HR is per 1 SD within each platform. Pooling is on
summary statistics (beta, SE); no Oxford patient-level data exist here.

Primary: fixed-effect (common-effect) inverse variance. Heterogeneity:
Cochran's Q and I^2. Sensitivity: DerSimonian-Laird random effects - with two
cohorts tau^2 is barely estimable, so it is reported, not plotted.

Output:
    figure_2_adjusted/results/pooled_hr_tlv_oxford_adj2.csv
    figure_2_adjusted/figures/forest_pooled_tlv_oxford_adj2.{pdf,png}
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
REV = os.path.join(ROOT, "proteomics/revisions")
HERE = os.path.dirname(os.path.abspath(__file__))

TLV_CSV = os.path.join(HERE, "results",
                       "univariate_cox_adj2_age_sex_cv5_TLV351_overlap630.csv")
OXF_CSV = os.path.join(REV, "oxford", "univariate_cox_adj2_OXF_cv5(in).csv")
STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "style", "nature_medicine.mplstyle")
RESDIR = os.path.join(HERE, "results")
FIGDIR = os.path.join(HERE, "figures")

PROTEINS = ["GSN", "IGFBP2", "MEGF10"]

RISK_COLOR = "#BC4D43"
PROTECTIVE_COLOR = "#2f7e85"
REFLINE_COLOR = "0.4"
FS = 6


def _ci(beta, se):
    return np.exp(beta), np.exp(beta - 1.96 * se), np.exp(beta + 1.96 * se)


def meta(b: np.ndarray, se: np.ndarray) -> dict:
    """Fixed-effect and DerSimonian-Laird pooling of log hazard ratios."""
    w = 1.0 / se ** 2
    b_fe = np.sum(w * b) / np.sum(w)
    se_fe = np.sqrt(1.0 / np.sum(w))
    q = float(np.sum(w * (b - b_fe) ** 2))
    k = len(b)
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    tau2 = max(0.0, (q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))
    w_re = 1.0 / (se ** 2 + tau2)
    b_re = np.sum(w_re * b) / np.sum(w_re)
    se_re = np.sqrt(1.0 / np.sum(w_re))
    return {"beta_fe": b_fe, "se_fe": se_fe,
            "p_fe": 2 * norm.sf(abs(b_fe / se_fe)),
            "Q": q, "p_Q": float(chi2.sf(q, k - 1)), "I2": i2, "tau2": tau2,
            "beta_re": b_re, "se_re": se_re,
            "p_re": 2 * norm.sf(abs(b_re / se_re))}


def load(path: str, label: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[d["protein"].isin(PROTEINS)].set_index("protein")
    missing = set(PROTEINS) - set(d.index)
    assert not missing, f"{label}: missing {missing}"
    return d[["n", "events", "coef", "se", "p"]]


def pooled_table() -> pd.DataFrame:
    """Per-cohort and pooled HRs, one row per protein."""
    tlv = load(TLV_CSV, "Tel Aviv")
    oxf = load(OXF_CSV, "Oxford")

    rows = []
    for p in PROTEINS:
        b = np.array([tlv.loc[p, "coef"], oxf.loc[p, "coef"]], float)
        se = np.array([tlv.loc[p, "se"], oxf.loc[p, "se"]], float)
        m = meta(b, se)
        rec = {"protein": p}
        for tag, src in (("TLV", tlv), ("OXF", oxf)):
            hr, lo, hi = _ci(src.loc[p, "coef"], src.loc[p, "se"])
            rec.update({f"{tag}_n": int(src.loc[p, "n"]),
                        f"{tag}_events": int(src.loc[p, "events"]),
                        f"{tag}_HR": hr, f"{tag}_lo95": lo, f"{tag}_hi95": hi,
                        f"{tag}_p": float(src.loc[p, "p"])})
        for tag in ("fe", "re"):
            hr, lo, hi = _ci(m[f"beta_{tag}"], m[f"se_{tag}"])
            rec.update({f"pooled_{tag}_HR": hr, f"pooled_{tag}_lo95": lo,
                        f"pooled_{tag}_hi95": hi, f"pooled_{tag}_p": m[f"p_{tag}"]})
        rec.update({"Q": m["Q"], "p_Q": m["p_Q"], "I2": m["I2"], "tau2": m["tau2"]})
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    os.makedirs(RESDIR, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)
    res = pooled_table()
    res.to_csv(os.path.join(RESDIR, "pooled_hr_tlv_oxford_adj2.csv"), index=False)

    for _, r in res.iterrows():
        print(f"{r.protein:7s} TLV {r.TLV_HR:.3f} ({r.TLV_lo95:.3f}-{r.TLV_hi95:.3f})  "
              f"OXF {r.OXF_HR:.3f} ({r.OXF_lo95:.3f}-{r.OXF_hi95:.3f})  "
              f"FE {r.pooled_fe_HR:.3f} ({r.pooled_fe_lo95:.3f}-{r.pooled_fe_hi95:.3f}) "
              f"p={r.pooled_fe_p:.2e}  RE {r.pooled_re_HR:.3f} "
              f"({r.pooled_re_lo95:.3f}-{r.pooled_re_hi95:.3f}) p={r.pooled_re_p:.2e}  "
              f"Q p={r.p_Q:.3f} I2={100 * r.I2:.0f}%")

    plot(res)


def plot(res: pd.DataFrame) -> None:
    """Stand-alone forest figure."""
    plt.style.use(STYLE)
    plt.rcParams.update({"font.size": FS, "axes.labelsize": FS,
                         "xtick.labelsize": FS, "ytick.labelsize": FS})
    n = 4 * len(res)
    fig, ax = plt.subplots(figsize=(3.35, 0.2 * n + 0.6))
    plot_pooled_forest(ax, res)
    out = os.path.join(FIGDIR, "forest_pooled_tlv_oxford_adj2")
    fig.savefig(out + ".pdf", dpi=400, bbox_inches="tight")
    fig.savefig(out + ".png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.pdf / .png")


def plot_pooled_forest(ax, res: pd.DataFrame = None, fs: float = FS) -> None:
    """Draw the Tel Aviv / Oxford / pooled forest into `ax`.

    Also used by _assemble_fig2_revision.py as Figure 2 panel d.
    """
    if res is None:
        res = pooled_table()
    entries = []   # (label, HR, lo, hi, p, kind) ; kind: header/cohort/pooled
    for _, r in res.iterrows():
        entries.append((r.protein, None, None, None, None, "header"))
        entries.append(("Tel Aviv", r.TLV_HR, r.TLV_lo95, r.TLV_hi95, r.TLV_p, "cohort"))
        entries.append(("Oxford", r.OXF_HR, r.OXF_lo95, r.OXF_hi95, r.OXF_p, "cohort"))
        entries.append(("Pooled", r.pooled_fe_HR, r.pooled_fe_lo95,
                        r.pooled_fe_hi95, r.pooled_fe_p, "pooled"))
    n = len(entries)

    header_idx = []
    for i, (lbl, hr, lo, hi, p, kind) in enumerate(entries):
        y = n - 1 - i
        if kind == "header":
            header_idx.append(i)
            continue
        col = RISK_COLOR if hr > 1 else PROTECTIVE_COLOR
        if p >= 0.05:
            alpha = 0.4
        else:
            alpha = 1.0 if kind == "pooled" else 0.7
        ax.plot([lo, hi], [y, y], color=col, lw=0.9, alpha=alpha, zorder=3)
        ax.plot([hr], [y], marker="o",
                markerfacecolor=col, markeredgecolor=col, markeredgewidth=0.9,
                markersize=3.5, alpha=alpha, zorder=4)
        ax.text(1.02, y, f"{hr:.2f} ({lo:.2f}–{hi:.2f})",
                transform=ax.get_yaxis_transform(), fontsize=fs,
                va="center", ha="left")

    ax.axvline(1.0, color=REFLINE_COLOR, ls="--", lw=0.6, zorder=1)
    for i in header_idx[1:]:
        ax.axhline(n - 1 - i + 0.6, color="0.88", lw=0.4, zorder=0)

    ax.set_xscale("log")
    ax.set_xlim(0.55, 1.75)
    ax.set_xticks([0.6, 0.8, 1.0, 1.25, 1.6])
    ax.set_xticklabels(["0.6", "0.8", "1.0", "1.25", "1.6"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(range(n))
    ax.set_yticklabels([e[0] for e in entries][::-1], fontsize=fs)
    for i in header_idx:
        ax.get_yticklabels()[n - 1 - i].set_fontweight("bold")
    ax.set_ylim(-0.7, n - 0.3)
    # column header sits on the first protein's header row
    ax.text(1.02, n - 1, "HR (95% CI)", transform=ax.get_yaxis_transform(),
            fontsize=fs, va="center", ha="left")
    ax.set_xlabel("Hazard ratio per SD (95% CI)", fontsize=fs)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=fs)


if __name__ == "__main__":
    main()
