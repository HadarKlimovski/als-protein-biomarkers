"""
recompute_oxford_fdr_overlap630.py  --  Oxford FDR within the shared panel
==========================================================================
The Oxford screen (`cox_univariate_unadj_OXF.py`) corrects across all 4051
proteins it measured. Tel Aviv corrects across the 630 proteins the two
cohorts share. Those are different testing families, so the two FDR columns
are not comparable and the "significant in both cohorts" count depends on
which file you read it from.

This script does not refit anything. It takes the Oxford full-cohort Wald
p-values as they are and re-runs Benjamini-Hochberg over the 630 shared
proteins only, so both cohorts correct within one family.

  * Oxford effect sizes are already per 1 within-cohort SD
    (`cox_univariate_unadj_OXF.py:130`, zscore(x, x)), exactly as Tel Aviv's
    are, so `coef` and `HR_per_SD` are comparable as standardised effects.
    They are NOT comparable in absolute units: Oxford is Olink NPX, Tel Aviv
    is DIA-MS log2.

Output:
    oxford/results/univariate_cox_unadj_OXF_overlap630.csv
        the 630 shared proteins with FDR recomputed within them
        (`FDR_overlap630`), alongside Oxford's own `FDR` over 4051.

Run:
    python recompute_oxford_fdr_overlap630.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
HERE = os.path.dirname(os.path.abspath(__file__))

OXF_CSV = os.path.join(HERE, "univariate_cox_unadj_OXF_cv5(in).csv")
OVERLAP_TXT = os.path.join(
    ROOT, "proteomics/revisions/data/new _data_for_revisions/oxford",
    "overlap_630_proteins.txt")

OUTDIR = os.path.join(HERE, "results")
OUT_CSV = os.path.join(OUTDIR, "univariate_cox_unadj_OXF_overlap630.csv")


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)

    oxf = pd.read_csv(OXF_CSV)
    proteins = [ln.strip() for ln in open(OVERLAP_TXT) if ln.strip()]
    assert len(proteins) == 630, f"expected 630 proteins, got {len(proteins)}"

    missing = [p for p in proteins if p not in set(oxf["protein"])]
    assert not missing, f"shared proteins absent from Oxford file: {missing[:10]}"

    n_native = int((oxf["FDR"] < 0.05).sum())

    res = oxf[oxf["protein"].isin(proteins)].copy()
    assert len(res) == 630, f"expected 630 rows, got {len(res)}"

    ok = res["p"].notna()
    res["FDR_overlap630"] = np.nan
    res.loc[ok, "FDR_overlap630"] = multipletests(
        res.loc[ok, "p"], method="fdr_bh")[1]
    res["sig_FDR05_overlap630"] = res["FDR_overlap630"] < 0.05

    res = res.sort_values("p").reset_index(drop=True)
    res.to_csv(OUT_CSV, index=False)

    print(f"Oxford proteins tested:            {len(oxf)}")
    print(f"  FDR < 0.05 across all {len(oxf)}:    {n_native}")
    print(f"shared panel:                      {len(res)}")
    print(f"  FDR < 0.05 within the 630:       "
          f"{int(res['sig_FDR05_overlap630'].sum())}")
    print(f"  (of Oxford's own {len(oxf)}-wide hits, "
          f"{int((res['FDR'] < 0.05).sum())} fall in the shared panel)")
    print(f"\nwritten: {OUT_CSV}")

    cols = ["protein", "HR_per_SD", "HR_lo95", "HR_hi95", "p", "FDR",
            "FDR_overlap630", "C_protein_cv5", "direction"]
    print("\n--- top 20 by p ---")
    print(res.head(20)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
