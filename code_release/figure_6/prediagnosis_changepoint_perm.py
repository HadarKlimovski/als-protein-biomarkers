"""
Changepoint ("knee") fit for plasma NPX against time before diagnosis, with a
permutation P value that accounts for the knee search.

The problem this solves: the knee is chosen from the same data, and the near /
far correlations are then computed inside the segments that choice created. A
parametric P for those correlations ignores the search and is anticonservative.
Here the ENTIRE procedure - knee search included - is re-run on each shuffle, so
the null distribution carries the same selection advantage as the observed fit.

Knee estimator: continuous broken-line (segmented) regression,
    y = b0 + b1*x + b2*(x - psi)+
fitted by least squares for every candidate psi on a grid, taking the psi with
the lowest RSS. Continuity is what keeps the estimate stable - two independent
lines with a free jump at the knee will instead isolate a handful of extreme
points, which is not a changepoint.

For display the two segments are then refitted as independent OLS lines and
Pearson r is taken within each, matching how the source figure was drawn.

P_perm = (1 + #{|r_perm| >= |r_obs|}) / (B + 1), one-sided on |r|.
"""

import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
DDIR = os.path.join(ROOT, "proteomics/revisions/Andrew_analysis/ukbb")

GENES = ["GSN", "IGFBP2", "MEGF10", "NEFL"]
PSI_LO_Q, PSI_HI_Q = 0.10, 0.90   # psi is searched between these quantiles of x
N_PSI = 300
N_PERM = 10000
SEED = 0


def broken_line_rss(x, y, psi_grid, pre):
    """RSS of the continuous broken-line fit at every candidate psi.

    `pre` holds the x-only prefix sums, which do not change under permutation
    of y, so they are computed once per gene rather than once per shuffle.
    """
    n, sx, sxx, idx_hi, cx, cxx = pre
    sy = y.sum()
    syy = float(y @ y)
    sxy = float(x @ y)
    cy = np.concatenate([[0.0], np.cumsum(y)])
    cxy = np.concatenate([[0.0], np.cumsum(x * y)])

    m = n - idx_hi                       # points with x > psi
    sxR = cx[n] - cx[idx_hi]
    sxxR = cxx[n] - cxx[idx_hi]
    syR = cy[n] - cy[idx_hi]
    sxyR = cxy[n] - cxy[idx_hi]

    sz = sxR - m * psi_grid
    szz = sxxR - 2 * psi_grid * sxR + m * psi_grid ** 2
    szy = sxyR - psi_grid * syR
    sxz = sxxR - psi_grid * sxR

    k = psi_grid.size
    A = np.empty((k, 3, 3))
    A[:, 0, 0] = n;   A[:, 0, 1] = sx;   A[:, 0, 2] = sz
    A[:, 1, 0] = sx;  A[:, 1, 1] = sxx;  A[:, 1, 2] = sxz
    A[:, 2, 0] = sz;  A[:, 2, 1] = sxz;  A[:, 2, 2] = szz
    b = np.stack([np.full(k, sy), np.full(k, sxy), szy], axis=1)

    A[:, 0, 0] += 1e-9
    A[:, 1, 1] += 1e-9
    A[:, 2, 2] += 1e-9
    beta = np.linalg.solve(A, b[:, :, None])[:, :, 0]
    return syy - np.einsum("ij,ij->i", beta, b)


def prep(x, psi_grid):
    n = x.size
    cx = np.concatenate([[0.0], np.cumsum(x)])
    cxx = np.concatenate([[0.0], np.cumsum(x * x)])
    idx_hi = np.searchsorted(x, psi_grid, side="right")
    return n, x.sum(), float(x @ x), idx_hi, cx, cxx


def segment_r(x, y, psi):
    """Independent OLS per side plus Pearson r, as the source figure draws it."""
    out = {}
    for name, mask in (("near", x <= psi), ("far", x > psi)):
        xs, ys = x[mask], y[mask]
        slope, inter = np.polyfit(xs, ys, 1)
        r, p = stats.pearsonr(xs, ys)
        out[name] = (slope, inter, r, p, xs.size, xs.min(), xs.max())
    return out


def main():
    pts = pd.read_csv(os.path.join(DDIR, "prediagnosis_points.csv"))
    andrew = pd.read_csv(os.path.join(DDIR, "prediagnosis_lines.csv"))

    rng = np.random.default_rng(SEED)
    rows = []

    for gene in GENES:
        sub = pts[pts["gene"] == gene].sort_values("days_before")
        x = sub["days_before"].to_numpy(float)
        y = sub["npx"].to_numpy(float)
        n = x.size

        psi_grid = np.linspace(np.quantile(x, PSI_LO_Q),
                               np.quantile(x, PSI_HI_Q), N_PSI)
        pre = prep(x, psi_grid)

        psi = float(psi_grid[np.argmin(broken_line_rss(x, y, psi_grid, pre))])
        seg = segment_r(x, y, psi)
        r_near, r_far = seg["near"][2], seg["far"][2]

        cnt_near = cnt_far = 0
        for _ in range(N_PERM):
            yp = rng.permutation(y)
            psi_p = float(psi_grid[np.argmin(
                broken_line_rss(x, yp, psi_grid, pre))])
            near_m = x <= psi_p
            rn = abs(np.corrcoef(x[near_m], yp[near_m])[0, 1])
            rf = abs(np.corrcoef(x[~near_m], yp[~near_m])[0, 1])
            cnt_near += rn >= abs(r_near)
            cnt_far += rf >= abs(r_far)

        p_near_perm = (1 + int(cnt_near)) / (N_PERM + 1)
        p_far_perm = (1 + int(cnt_far)) / (N_PERM + 1)

        a = andrew[andrew["gene"] == gene].iloc[0]
        row = {
            "gene": gene, "n_total": n,
            "knee_day": round(psi, 1),
            "knee_day_andrew": round(float(a["knee_day"]), 1),
            "n_near": seg["near"][4], "n_far": seg["far"][4],
            "slope_near": seg["near"][0], "intercept_near": seg["near"][1],
            "slope_far": seg["far"][0], "intercept_far": seg["far"][1],
            "near_x_from": seg["near"][5], "near_x_to": seg["near"][6],
            "far_x_from": seg["far"][5], "far_x_to": seg["far"][6],
            "r_near": round(float(r_near), 4), "r_far": round(float(r_far), 4),
            "P_near_parametric": seg["near"][3],
            "P_far_parametric": seg["far"][3],
            "P_near_perm": p_near_perm, "P_far_perm": p_far_perm,
        }
        rows.append(row)
        print(f"{gene:8s} knee {psi:7.1f} d (Andrew {float(a['knee_day']):7.1f})  "
              f"n {seg['near'][4]:3d}/{seg['far'][4]:3d}  "
              f"r_near {r_near:+.3f} P_t {seg['near'][3]:.2g} "
              f"P_perm {p_near_perm:.4f}  |  "
              f"r_far {r_far:+.3f} P_t {seg['far'][3]:.2g} P_perm {p_far_perm:.4f}")

    pd.DataFrame(rows).to_csv(
        os.path.join(DDIR, "prediagnosis_changepoint_stats.csv"), index=False)
    print("\nwrote prediagnosis_changepoint_stats.csv")


if __name__ == "__main__":
    main()
