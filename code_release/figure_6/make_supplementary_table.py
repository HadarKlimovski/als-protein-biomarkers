"""Supplementary table for Figure 6: UK Biobank results (panels a, b, c), one
sheet per result.

Summary statistics only - UK Biobank individual-level values (the dots in
panels a-c) are not released here.
"""


import os
import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
FIG6 = os.path.join(ROOT, "proteomics/revisions/figure_6")
UKBB = os.path.join(ROOT, "proteomics/revisions/Andrew_analysis/ukbb")
OUT = os.path.join(FIG6, "Supplementary_Table_Fig6.xlsx")

FIG_PROTEINS = ["GSN", "IGFBP2", "MEGF10", "NEFL"]

# ---------------------------------------------------------- UK Biobank, a - c
c_comp = pd.read_excel(os.path.join(UKBB, "ukbb_four_proteins_statistics.xlsx"),
                       sheet_name="Comparisons").drop(
    columns=["Label on figure", "q (BH)", "Significant (q < 0.05)"])
# Welch t-test MND vs each comparator (reproduces Andrew's P exactly), with
# BH across the four figure proteins within each comparator
pts = pd.read_csv(os.path.join(UKBB, "disease_points.csv"))
GROUP = {"HC": "HC", "AD": "Alzheimers", "Dem": "Dementia", "PD": "Parkinsons"}
comp_abbr = c_comp["Comparison"].str.replace("MND vs ", "", regex=False)
c_comp["P (Welch t-test)"] = [
    stats.ttest_ind(pts.loc[(pts["gene"] == g) & (pts["group"] == "MND"), "npx"],
                    pts.loc[(pts["gene"] == g) & (pts["group"] == GROUP[k]), "npx"],
                    equal_var=False).pvalue
    for g, k in zip(c_comp["Protein"], comp_abbr)]
c_comp["q (BH, 4 proteins)"] = np.nan
for k in GROUP:
    m = comp_abbr.eq(k)
    assert m.sum() == 4
    c_comp.loc[m, "q (BH, 4 proteins)"] = multipletests(
        c_comp.loc[m, "P (Welch t-test)"], method="fdr_bh")[1]
c_comp["Significant (q < 0.05)"] = np.where(c_comp["q (BH, 4 proteins)"] < 0.05, "yes", "no")
anova = c_comp.pop("ANOVA P (all five groups)")
c_comp["ANOVA P (all five groups)"] = anova
c_grp = pd.read_excel(os.path.join(UKBB, "ukbb_four_proteins_statistics.xlsx"),
                      sheet_name="Group summary").drop(
    columns=["n dots plotted in figure", "n outside +/-5 (clipped in figure)"])
d_cp = pd.read_excel(os.path.join(UKBB, "ukbb_prediagnosis_statistics.xlsx"),
                     sheet_name="Changepoint model").drop(
    columns=["Changepoint in source figure (days)"])
d_seg = pd.read_excel(os.path.join(UKBB, "ukbb_prediagnosis_statistics.xlsx"),
                      sheet_name="Segment detail")

bins = pd.read_csv(os.path.join(FIG6, "time_bins.csv"))
e_bins = pd.DataFrame({
    "Tertile": bins["bin"],
    "Cases, n": bins["n_cases"],
    "Matched controls, n": bins["n_controls"],
    "Years before diagnosis, min": (bins["days_min"] / 365.25).round(2),
    "Years before diagnosis, max": (bins["days_max"] / 365.25).round(2),
    "Years before diagnosis, median": bins["median_years"],
})

# Andrew's workbook: Excel stored seven gene names as currency values (cell
# value 1, number format "[$DKK]0.00" for DKK1, ...). Rebuild them from the
# format code.
wb = openpyxl.load_workbook(os.path.join(FIG6, "DE_by_tertile_allproteins.xlsx"))
ws = wb.active
genes = []
for row in ws.iter_rows(min_row=3, max_col=1):
    cell = row[0]
    if cell.value == 1 and cell.number_format.startswith("[$"):
        genes.append(cell.number_format[2:cell.number_format.index("]")] + "1")
    else:
        genes.append(str(cell.value))
de = pd.read_excel(os.path.join(FIG6, "DE_by_tertile_allproteins.xlsx"), header=1)
assert len(de) == len(genes)
de["gene"] = genes
assert not de.duplicated(["gene", "bin"]).any()
n_untested = int(de["p"].isna().sum())
untested = de.loc[de["p"].isna(), ["gene", "bin"]]
de = de.dropna(subset=["p"])

# the twelve figure rows must agree with what panel c was drawn from
fig_rows = pd.read_csv(os.path.join(FIG6, "de_stats.csv"))
chk = fig_rows.merge(de, on=["gene", "bin"], suffixes=("", "_all"))
assert len(chk) == 12 and np.allclose(chk["fdr"], chk["fdr_all"])

order = {"NEAR": 0, "MID": 1, "FAR": 2}
de = de.assign(_o=de["bin"].map(order)).sort_values(["_o", "p"])
e_all = pd.DataFrame({
    "Protein": de["gene"],
    "Tertile": de["bin"],
    "Beta (NPX, case - control)": de["beta"],
    "SE": de["se"],
    "t": de["t"],
    "P": de["p"],
    "Control SD": de["control_sd"],
    "Beta per control SD": de["beta_per_control_sd"],
    "FDR (BH, within tertile)": de["fdr"],
    "Cases, n": de["n_case"],
    "Controls, n": de["n_control"],
    "Shown in panel c": np.where(de["gene"].isin(FIG_PROTEINS), "yes", ""),
}).reset_index(drop=True)
n_tested = e_all.groupby("Tertile").size().reindex(["NEAR", "MID", "FAR"])
n_sig = e_all[e_all["FDR (BH, within tertile)"] < 0.05].groupby("Tertile").size() \
    .reindex(["NEAR", "MID", "FAR"]).fillna(0).astype(int)

# ---------------------------------------------------------------------- README
SHEETS = [
    ("a_UKBB_disease_comparison", c_comp),
    ("a_UKBB_group_summary", c_grp),
    ("b_UKBB_changepoint", d_cp),
    ("b_UKBB_segments", d_seg),
    ("c_UKBB_tertile_bins", e_bins),
    ("c_UKBB_all_proteins", e_all),
]
readme = [
    ("Figure 6 supplementary table", ""),
    ("", ""),
    ("Sheet", "Content"),
    ("a_UKBB_disease_comparison",
     "Panel a. UK Biobank plasma Olink NPX: MND (n = 281) versus healthy controls, "
     "Alzheimer's disease, all-cause dementia and Parkinson's disease, for GSN, IGFBP2, "
     "MEGF10 and NEFL. P = Welch two-sample t-test, MND versus the comparator; "
     "q = Benjamini-Hochberg across the four proteins within each comparator. ANOVA P "
     "is the omnibus test across all five groups."),
    ("a_UKBB_group_summary", "Panel a. Descriptive statistics per protein and diagnosis (all participants)."),
    ("b_UKBB_changepoint",
     "Panel b. One pre-diagnosis draw per MND case (n = 259), 0.1-13.9 years before "
     "diagnosis. CROSS-SECTIONAL: a gradient between people, not a within-person "
     "trajectory. Continuous segmented regression; the changepoint is chosen by "
     "least squares. P values are by permutation (10,000 shuffles, changepoint search "
     "repeated in each); parametric P is for comparison only. Negative r = protein "
     "rises toward diagnosis."),
    ("b_UKBB_segments", "Panel b. Slope, r and P within the near and far segments."),
    ("c_UKBB_tertile_bins",
     "Panel c. Pre-diagnosis MND cases split into tertiles of time before diagnosis "
     "(FAR, MID, NEAR), each compared with its own 1:5 age- and sex-matched controls."),
    ("c_UKBB_all_proteins",
     "Panel c. Case-control difference for every protein in each tertile (%s proteins "
     "tested in NEAR/MID/FAR). Beta per control SD = beta / SD of the matched controls. "
     "FDR = Benjamini-Hochberg across all proteins within the tertile; FDR < 0.05 for "
     "%s proteins (NEAR/MID/FAR). The four proteins drawn in panel c are flagged."
     % ("/".join(map(str, n_tested)), "/".join(map(str, n_sig)))),
    ("", ""),
    ("Notes", ""),
    ("UK Biobank data",
     "Summary statistics only. Individual-level UK Biobank values plotted in panels a-c "
     "are not released, in line with the UK Biobank access conditions."),
    ("Untested proteins",
     "%d protein-tertile rows had no variance and no estimate (%s); they were not "
     "tested and are not counted in the FDR."
     % (n_untested, ", ".join(sorted(set(untested["gene"]))))),
]
readme_df = pd.DataFrame(readme, columns=["Item", "Detail"])

# ------------------------------------------------------------------------ write
with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
    readme_df.to_excel(xw, sheet_name="README", index=False, header=False)
    for name, df in SHEETS:
        df.to_excel(xw, sheet_name=name, index=False)

wb = openpyxl.load_workbook(OUT)
bold = Font(bold=True)
ws = wb["README"]
ws["A1"].font = Font(bold=True, size=12)
for row in ws.iter_rows():
    if row[0].value in ("Sheet", "Notes"):
        row[0].font = row[1].font = bold
    row[1].alignment = Alignment(wrap_text=True, vertical="top")
    row[0].alignment = Alignment(vertical="top")
ws.column_dimensions["A"].width = 28
ws.column_dimensions["B"].width = 110

for name, df in SHEETS:
    ws = wb[name]
    ws.freeze_panes = "A2"
    for cell in ws[1]:
        cell.font = bold
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for j, col in enumerate(df.columns, start=1):
        if col == "Leading edge":
            width = 60
        else:
            longest = df[col].astype(str).str.len().quantile(0.95) if len(df) else 0
            width = min(max(len(str(col)) * 0.6, longest) + 2, 55)
        ws.column_dimensions[get_column_letter(j)].width = max(width, 9)
        if pd.api.types.is_float_dtype(df[col]):
            fmt = "0.00E+00" if col.startswith(("P", "FDR", "Fisher", "q ", "ANOVA")) \
                or col.startswith("P ") or col.startswith("Mann") else "0.000"
            for cell in ws.iter_cols(min_col=j, max_col=j, min_row=2):
                for c in cell:
                    c.number_format = fmt
wb.save(OUT)

for name, df in SHEETS:
    print("%-28s %5d rows" % (name, len(df)))
print("tested per tertile:", n_tested.to_dict(), " FDR<0.05:", n_sig.to_dict())
print("saved:", OUT)
