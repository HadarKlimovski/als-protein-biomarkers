"""Assemble Figure 6 (UK Biobank): disease comparison (a), pre-diagnosis
changepoints (b) and tertile case-control boxes (c), one full-width row each.

Uses the page layout of assemble_figure_5.py; source PDFs are placed unchanged.
"""

import os
import sys

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figure_5"))
from assemble_figure_5 import assemble  # noqa: E402

SRCDIR = os.path.join(ROOT, "proteomics/revisions/Andrew_analysis/ukbb")
OUTDIR = os.path.join(ROOT, "proteomics/revisions/figure_6")

PANELS = {
    "a": os.path.join(OUTDIR, "ukbb_four_proteins_vs_hc.pdf"),   # HC-referenced,
    #    replaced the MND-referenced disease_comparison panel 2026-11-16
    "b": os.path.join(SRCDIR, "ukbb_four_proteins_prediagnosis.pdf"),
    "c": os.path.join(OUTDIR, "ukbb_four_proteins_tertile_boxes.pdf"),
}
ROWS = [["a"], ["b"], ["c"]]

if __name__ == "__main__":
    assemble(PANELS, ROWS, OUTDIR, "figure_6")
