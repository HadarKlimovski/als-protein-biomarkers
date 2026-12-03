"""Assemble Figure 5 (immune pathways): NES scatter (a) and immune-enrichment
% positive-NES bars, three cohorts (b) side by side, then the replicated-pathway dumbbell (c) across
the full width.

Source PDFs are placed unchanged, at 1:1.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "style", "nature_medicine.mplstyle")
SRCDIR = os.path.join(ROOT, "proteomics/revisions/Andrew_analysis/ukbb")
OUTDIR = os.path.join(ROOT, "proteomics/revisions/figure_5")
SUFFIX = os.environ.get("FIG5_SUFFIX", "")   # colour variant, e.g. "_pink"
OUTNAME = "figure_5" + SUFFIX

PANELS = {
    "a": os.path.join(SRCDIR, "immune_pathway_nes_telaviv_oxford" + SUFFIX + ".pdf"),
    # b: % pathways with positive NES, three cohorts (replaced the odds-ratio
    #    forest 2026-11-10; NES box-plot version tried and dropped)
    "b": os.path.join(OUTDIR, "immune_pathway_positive_bars" + SUFFIX + ".pdf"),
    "c": os.path.join(OUTDIR, "replicated_pathways/replicated_pathways_dumbbell.pdf"),
}
ROWS = [["a", "b"], ["c"]]

# Springer Nature page limits: 183 mm double-column width; 170 mm height
# leaves room for the legend under the figure
MM = 72.0 / 25.4
MAX_W = 183.0 * MM
MAX_H = 170.0 * MM

MARGIN_Y = 4.0      # top and bottom only; width is set by the journal limit
LETTER_H = 10.0     # space reserved above each row for its panel letter
ROW_GAP = 8.0
COL_GAP = 22.0


def assemble(panels, rows, outdir, outname):
    pages = {}
    for k, f in panels.items():
        p = PdfReader(f).pages[0]
        box = p.mediabox
        pages[k] = (p, float(box.width), float(box.height),
                    float(box.left), float(box.bottom))
        print("%s  %-46s %6.1f x %6.1f pt" % (k, os.path.basename(f), box.width, box.height))

    row_h = [max(pages[k][2] for k in r) for r in rows]
    row_w = [sum(pages[k][1] for k in r) + COL_GAP * (len(r) - 1) for r in rows]
    content_w = max(row_w)
    content_h = sum(LETTER_H + h for h in row_h) + ROW_GAP * (len(rows) - 1)

    # uniform scale so the assembled content fits the 183 mm column
    scale = min(1.0, MAX_W / content_w)
    W = MAX_W
    H = content_h * scale + 2 * MARGIN_Y
    print("scale %.4f" % scale)
    print("page %.1f x %.1f pt  (%.1f x %.1f mm; limits %.1f x %.1f mm)"
          % (W, H, W / MM, H / MM, MAX_W / MM, MAX_H / MM))
    if H > MAX_H:
        print("WARNING: page is taller than the %.0f mm limit" % (MAX_H / MM))

    # laid out at native size top-down, then scaled as a block onto the page;
    # panels in a row are vertically centred on the row
    native = {}
    top = content_h
    for r, h in zip(rows, row_h):
        y = top - LETTER_H - h
        x = 0.0
        for k in r:
            native[k] = (x, y + (h - pages[k][2]) / 2)
            x += pages[k][1] + COL_GAP
        top = y - ROW_GAP
    placement = {k: (x * scale, MARGIN_Y + y * scale) for k, (x, y) in native.items()}

    # panel letters drawn on their own transparent page, then overlaid
    plt.style.use(STYLE)
    fig = plt.figure(figsize=(W / 72, H / 72))
    fig.patch.set_alpha(0)
    for k, (x, y) in placement.items():
        fig.text(x / W, (y + pages[k][2] * scale + 2) / H, k,
                 fontsize=10, fontweight="bold", ha="left", va="bottom")
    letters_path = os.path.join(outdir, ".panel_letters.pdf")
    fig.savefig(letters_path, transparent=True)
    plt.close(fig)

    writer = PdfWriter()
    base = writer.add_blank_page(width=W, height=H)
    for k in [k for r in rows for k in r]:
        page, w, h, left, bottom = pages[k]
        x, y = placement[k]
        # shift the source so its own mediabox origin lands at (x, y)
        base.merge_transformed_page(
            page,
            Transformation().translate(-left, -bottom).scale(scale).translate(x, y))
        print("placed %s at (%.1f, %.1f)" % (k, x, y))

    base.merge_page(PdfReader(letters_path).pages[0])
    base.mediabox = RectangleObject((0, 0, W, H))

    out = os.path.join(outdir, outname + ".pdf")
    with open(out, "wb") as fh:
        writer.write(fh)
    os.remove(letters_path)
    print("saved:", out)

    # PNG preview at 400 dpi, for looking at quickly; the PDF is the deliverable.
    # Rendered with pymupdf - ghostscript is not installed on the compute nodes.
    import pymupdf

    png = out.replace(".pdf", ".png")
    doc = pymupdf.open(out)
    doc[0].get_pixmap(dpi=400).save(png)
    doc.close()
    print("saved:", png)


if __name__ == "__main__":
    assemble(PANELS, ROWS, OUTDIR, OUTNAME)
