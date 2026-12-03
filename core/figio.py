"""Shared figure writers for the journal artwork.

save_figure writes a PNG and a vector PDF next to it; the PDF embeds its fonts as TrueType
(pdf.fonttype 42). save_tiff writes an RGB TIFF at a given dpi. Keyword arguments of save_figure
(for example bbox_inches="tight") go to both files, so the two share one layout.
"""
import io
import os

import matplotlib.pyplot as plt
from PIL import Image


def save_figure(fig, png_path, dpi=150, **kwargs):
    """Write fig to png_path at dpi and to the same name with the extension .pdf. Returns the PDF path."""
    png_path = os.fspath(png_path)
    pdf_path = os.path.splitext(png_path)[0] + ".pdf"
    fig.savefig(png_path, dpi=dpi, **kwargs)
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(pdf_path, format="pdf", **kwargs)
    return pdf_path


def save_tiff(fig, path, dpi=600):
    """Write fig as an 8 bit RGB LZW TIFF that carries the dpi; return its pixel size (width, height)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    img.save(path, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    return img.size
