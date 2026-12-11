"""Bilder laden: JPG, PNG, BMP, TIFF, GIF, WEBP, PDF, SVG, AI (PDF-kompatibel), EPS.

Alles wird in ein RGBA-Rasterbild in der Zielgröße gerendert.
Vektorformate werden dabei mit hoher Auflösung gerendert, so dass
Kanten sauber bleiben (Auflösung = px_pro_mm * Zielgröße).
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

RASTER = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif", ".webp"}
VEKTOR = {".pdf", ".svg", ".ai", ".eps", ".ps"}


def _fitz_render(path: str, ziel_breite_px: int | None, ziel_hoehe_px: int | None, seite: int = 0) -> Image.Image:
    import pymupdf as fitz

    doc = fitz.open(path)
    page = doc[seite]
    rect = page.rect
    if ziel_breite_px:
        zoom = ziel_breite_px / rect.width
    elif ziel_hoehe_px:
        zoom = ziel_hoehe_px / rect.height
    else:
        zoom = 4.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=True)
    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGBA")
    doc.close()
    return img


def _eps_zu_pdf(path: str) -> str:
    gs = shutil.which("gs") or shutil.which("gswin64c") or shutil.which("gswin32c")
    if not gs:
        raise RuntimeError(
            "EPS braucht Ghostscript (gs). Bitte Ghostscript installieren oder die Datei als PDF/SVG exportieren."
        )
    out = os.path.join(tempfile.mkdtemp(), "eps.pdf")
    subprocess.run([gs, "-q", "-dNOPAUSE", "-dBATCH", "-dEPSCrop", "-sDEVICE=pdfwrite",
                    f"-sOutputFile={out}", path], check=True)
    return out


def seitenverhaeltnis(path: str) -> float:
    """Breite/Höhe des Motivs, ohne voll zu rendern."""
    ext = os.path.splitext(path)[1].lower()
    if ext in RASTER:
        with Image.open(path) as im:
            return im.width / im.height
    if ext in (".eps", ".ps"):
        path = _eps_zu_pdf(path)
    import pymupdf as fitz

    doc = fitz.open(path)
    r = doc[0].rect
    doc.close()
    return r.width / r.height


def lade_bild(path: str, breite_px: int, hoehe_px: int, seite: int = 0) -> Image.Image:
    """Lädt das Bild und gibt ein RGBA-Bild in genau breite_px x hoehe_px zurück."""
    ext = os.path.splitext(path)[1].lower()
    if ext in RASTER:
        img = Image.open(path)
        img.load()
        img = img.convert("RGBA")
        # Hochwertig skalieren. Bei Vergrößerung LANCZOS, Kanten werden später
        # über die Farbreduktion wieder scharf.
        return img.resize((breite_px, hoehe_px), Image.LANCZOS)
    if ext in VEKTOR:
        if ext in (".eps", ".ps"):
            path = _eps_zu_pdf(path)
        img = _fitz_render(path, breite_px, None, seite)
        if img.size != (breite_px, hoehe_px):
            img = img.resize((breite_px, hoehe_px), Image.LANCZOS)
        return img
    raise ValueError(f"Format {ext} wird nicht unterstützt. Erlaubt: {sorted(RASTER | VEKTOR)}")


def ist_vektor(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in VEKTOR


def als_array(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(img)
    return a[:, :, :3].copy(), a[:, :, 3].copy()
