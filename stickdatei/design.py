"""Eigenes Erscheinungsbild des Programms „Stickdatei“.

Farben wie Garn und Stoff: Nachtblau als Grundton, Kupfer als Akzent
(Fadenfarbe), Leinen als helle Fläche. Schrift: Helvetica (PDF) bzw. Arial.
Zeichen: Satin-Zickzack auf einer Linie (Stich über Stoff).
"""
from __future__ import annotations

NACHTBLAU = "#22325A"   # Kopfband, Überschriften-Akzent
KUPFER = "#C8742B"      # Akzent: Logo-Stich, Linien
TINTE = "#1E2230"       # Fließtext
LEINEN = "#F3EFE8"      # helle Flächen (Tabellen, Kästen)
NAHT = "#DCD4C6"        # feine Linien
GRAU = "#6B6F7A"        # Nebentext
WEISS = "#FFFFFF"

NAME = "Stickdatei"
UNTERTITEL = "Bild & Text zu DST"


def hex_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def logo_punkte(x, y, breite, hoehe, zacken=5):
    """Zickzack (Satinstich) als Punktliste, links unten bei (x, y)."""
    pts = []
    for i in range(zacken * 2 + 1):
        px = x + breite * i / (zacken * 2)
        py = y + (hoehe if i % 2 else 0)
        pts.append((px, py))
    return pts


def zeichne_logo_pdf(c, x, y, groesse, farbe_stich=KUPFER, farbe_linie=WEISS):
    """Logo auf einer reportlab-Canvas: Zickzack-Stich über einer Nahtlinie."""
    from reportlab.lib import colors
    c.saveState()
    c.setLineCap(1); c.setLineJoin(1)
    c.setStrokeColor(colors.HexColor(farbe_linie))
    c.setLineWidth(groesse * 0.06)
    c.line(x, y + groesse * 0.35, x + groesse * 1.6, y + groesse * 0.35)
    c.setStrokeColor(colors.HexColor(farbe_stich))
    c.setLineWidth(groesse * 0.12)
    p = c.beginPath()
    pts = logo_punkte(x + groesse * 0.1, y, groesse * 1.4, groesse * 0.7, 4)
    p.moveTo(*pts[0])
    for q in pts[1:]:
        p.lineTo(*q)
    c.drawPath(p, stroke=1, fill=0)
    c.restoreState()


def zeichne_logo_pil(d, x, y, groesse, farbe_stich=KUPFER, farbe_linie=NACHTBLAU):
    """Logo in ein PIL-ImageDraw (y nach unten)."""
    d.line((x, y + groesse * 0.35, x + groesse * 1.6, y + groesse * 0.35),
           fill=hex_rgb(farbe_linie), width=max(2, int(groesse * 0.06)))
    pts = [(px, y + groesse * 0.7 - (py - y)) for px, py in
           logo_punkte(x + groesse * 0.1, y, groesse * 1.4, groesse * 0.7, 4)]
    d.line(pts, fill=hex_rgb(farbe_stich), width=max(3, int(groesse * 0.12)), joint="curve")
