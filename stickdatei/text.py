"""Text -> Stickdatei: Schriftauswahl, Schriftmuster und Rendern des Textes.

Der Text wird mit der gewählten Schrift sehr hoch aufgelöst gezeichnet
(Umrisse wie aus einer Vektordatei) und dann durch dieselbe Pipeline wie
jedes Logo geschickt: gleiche Regeln für Größe, Stoff, Stichart, Madeira,
Farbblöcke und Fadenschnitte.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

ORDNER = os.path.join(os.path.dirname(__file__), "schriften")


@dataclass(frozen=True)
class Schrift:
    key: str
    name: str
    datei: str
    variante: str | None
    stil: str
    min_hoehe_mm: float  # empfohlene Mindesthöhe der Großbuchstaben


SCHRIFTEN = {s.key: s for s in [
    Schrift("montserrat", "Montserrat Bold", "Montserrat.ttf", "Bold", "Serifenlos, modern", 5),
    Schrift("opensans", "Open Sans Bold", "OpenSans.ttf", "Bold", "Serifenlos, neutral", 5),
    Schrift("lato", "Lato Bold", "Lato-Bold.ttf", None, "Serifenlos, freundlich", 5),
    Schrift("fredoka", "Fredoka SemiBold", "Fredoka.ttf", "SemiBold", "Serifenlos, rund", 5),
    Schrift("archivo", "Archivo Black", "ArchivoBlack-Regular.ttf", None, "Block, sehr kräftig", 5),
    Schrift("oswald", "Oswald SemiBold", "Oswald.ttf", "SemiBold", "Block, schmal", 6),
    Schrift("bebas", "Bebas Neue", "BebasNeue-Regular.ttf", None, "Block, nur Großbuchstaben", 6),
    Schrift("anton", "Anton", "Anton-Regular.ttf", None, "Block, schmal und kräftig", 6),
    Schrift("robotoslab", "Roboto Slab Bold", "RobotoSlab.ttf", "Bold", "Serifen (Slab)", 6),
    Schrift("arvo", "Arvo Bold", "Arvo-Bold.ttf", None, "Serifen (Slab), klassisch", 6),
    Schrift("pacifico", "Pacifico", "Pacifico-Regular.ttf", None, "Schreibschrift, kräftig", 8),
    Schrift("lobster", "Lobster", "Lobster-Regular.ttf", None, "Schreibschrift, Retro", 8),
    Schrift("dancing", "Dancing Script Bold", "DancingScript.ttf", "Bold", "Schreibschrift, elegant", 9),
    Schrift("kaushan", "Kaushan Script", "KaushanScript-Regular.ttf", None, "Pinselschrift", 9),
    Schrift("satisfy", "Satisfy", "Satisfy-Regular.ttf", None, "Schreibschrift, fein", 10),
    Schrift("greatvibes", "Great Vibes", "GreatVibes-Regular.ttf", None, "Schreibschrift, sehr fein", 14),
    Schrift("marker", "Permanent Marker", "PermanentMarker-Regular.ttf", None, "Handschrift, Marker", 8),
]}


def finde_schrift(t: str) -> Schrift:
    t = t.strip().lower()
    keys = list(SCHRIFTEN)
    if t.isdigit() and 1 <= int(t) <= len(keys):
        return SCHRIFTEN[keys[int(t) - 1]]
    for s in SCHRIFTEN.values():
        if t == s.key or t in s.name.lower():
            return s
    raise ValueError(f"Schrift '{t}' unbekannt. Möglich: {', '.join(keys)} oder Nummer 1–{len(keys)}")


def _font(s: Schrift, groesse_px: int):
    f = ImageFont.truetype(os.path.join(ORDNER, s.datei), groesse_px)
    if s.variante:
        f.set_variation_by_name(s.variante)
    return f


def rendere_glyphen(text: str, schrift: Schrift, farbe=(0, 0, 0), groesse_px: int = 600,
                    zeilenabstand: float = 1.15, ausrichtung: str = "center"):
    """Wie rendere_text, zusätzlich mit einer Maske je Glyphe (für das
    Digitalisieren Buchstabe für Buchstabe). Rückgabe (Bild, Masken, Zeichen)
    oder None, wenn HarfBuzz/fontTools fehlen."""
    try:
        from .glyphen import setze_text
        r = setze_text(os.path.join(ORDNER, schrift.datei), schrift.variante, text, groesse_px,
                       zeilenabstand, ausrichtung)
    except ImportError:
        return None
    if r is None:
        return None
    import numpy as np
    gesamt, masken, zeichen = r
    a = np.zeros(gesamt.shape + (4,), np.uint8)
    a[..., :3] = farbe
    a[..., 3] = gesamt * 255
    return Image.fromarray(a, "RGBA"), masken, zeichen


def rendere_text(text: str, schrift: Schrift, farbe=(0, 0, 0), groesse_px: int = 600,
                 zeilenabstand: float = 1.15, ausrichtung: str = "center") -> Image.Image:
    """Text (auch mehrzeilig mit \\n) als RGBA-Bild mit transparentem Hintergrund."""
    font = _font(schrift, groesse_px)
    zeilen = text.split("\\n") if "\\n" in text else text.splitlines() or [text]
    tmp = ImageDraw.Draw(Image.new("L", (1, 1)))
    boxen = [tmp.textbbox((0, 0), z, font=font) for z in zeilen]
    breite = max(b[2] - b[0] for b in boxen)
    zh = int(groesse_px * zeilenabstand)
    rand = groesse_px // 4
    img = Image.new("RGBA", (breite + 2 * rand, zh * len(zeilen) + 2 * rand), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, (z, b) in enumerate(zip(zeilen, boxen)):
        w = b[2] - b[0]
        x = rand + {"left": 0, "right": breite - w}.get(ausrichtung, (breite - w) // 2) - b[0]
        d.text((x, rand + i * zh), z, font=font, fill=tuple(farbe) + (255,))
    return img.crop(img.getbbox())


def x_hoehe_anteil(text: str, schrift: Schrift) -> float:
    """Höhe der Kleinbuchstaben (x-Höhe) als Anteil an der Gesamthöhe des
    gerenderten Textes (eine Zeile)."""
    font = _font(schrift, 400)
    tmp = ImageDraw.Draw(Image.new("L", (1, 1)))
    bx = tmp.textbbox((0, 0), "x", font=font)
    zeile = (text.split("\\n") if "\\n" in text else text.splitlines() or [text])[0]
    bt = tmp.textbbox((0, 0), zeile, font=font)
    return (bx[3] - bx[1]) / max(1, bt[3] - bt[1])


def schriftmuster(text: str, pfad_png: str, pfad_pdf: str | None = None) -> str:
    """Übersicht: der eingegebene Text in allen Schriften, nummeriert."""
    zeilen_h, breite = 170, 1800
    alle = list(SCHRIFTEN.values())
    from . import design as DS
    tinte, blau, kupfer = DS.hex_rgb(DS.TINTE), DS.hex_rgb(DS.NACHTBLAU), DS.hex_rgb(DS.KUPFER)
    grau, naht, leinen = DS.hex_rgb(DS.GRAU), DS.hex_rgb(DS.NAHT), DS.hex_rgb(DS.LEINEN)
    kopf = 150
    img = Image.new("RGB", (breite, kopf + 30 + zeilen_h * len(alle)), "white")
    d = ImageDraw.Draw(img)
    titel = _font(SCHRIFTEN["opensans"], 40)
    klein = _font(SCHRIFTEN["opensans"], 26)
    marke = _font(SCHRIFTEN["opensans"], 30)
    d.rectangle((0, 0, breite, kopf - 10), fill=blau)
    d.rectangle((0, kopf - 10, breite, kopf - 4), fill=kupfer)
    DS.zeichne_logo_pil(d, 40, 38, 52, farbe_linie=DS.WEISS)
    d.text((140, 30), DS.NAME.upper(), font=marke, fill=(255, 255, 255))
    d.text((140, 72), "Schriftmuster – bitte Nummer oder Namen wählen", font=titel, fill=(201, 208, 224))
    for i, s in enumerate(alle):
        y = kopf + 20 + i * zeilen_h
        if i % 2 == 0:
            d.rectangle((30, y, breite - 30, y + zeilen_h - 8), fill=leinen)
        d.text((50, y + 14), f"{i + 1:>2}", font=titel, fill=kupfer)
        d.text((120, y + 14), s.name, font=klein, fill=tinte)
        d.text((120, y + 52), f"{s.stil}\nab {s.min_hoehe_mm:.0f} mm Höhe", font=klein, fill=grau)
        probe = rendere_text(text, s, tinte, 110)
        r = min(1.0, (breite - 540) / probe.width, (zeilen_h - 30) / probe.height)
        probe = probe.resize((max(1, int(probe.width * r)), max(1, int(probe.height * r))), Image.LANCZOS)
        img.paste(probe, (500, y + (zeilen_h - 8 - probe.height) // 2), probe)
    img.save(pfad_png)
    if pfad_pdf:
        img.save(pfad_pdf, "PDF", resolution=150)
    return pfad_png
