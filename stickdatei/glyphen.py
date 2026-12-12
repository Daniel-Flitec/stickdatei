"""Text Glyph für Glyph setzen (HarfBuzz-Satz, Umrisse aus der Schriftdatei).

Warum: Ein Schreibschrift-Wort ist eine einzige verbundene Fläche. Wird es
als Ganzes digitalisiert, entstehen an jedem Übergang Fächer und Flicken.
Ein einzeln stehender Buchstabe (wie das „D“ in „Drews“) wird dagegen als
eine saubere Satinsäule gestickt. Digitalisierer arbeiten deshalb Buchstabe
für Buchstabe; die Verbindungen überlappen sich leicht.

Diese Datei liefert dazu für jede Glyphe ihre eigene Maske im selben
Raster wie das Gesamtbild. Das Gesamtbild ist exakt die Vereinigung der
Glyphen, beide kommen aus demselben Satz (Kerning, Ligaturen, Anschlüsse).
"""
from __future__ import annotations

import numpy as np


def _instanz(pfad, variante):
    from fontTools.ttLib import TTFont
    tt = TTFont(pfad)
    lage = {}
    if variante and "fvar" in tt:
        namen = tt["name"]
        for inst in tt["fvar"].instances:
            n = namen.getDebugName(inst.subfamilyNameID) or ""
            if n.replace(" ", "").lower() == variante.replace(" ", "").lower():
                lage = dict(inst.coordinates)
                break
        if lage:
            from fontTools.varLib import instancer
            tt = instancer.instantiateVariableFont(tt, lage)
    return tt, lage


class _FlachStift:
    """Sammelt Konturen, Kurven werden fein in Strecken zerlegt."""

    def __init__(self, glyphset, schritte=12):
        from fontTools.pens.basePen import BasePen

        aussen = self

        class Stift(BasePen):
            def _moveTo(self, p):
                aussen.konturen.append([p])

            def _lineTo(self, p):
                aussen.konturen[-1].append(p)

            def _curveToOne(self, p1, p2, p3):
                p0 = aussen.konturen[-1][-1]
                for i in range(1, schritte + 1):
                    t = i / schritte
                    u = 1 - t
                    aussen.konturen[-1].append((
                        u ** 3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t ** 3 * p3[0],
                        u ** 3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t ** 3 * p3[1]))

            def _qCurveToOne(self, p1, p2):
                p0 = aussen.konturen[-1][-1]
                for i in range(1, schritte + 1):
                    t = i / schritte
                    u = 1 - t
                    aussen.konturen[-1].append((u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0],
                                                u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]))

            def _closePath(self):
                pass

        self.konturen = []
        self.stift = Stift(glyphset)


def setze_text(pfad: str, variante: str | None, text: str, groesse_px: int,
               zeilenabstand: float = 1.15, ausrichtung: str = "center"):
    """Setzt den Text und gibt (gesamtmaske, [glyphmasken], [zeichen]) zurück.
    Masken sind bool-Arrays gleicher Größe, bereits auf den Inhalt beschnitten."""
    import cv2
    import uharfbuzz as hb

    tt, lage = _instanz(pfad, variante)
    upem = tt["head"].unitsPerEm
    gs = tt.getGlyphSet()
    namen = tt.getGlyphOrder()
    with open(pfad, "rb") as f:
        daten = f.read()
    face = hb.Face(daten)
    font = hb.Font(face)
    if lage:
        font.set_variations(lage)
    s = groesse_px / upem
    zeilen = text.split("\n")
    zh = groesse_px * zeilenabstand
    gesetzt = []  # je Zeile: Liste (glyphname, x, y, zeichen)
    breiten = []
    for z in zeilen:
        buf = hb.Buffer()
        buf.add_str(z)
        buf.guess_segment_properties()
        hb.shape(font, buf, {"kern": True, "liga": True, "calt": True})
        x = 0.0
        g = []
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            g.append((namen[info.codepoint], x + pos.x_offset, pos.y_offset,
                      z[info.cluster] if info.cluster < len(z) else ""))
            x += pos.x_advance
        gesetzt.append(g)
        breiten.append(x)
    bmax = max(breiten) if breiten else 0
    rand = groesse_px // 2
    W = int(bmax * s) + 2 * rand
    H = int(zh * len(zeilen)) + 2 * rand
    asc = tt["hhea"].ascent
    masken, zeichen = [], []
    for zi, g in enumerate(gesetzt):
        versatz = {"left": 0, "right": bmax - breiten[zi]}.get(ausrichtung, (bmax - breiten[zi]) / 2)
        basis = rand + zi * zh + asc * s
        for name, x, y, ch in g:
            st = _FlachStift(gs)
            gs[name].draw(st.stift)
            if not st.konturen:
                continue
            # Füllregel „nonzero“ wie im Schriftformat: Konturen mit
            # Umlaufsinn aufaddieren
            acc = np.zeros((H, W), np.int16)
            for k in st.konturen:
                if len(k) < 3:
                    continue
                a = np.array(k, float)
                px = np.stack([rand + (versatz + x + a[:, 0]) * s, basis - (y + a[:, 1]) * s], 1)
                flaeche = 0.5 * float(np.sum(px[:-1, 0] * px[1:, 1] - px[1:, 0] * px[:-1, 1])
                                      + px[-1, 0] * px[0, 1] - px[0, 0] * px[-1, 1])
                m = np.zeros((H, W), np.uint8)
                cv2.fillPoly(m, [np.round(px * 4).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=2)
                acc += m.astype(np.int16) * (1 if flaeche > 0 else -1)
            maske = acc != 0
            if maske.any():
                masken.append(maske)
                zeichen.append(ch)
    if not masken:
        return None
    gesamt = np.logical_or.reduce(masken)
    ys, xs = np.nonzero(gesamt)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return gesamt[y0:y1, x0:x1], [m[y0:y1, x0:x1] for m in masken], zeichen
