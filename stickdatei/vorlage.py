"""Stickvorlage / Produktionsblatt als PDF (eigenes Stickdatei-Design, siehe design.py)."""
from __future__ import annotations

import datetime as dt
import io

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from . import design as DS

WEISS = colors.HexColor(DS.WEISS)
LEINEN = colors.HexColor(DS.LEINEN)
NAHT = colors.HexColor(DS.NAHT)
KUPFER = colors.HexColor(DS.KUPFER)
NACHTBLAU = colors.HexColor(DS.NACHTBLAU)
TINTE = colors.HexColor(DS.TINTE)
GRAU = colors.HexColor(DS.GRAU)

FONT, FONT_B = "Helvetica", "Helvetica-Bold"  # im PDF immer verfügbar

H1 = ParagraphStyle("h1", fontName=FONT_B, fontSize=22, leading=27, textColor=NACHTBLAU)
H2 = ParagraphStyle("h2", fontName=FONT_B, fontSize=15, leading=19, textColor=NACHTBLAU,
                    spaceBefore=6, spaceAfter=4)
TXT = ParagraphStyle("t", fontName=FONT, fontSize=11, leading=16, textColor=TINTE)
KLEIN = ParagraphStyle("k", fontName=FONT, fontSize=10, leading=13.5, textColor=TINTE)
KLEIN_B = ParagraphStyle("kb", parent=KLEIN, fontName=FONT_B)

STICHART = {"fuell": "Füllstich (Tatami)", "satin": "Satinstich", "gerad": "Steppstich"}


def _bild(pil: Image.Image, max_w, max_h):
    buf = io.BytesIO()
    pil.save(buf, "PNG")
    buf.seek(0)
    r = min(max_w / pil.width, max_h / pil.height)
    return RLImage(buf, width=pil.width * r, height=pil.height * r)


def _seite(c, doc):
    w, h = A4
    c.saveState()
    # Kopfband Nachtblau mit Logo (Satin-Zickzack auf Naht)
    c.setFillColor(NACHTBLAU)
    c.rect(0, h - 18 * mm, w, 18 * mm, stroke=0, fill=1)
    DS.zeichne_logo_pdf(c, 18 * mm, h - 12.6 * mm, 7 * mm)
    c.setFillColor(WEISS)
    c.setFont(FONT_B, 15)
    c.drawString(32 * mm, h - 10.6 * mm, DS.NAME.upper())
    c.setFont(FONT, 9)
    c.setFillColor(colors.HexColor("#C9D0E0"))
    c.drawString(32 * mm, h - 14.6 * mm, DS.UNTERTITEL)
    c.setFillColor(WEISS)
    c.setFont(FONT, 11)
    c.drawRightString(w - 18 * mm, h - 11.2 * mm, "Produktionsblatt")
    c.setFillColor(KUPFER)
    c.rect(0, h - 18.8 * mm, w, 0.8 * mm, stroke=0, fill=1)
    # Fuß: feine Naht-Linie, Datei und Seitenzahl
    c.setStrokeColor(NAHT)
    c.setDash(2, 2)
    c.setLineWidth(0.8)
    c.line(18 * mm, 13 * mm, w - 18 * mm, 13 * mm)
    c.setDash()
    c.setFillColor(GRAU)
    c.setFont(FONT, 9)
    c.drawString(18 * mm, 8.5 * mm, f"{DS.NAME} · {getattr(doc, 'dst_name', '')}")
    c.drawRightString(w - 18 * mm, 8.5 * mm, f"Seite {doc.page}")
    c.restoreState()


def erstelle_vorlage(pfad, titel, dst_name, st, farben, bloecke_farbe_idx, vorschau_bild,
                     original_bild, schritt_bilder, garn_keys, P, hinweise, stoff=None):
    doc = SimpleDocTemplate(pfad, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=26 * mm, bottomMargin=20 * mm, title=f"Stickvorlage {titel}",
                            author=DS.NAME)
    doc.dst_name = dst_name
    breite = A4[0] - 36 * mm
    el = []
    el.append(Paragraph(titel, H1))
    el.append(Paragraph(f"Stickdatei: <b>{dst_name}</b> · erstellt am {dt.date.today():%d.%m.%Y}", TXT))
    el.append(Spacer(1, 5 * mm))

    # --- Vorschau + Eckdaten ---
    laufzeit = st.stiche / 800 + st.farbwechsel * 0.5 + st.fadenschnitte * 0.08
    daten = [
        ["Format", "DST (Tajima)"],
        ["Stoff", stoff.name if stoff else "-"],
        ["Vlies", stoff.vlies if stoff else "-"],
        ["Nadel", stoff.nadel if stoff else "-"],
        ["Größe (B × H)", f"{st.breite_mm:.1f} × {st.hoehe_mm:.1f} mm"],
        ["Stichzahl", f"{st.stiche:,}".replace(",", ".")],
        ["Farben", str(len(bloecke_farbe_idx))],
        ["Farbwechsel", str(st.farbwechsel)],
        ["Fadenschnitte", str(st.fadenschnitte)],
        ["Sprünge", str(st.spruenge)],
        ["Laufzeit ca.", f"{laufzeit:.0f} min (800 St./min)"],
        ["Nullpunkt", "Motivmitte"],
        ["Fülldichte", f"{P.fuell_abstand:.2f} mm"],
        ["Satindichte", f"{P.satin_abstand:.2f} mm (schmale Säulen lockerer)"],
        ["Zugausgleich", f"{P.zugausgleich_fuell:.2f} / {P.zugausgleich_satin:.2f} mm"],
        ["Max. Dichte", f"{getattr(st, 'max_einstiche', 0):.0f} Einstiche/mm²"],
        ["Einstichnest", f"max. {getattr(st, 'max_nest', 0)} auf 1 mm Ø"],
    ]
    t_daten = Table([[Paragraph(a, KLEIN_B), Paragraph(b, KLEIN)] for a, b in daten],
                    colWidths=[30 * mm, 38 * mm])
    t_daten.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LEINEN),
        ("LINEBELOW", (0, 0), (-1, -2), 0.6, WEISS),
        ("LINEBEFORE", (0, 0), (0, -1), 2, KUPFER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    vb = _bild(vorschau_bild, breite - 74 * mm, 105 * mm)
    oben = Table([[vb, t_daten]], colWidths=[breite - 70 * mm, 70 * mm])
    oben.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                              ("BOX", (0, 0), (0, 0), 0.8, NAHT),
                              ("ALIGN", (0, 0), (0, 0), "CENTER")]))
    el.append(oben)
    el.append(Paragraph(f"Stichvorschau in Originalgröße {st.breite_mm:.0f} × {st.hoehe_mm:.0f} mm "
                        "(Darstellung skaliert).", KLEIN))
    el.append(Spacer(1, 4 * mm))

    # --- Farbfolge ---
    el.append(Paragraph("Farbfolge an der Maschine", H2))
    kopf = ["Nr.", "Farbe", "Bildfarbe"] + [g.capitalize() for g in garn_keys] + ["Stiche", "Stichart"]
    zeilen = [[Paragraph(k, KLEIN_B) for k in kopf]]
    stil = [
        ("BACKGROUND", (0, 0), (-1, 0), LEINEN),
        ("LINEBELOW", (0, 0), (-1, 0), 1.2, KUPFER),
        ("LINEBELOW", (0, 1), (-1, -1), 0.6, NAHT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (-2, 1), (-2, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for n, fi in enumerate(bloecke_farbe_idx):
        f = farben[fi]
        garnzellen = []
        for key in garn_keys:
            g, d = f.garne[key]
            dunkel = max(f.rgb) < 50 and max(g.rgb) < 60  # Schwarz bleibt Schwarz
            warn = " (!)" if d > 6 and not dunkel else ""
            garnzellen.append(Paragraph(f"<b>{g.nummer}</b> {g.name}{warn}", KLEIN))
        zeilen.append([Paragraph(str(n + 1), KLEIN_B), "", Paragraph(f.hex, KLEIN)] + garnzellen + [
            Paragraph(f"{st.stiche_je_block[n]:,}".replace(",", "."), ParagraphStyle("r", parent=KLEIN, alignment=2)),
            Paragraph(", ".join(STICHART[a] for a in st.arten_je_block[n]), KLEIN)])
        stil.append(("BACKGROUND", (1, n + 1), (1, n + 1), colors.HexColor(f.hex)))
        stil.append(("BOX", (1, n + 1), (1, n + 1), 0.5, TINTE))
    n_g = len(garn_keys)
    rest = breite - (10 + 14 + 20 + 18 + 34) * mm
    t = Table(zeilen, colWidths=[10 * mm, 14 * mm, 20 * mm] + [rest / n_g] * n_g + [18 * mm, 34 * mm],
              repeatRows=1)
    t.setStyle(TableStyle(stil))
    el.append(t)
    el.append(Spacer(1, 2 * mm))
    el.append(Paragraph("(!) = Garn weicht sichtbar von der Bildfarbe ab, bitte am Garnkarton prüfen. "
                        "DST speichert keine Farben, nur Farbwechsel: Garne an der Maschine in dieser "
                        "Reihenfolge den Nadeln zuweisen.", KLEIN))

    if hinweise:
        el.append(Spacer(1, 3 * mm))
        el.append(Paragraph("Hinweise", H2))
        for h in hinweise:
            el.append(Paragraph("• " + h, KLEIN))

    # --- Seite 2: Schritte ---
    el.append(PageBreak())
    el.append(Paragraph("Ablauf Schritt für Schritt", H2))
    spalten = 3
    zellen = []
    bw = (breite - 6 * mm) / spalten
    for n, b in enumerate(schritt_bilder):
        fi = bloecke_farbe_idx[n]
        g, _ = farben[fi].garne[garn_keys[0]]
        zellen.append([_bild(b, bw - 4 * mm, 55 * mm),
                       Paragraph(f"<b>{n + 1}.</b> {g.nummer} {g.name} · "
                                 f"{st.stiche_je_block[n]:,} St.".replace(",", "."), KLEIN)])
    reihen = []
    for i in range(0, len(zellen), spalten):
        r = zellen[i:i + spalten]
        r += [["", ""]] * (spalten - len(r))
        reihen.append([Table([[c[0]], [c[1]]], colWidths=[bw]) for c in r])
    if reihen:
        tt = Table(reihen, colWidths=[bw + 2 * mm] * spalten)
        tt.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        el.append(tt)
    el.append(Spacer(1, 5 * mm))
    el.append(KeepTogether([
        Paragraph("Vorlage und Ergebnis im Vergleich", H2),
        Table([[_bild(original_bild, breite / 2 - 6 * mm, 75 * mm), _bild(vorschau_bild, breite / 2 - 6 * mm, 75 * mm)],
               [Paragraph("Vorlage (Bild)", KLEIN), Paragraph("Stichvorschau", KLEIN)]],
              colWidths=[breite / 2] * 2),
    ]))
    doc.build(el, onFirstPage=_seite, onLaterPages=_seite)
