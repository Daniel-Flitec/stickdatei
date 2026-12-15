"""Stickobjekte -> pyembroidery-Muster -> DST. Mit Vernähstichen,
Fadenschnitten und Farbwechseln."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pyembroidery as pe
from shapely.ops import unary_union
from shapely.geometry import LineString, Point

from . import geometrie as G
from .digitize import Parameter, _verbinden


@dataclass
class Statistik:
    stiche: int = 0
    farbwechsel: int = 0
    fadenschnitte: int = 0
    spruenge: int = 0
    breite_mm: float = 0
    hoehe_mm: float = 0
    stiche_je_block: list = field(default_factory=list)
    mitte: tuple = (0.0, 0.0)  # Motiv-Mittelpunkt in mm (Nullpunkt der DST)
    arten_je_block: list = field(default_factory=list)


def _vernaehen(p, q, laenge=0.6):
    """Kleine Hin-und-her-Stiche Richtung q, damit der Faden hält."""
    d = math.dist(p, q)
    if d < 1e-6:
        return [p]
    ux, uy = (q[0] - p[0]) / d, (q[1] - p[1]) / d
    a = (p[0] + ux * laenge, p[1] + uy * laenge)
    return [p, a, p]  # 2 Verriegelungsstiche (mehr erzeugt Einstichnester an Säulenenden)


def _filter_kurze(pts, min_stich):
    if not pts:
        return pts
    out = [pts[0]]
    for p in pts[1:]:
        if math.dist(out[-1], p) >= min_stich:
            out.append(p)
    if out[-1] != pts[-1] and len(pts) > 1:
        out[-1] = pts[-1]
    return out


def baue_muster(bloecke, farben_threads, P: Parameter):
    """farben_threads: dict farbe_index -> pe.EmbThread"""
    # Mittelpunkt des Motivs = Nullpunkt (Maschine startet in der Mitte)
    alle = [p for b in bloecke for o in b.objekte for l in o.laeufe for p in l.punkte]
    minx = min(p[0] for p in alle); maxx = max(p[0] for p in alle)
    miny = min(p[1] for p in alle); maxy = max(p[1] for p in alle)
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2

    pat = pe.EmbPattern()
    st = Statistik(breite_mm=maxx - minx, hoehe_mm=maxy - miny)
    st.mitte = (cx, cy)

    def u(p):  # mm -> 0,1 mm, zentriert
        return ((p[0] - cx) * 10.0, (p[1] - cy) * 10.0)

    pos = None
    for bi, block in enumerate(bloecke):
        pat.add_thread(farben_threads[block.farbe_index])
        if bi > 0:
            pat.add_command(pe.TRIM)
            st.fadenschnitte += 1
            pat.add_command(pe.COLOR_CHANGE)
            st.farbwechsel += 1
            pos = None
        n_block = 0
        arten = set()
        laeufe = [(o, l) for o in block.objekte for l in o.laeufe]
        rest_polys = [o.poly for o in block.objekte]
        obj_vorher = None
        for li, (obj, lauf) in enumerate(laeufe):
            pts = _filter_kurze(lauf.punkte, P.min_stich)
            if len(pts) < 2:
                continue
            arten.add(obj.art)
            if obj is not obj_vorher and obj_vorher is not None:
                rest_polys = rest_polys[1:] if rest_polys and rest_polys[0] is obj_vorher.poly else [
                    p for p in rest_polys if p is not obj_vorher.poly]
            obj_vorher = obj
            verbunden = False
            if pos is not None:
                erlaubt = unary_union(rest_polys).buffer(0.1) if rest_polys else None
                verb = _verbinden(pos, pts[0], erlaubt, P)
                if verb is None and erlaubt is not None:
                    verb = _weg_unter_rest(pos, pts[0], erlaubt)
                if verb is not None:
                    for p in verb:
                        pat.add_stitch_absolute(pe.STITCH, *u(p)); n_block += 1
                    verbunden = True
                else:
                    # Abstand bis zum nächsten Objekt (z. B. nächster Buchstabe):
                    # über P.sprung_trim_ab -> vernähen + Fadenschnitt,
                    # darunter -> kurzer Sprung ohne Schnitt und ohne Vernähknoten
                    # (Knoten wären bei kleiner Schrift als Punkte sichtbar)
                    schneiden = math.dist(pos, pts[0]) > P.sprung_trim_ab
                    if schneiden:
                        for p in _vernaehen(pos, prev_pt)[1:]:
                            pat.add_stitch_absolute(pe.STITCH, *u(p)); n_block += 1
                        pat.add_command(pe.TRIM)
                        st.fadenschnitte += 1
                    else:
                        verbunden = True  # kein neuer Vernähknoten nötig
                    pat.add_stitch_absolute(pe.JUMP, *u(pts[0]))
                    st.spruenge += 1
            else:
                pat.add_stitch_absolute(pe.JUMP, *u(pts[0]))
                st.spruenge += 1
            if not verbunden:
                for p in _vernaehen(pts[0], pts[1]):
                    pat.add_stitch_absolute(pe.STITCH, *u(p)); n_block += 1
                pts = pts[1:]
            for p in pts:
                pat.add_stitch_absolute(pe.STITCH, *u(p)); n_block += 1
            pos = pts[-1]
            prev_pt = pts[-2] if len(pts) > 1 else pts[-1]
        if pos is not None:
            for p in _vernaehen(pos, prev_pt)[1:]:
                pat.add_stitch_absolute(pe.STITCH, *u(p)); n_block += 1
        st.stiche_je_block.append(n_block)
        st.arten_je_block.append(sorted(arten))
        st.stiche += n_block
    pat.add_command(pe.TRIM)
    st.fadenschnitte += 1
    pat.add_command(pe.END)
    return pat, st


def schreibe_dst(pat, pfad, label="STICK"):
    pat.extras["name"] = label[:16]
    pe.write_dst(pat, pfad, {"extended header": True, "trim_at": 3})


def dichte_pruefung(pat, zelle_mm=1.0):
    """Einstiche je mm² (1-mm-Raster). Rückgabe: (Maximum, Anteil Zellen > Grenze)."""
    import numpy as np
    pts = np.array([(x, y) for x, y, c in pat.stitches if (c & pe.COMMAND_MASK) == pe.STITCH], float) / 10.0
    if len(pts) == 0:
        return 0, 0.0
    idx = np.floor((pts - pts.min(0)) / zelle_mm).astype(int)
    _, anz = np.unique(idx, axis=0, return_counts=True)
    anz = anz / (zelle_mm ** 2)
    return float(anz.max()), float((anz > GRENZE_EINSTICHE).mean())


GRENZE_NEST = 8  # Einstiche im Umkreis 0,5 mm (1 mm Durchmesser); darüber Fadenriss-Gefahr
GRENZE_EINSTICHE = 16  # mehr Einstiche je mm² -> Risiko Fadenriss / Stoffschaden


def _weg_unter_rest(a, b, erlaubt, max_mm: float = 25.0):
    """Verbindung zum nächsten Buchstaben einer Schreibschrift als Laufstich
    unter noch zu stickenden Flächen (verdeckt, kein Sprung, kein Schnitt)."""
    from shapely.geometry import Point
    from . import geometrie as G
    pa, pb = Point(a), Point(b)
    for teil in G._polys(erlaubt):
        if teil.buffer(0.05).contains(pa) and teil.buffer(0.05).contains(pb):
            weg = G.weg_innen(teil, a, b)
            if not weg:
                return None
            L = sum(math.dist(p, q) for p, q in zip([a] + weg, weg))
            return weg if L <= max_mm and L <= 3.0 * math.dist(a, b) + 3.0 else None
    return None


def nester_pruefung(pat, r=0.5):
    """Größtes Einstichnest: höchste Zahl an Einstichen im Umkreis r (mm),
    je Farbblock gezählt. Solche Nester auf 1–2 mm sind laut Praxis die
    häufigste Ursache für Fadenriss."""
    from .geometrie import Einstichraster
    m = 0
    raster = Einstichraster(r)
    raster_gleich = {}
    for x, y, c in pat.stitches:
        c &= pe.COMMAND_MASK
        if c == pe.COLOR_CHANGE:
            raster = Einstichraster(r)
            raster_gleich = {}
        elif c == pe.STITCH:
            p = (x / 10.0, y / 10.0)
            # Wiedereinstich ins selbe Loch (Vernähstiche) zählt nicht als
            # neuer Einstich: er perforiert den Stoff nicht zusätzlich
            gleich = Einstichraster(0.06)
            gleich.zellen = raster_gleich
            if gleich.anzahl(p):
                continue
            m = max(m, raster.anzahl(p) + 1)
            raster.add(p)
            gleich.add(p)
    return m


def abgleich_bild(pfad, polys_je_farbe, pat, mitte, px_pro_mm: float = 25.0):
    """Abgleichbild für die Sichtkontrolle: Vektorvorlage hellrot, darüber
    jeder Stich der DST als dunkle Linie. Lücken (rot ohne Stich) und
    Überstände (Stich außerhalb) sind so Buchstabe für Buchstabe sichtbar."""
    import cv2
    import numpy as np
    alle = [p for ps in polys_je_farbe.values() for poly in ps for p in poly.exterior.coords]
    if not alle:
        return None
    minx = min(p[0] for p in alle) - 1.5; miny = min(p[1] for p in alle) - 1.5
    maxx = max(p[0] for p in alle) + 1.5; maxy = max(p[1] for p in alle) + 1.5
    S = px_pro_mm
    img = np.full((int((maxy - miny) * S) + 1, int((maxx - minx) * S) + 1, 3), 255, np.uint8)

    def P(x, y):
        return int(round((x - minx) * S)), int(round((y - miny) * S))
    for ps in polys_je_farbe.values():
        for poly in ps:
            cv2.fillPoly(img, [np.array([P(*q) for q in poly.exterior.coords], np.int32)], (170, 170, 255))
            for r in poly.interiors:
                cv2.fillPoly(img, [np.array([P(*q) for q in r.coords], np.int32)], (255, 255, 255))
    vor = None
    for x, y, c in pat.stitches:
        c &= pe.COMMAND_MASK
        q = P(x / 10.0 + mitte[0], y / 10.0 + mitte[1])
        if c == pe.STITCH and vor is not None:
            cv2.line(img, vor, q, (40, 40, 40), 1, cv2.LINE_AA)
        vor = q if c in (pe.STITCH, pe.JUMP) else None
    cv2.imwrite(pfad, img)
    return pfad


def nester_begrenzen(pat, grenze: int = 8, r: float = 0.5, max_stich: float = 4.0):
    """Letzte Sicherung gegen Fadenriss: Einstiche, die ein Nest über die
    Grenze heben (meist an Buchstaben-Übergängen, wo Ende und Anfang zweier
    Objekte zusammenfallen), werden weggelassen, sofern der verbleibende
    Stich nicht länger als max_stich wird. Gibt die Zahl entfernter Stiche
    zurück."""
    from .geometrie import Einstichraster
    st = pat.stitches
    raster = Einstichraster(r)
    gleich = Einstichraster(0.06)
    neu, weg, verschoben = [], 0, 0
    for k, (x, y, c) in enumerate(st):
        cc = c & pe.COMMAND_MASK
        if cc == pe.COLOR_CHANGE:
            raster = Einstichraster(r)
            gleich = Einstichraster(0.06)
        if cc == pe.STITCH:
            p = (x / 10.0, y / 10.0)
            if gleich.anzahl(p):
                # Wiedereinstich ins selbe Loch (Dreifachstich, Vernähen):
                # perforiert nicht zusätzlich, zählt nicht und bleibt erhalten
                neu.append([x, y, c])
                continue
            if raster.anzahl(p) + 1 > grenze and neu and (neu[-1][2] & pe.COMMAND_MASK) == pe.STITCH \
                    and not (k + 1 < len(st) and (st[k + 1][2] & pe.COMMAND_MASK) == pe.STITCH):
                # letzter Einstich vor Sprung/Schnitt (Vernähstich am Objektende)
                # im Nest: weglassen, der vorige Einstich hält den Faden
                weg += 1
                continue
            if raster.anzahl(p) + 1 > grenze and neu and (neu[-1][2] & pe.COMMAND_MASK) == pe.STITCH \
                    and k + 1 < len(st) and (st[k + 1][2] & pe.COMMAND_MASK) == pe.STITCH:
                vx, vy = neu[-1][0] / 10.0, neu[-1][1] / 10.0
                nx, ny = st[k + 1][0] / 10.0, st[k + 1][1] / 10.0
                if math.dist((vx, vy), (nx, ny)) <= max_stich:
                    weg += 1
                    continue
                # Teilungspunkt eines Split-Satins (liegt auf der Linie
                # Vorgänger->Nachfolger): entlang der Linie an eine freiere
                # Stelle schieben statt weglassen (sonst Stich > max_stich).
                # Müller-Logo 160 mm: Teilungspunkte im Innenbogen bildeten
                # ein Nest mit 11 Einstichen.
                lin = LineString([(vx, vy), (nx, ny)])
                if lin.length > 0 and lin.distance(Point(p)) < 0.15:
                    besten = None
                    for t in (0.5, 0.4, 0.6, 0.33, 0.67, 0.27, 0.73):
                        q = lin.interpolate(t, normalized=True)
                        n_q = raster.anzahl((q.x, q.y))
                        if n_q + 1 <= grenze and max(t, 1 - t) * lin.length <= max_stich + 0.6:
                            besten = (q.x, q.y)
                            break
                    if besten is not None:
                        p = besten
                        x, y = int(round(p[0] * 10)), int(round(p[1] * 10))
                        verschoben += 1
                else:
                    # sonst den Einstich um höchstens 0,3 mm an eine freiere
                    # Stelle rücken (bei Linien unsichtbar, Stichlänge bleibt)
                    for rr in (0.15, 0.22, 0.3):
                        kand = [(p[0] + rr * math.cos(a * math.pi / 4), p[1] + rr * math.sin(a * math.pi / 4))
                                for a in range(8)]
                        kand = [q for q in kand if raster.anzahl(q) + 1 <= grenze
                                and math.dist(q, (vx, vy)) <= max_stich + 0.6 and math.dist(q, (nx, ny)) <= max_stich + 0.6]
                        if kand:
                            p = min(kand, key=lambda q: raster.anzahl(q))
                            x, y = int(round(p[0] * 10)), int(round(p[1] * 10))
                            verschoben += 1
                            break
            raster.add(p)
            gleich.add(p)
        neu.append([x, y, c])
    pat.stitches = neu
    return weg


def fadensimulation(pfad, pat, stoff_rgb=(245, 245, 245), px_pro_mm: int = 30):
    """Fadensimulation: jeder Stich als Faden (0,32 mm breit, dunkle Kante)
    in Garnfarbe auf der Stofffarbe. Zeigt Deckung und Lücken so, wie die
    Maschine stickt (Sichtkontrolle vor dem Probestick)."""
    import cv2
    import numpy as np
    st = [(x / 10, y / 10, c & pe.COMMAND_MASK) for x, y, c in pat.stitches]
    pts = [s for s in st if s[2] == pe.STITCH]
    if not pts:
        return None
    S = px_pro_mm
    mx = min(s[0] for s in pts) - 2; my = min(s[1] for s in pts) - 2
    w = int((max(s[0] for s in pts) - mx + 2) * S); h = int((max(s[1] for s in pts) - my + 2) * S)
    img = np.full((h, w, 3), tuple(int(v) for v in stoff_rgb[::-1]), np.uint8)
    farben = []
    for t in pat.threadlist:
        c = t.color if hasattr(t, "color") else 0x808080
        farben.append(((c) & 255, (c >> 8) & 255, (c >> 16) & 255))
    if not farben:
        farben = [(128, 128, 128)]
    th = max(1, int(round(0.32 * S)))
    prev, ci = None, 0
    for x, y, c in st:
        q = (int((x - mx) * S), int((y - my) * S))
        if c == pe.COLOR_CHANGE:
            ci += 1
        if c == pe.STITCH and prev is not None:
            col = farben[min(ci, len(farben) - 1)]
            dunkel = tuple(int(v * 0.7) for v in col)
            cv2.line(img, prev, q, dunkel, th + 1, cv2.LINE_AA)
            cv2.line(img, prev, q, col, max(1, th - 1), cv2.LINE_AA)
        prev = q if c in (pe.STITCH, pe.JUMP) else None
    cv2.imwrite(pfad, img)
    return pfad
