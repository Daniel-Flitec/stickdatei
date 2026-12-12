"""Masken -> Polygone (in mm) und Stichgeometrie (Füllstich, Satin, Geradstich)."""
from __future__ import annotations

import math

import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon, GeometryCollection
from shapely.ops import nearest_points, unary_union
from shapely.validation import make_valid


# --------------------------------------------------------------------------
# Maske -> Polygone
# --------------------------------------------------------------------------

def maske_zu_polygonen(maske: np.ndarray, px_pro_mm: float, glaettung_mm: float = 0.04,
                       min_flaeche_mm2: float = 0.15, vektorisieren: bool = True) -> list[Polygon]:
    """Maske -> Polygone in mm. Mit vektorisieren=True werden die Pixelstufen
    vorher weich nachgezeichnet (doppelte Auflösung, Kanten-Interpolation),
    so entstehen glatte Vektorkonturen wie aus einem Zeichenprogramm."""
    if vektorisieren:
        f = 3
        m = cv2.resize((maske > 0).astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        m = cv2.GaussianBlur(m, (0, 0), 0.5 * f)
        m = (m >= 0.5).astype(np.uint8) * 255
        px_pro_mm = px_pro_mm * f
    else:
        m = (maske > 0).astype(np.uint8) * 255
    konturen, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]
    s = 1.0 / px_pro_mm
    eps = glaettung_mm * px_pro_mm

    def ring(c):
        c = cv2.approxPolyDP(c, eps, True)
        pts = c.reshape(-1, 2).astype(float) * s
        # Pixelmitte statt Pixelecke
        return [(x + 0.5 * s, y + 0.5 * s) for x, y in pts]

    polys = []
    for i, c in enumerate(konturen):
        if hier[i][3] != -1 or len(c) < 3:
            continue  # Loch oder zu klein
        aussen = ring(c)
        if len(aussen) < 3:
            continue
        loecher = []
        j = hier[i][2]
        while j != -1:
            if len(konturen[j]) >= 3:
                r = ring(konturen[j])
                if len(r) >= 3:
                    loecher.append(r)
            j = hier[j][0]
        p = Polygon(aussen, loecher)
        if not p.is_valid:
            p = make_valid(p)
        for teil in _polys(p):
            if teil.area >= min_flaeche_mm2:
                polys.append(teil)
    return polys


def _polys(g) -> list[Polygon]:
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, (MultiPolygon, GeometryCollection)):
        out = []
        for t in g.geoms:
            out += _polys(t)
        return out
    return []


def max_breite_mm(poly: Polygon, px_pro_mm: float = 10.0) -> float:
    """Durchmesser des größten Inkreises (≈ maximale Strichbreite)."""
    minx, miny, maxx, maxy = poly.bounds
    w = int(math.ceil((maxx - minx) * px_pro_mm)) + 4
    h = int(math.ceil((maxy - miny) * px_pro_mm)) + 4
    img = np.zeros((h, w), np.uint8)

    def pts(r):
        a = np.array(r.coords)
        a = ((a - [minx, miny]) * px_pro_mm + 2).round().astype(np.int32)
        return a

    cv2.fillPoly(img, [pts(poly.exterior)], 255)
    for r in poly.interiors:
        cv2.fillPoly(img, [pts(r)], 0)
    dt = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    return 2 * float(dt.max()) / px_pro_mm


# --------------------------------------------------------------------------
# Reihen schneiden (Basis für Füllstich und Satin)
# --------------------------------------------------------------------------

def reihen(poly: Polygon, winkel_grad: float, abstand: float):
    """Schneidet das Polygon mit parallelen Linien im gegebenen Winkel.

    Rückgabe: Liste von Reihen; jede Reihe ist eine Liste (x0, x1) im
    rotierten Koordinatensystem, plus y-Wert. Rotation um (0,0).
    """
    rot = affinity.rotate(poly, -winkel_grad, origin=(0, 0))
    minx, miny, maxx, maxy = rot.bounds
    out = []
    y = miny + abstand / 2
    while y < maxy:
        linie = LineString([(minx - 1, y), (maxx + 1, y)])
        schnitt = rot.intersection(linie)
        segs = []
        for g in _linien(schnitt):
            xs = [c[0] for c in g.coords]
            a, b = min(xs), max(xs)
            if b - a > 0.05:
                segs.append((a, b))
        segs.sort()
        out.append((y, segs))
        y += abstand
    return out


def _linien(g):
    if g.is_empty:
        return []
    if isinstance(g, LineString):
        return [g]
    if isinstance(g, (MultiLineString, GeometryCollection)):
        r = []
        for t in g.geoms:
            r += _linien(t)
        return r
    return []


def abschnitte(reihen_liste, max_versatz=2.0):
    """Zerlegt die Reihen in zusammenhängende Abschnitte (Trapez-Zerlegung),
    damit jeder Abschnitt ohne Sprung im Zickzack gestickt werden kann."""
    offen = []      # [ [ (y, a, b), ... ] ]
    fertig = []
    for y, segs in reihen_liste:
        neu_offen = []
        benutzt_sec = {}
        # Überlappungen zwischen offenen Abschnitten und neuen Segmenten
        ueber = {i: [] for i in range(len(segs))}
        sec_ueber = {k: [] for k in range(len(offen))}
        for k, sec in enumerate(offen):
            _, a0, b0 = sec[-1]
            for i, (a, b) in enumerate(segs):
                if a < b0 and b > a0:
                    ueber[i].append(k)
                    sec_ueber[k].append(i)
        for i, (a, b) in enumerate(segs):
            k = ueber[i][0] if len(ueber[i]) == 1 else None
            if (k is not None and len(sec_ueber[k]) == 1
                    and abs(offen[k][-1][1] - a) <= max_versatz and abs(offen[k][-1][2] - b) <= max_versatz):
                offen[k].append((y, a, b))
                neu_offen.append(offen[k])
                benutzt_sec[k] = True
            else:
                neu_offen.append([(y, a, b)])
        for k, sec in enumerate(offen):
            if k not in benutzt_sec:
                fertig.append(sec)
        offen = neu_offen
    fertig += offen
    return fertig


def _rueck(pts, winkel_grad):
    w = math.radians(winkel_grad)
    c, s = math.cos(w), math.sin(w)
    return [(x * c - y * s, x * s + y * c) for x, y in pts]


def fuellstich_abschnitt(sec, winkel_grad, stichlaenge, zugausgleich, versatz_teile=3,
                         reihen_start=0):
    """Tatami-Füllstich (Ziegelmuster) für einen Abschnitt."""
    pts = []
    for n, (y, a, b) in enumerate(sec):
        a -= zugausgleich
        b += zugausgleich
        idx = reihen_start + n
        off = (idx % versatz_teile) * stichlaenge / versatz_teile
        xs = [a]
        x = math.floor((a - off) / stichlaenge) * stichlaenge + off + stichlaenge
        while x < b - stichlaenge * 0.3:
            if x > a + stichlaenge * 0.3:
                xs.append(x)
            x += stichlaenge
        xs.append(b)
        if n % 2 == 1:
            xs.reverse()
        pts += [(x, y) for x in xs]
    return _rueck(pts, winkel_grad)


def satin_abschnitt(sec, winkel_grad, zugausgleich, max_satin=7.0, stichlaenge_split=4.0):
    """Satinstich: Zickzack, jede Reihe abwechselnd links/rechts.
    Reihen breiter als max_satin werden geteilt (sonst lose Fäden)."""
    pts = []
    for n, (y, a, b) in enumerate(sec):
        a -= zugausgleich
        b += zugausgleich
        seite = (a, b) if n % 2 == 0 else (b, a)
        if not pts:
            pts.append((seite[0], y))
        ziel = seite[1]
        # Zwischenpunkte, falls zu lang
        start = pts[-1][0]
        laenge = abs(ziel - start)
        if laenge > max_satin:
            # Auto-Split: lange Satinstiche teilen, Teilungspunkte versetzt,
            # damit keine sichtbare Einstichlinie entsteht
            teile = int(math.ceil(laenge / stichlaenge_split))
            versatz = ((n * 0.618) % 1.0 - 0.5) * 0.6 / teile
            for t in range(1, teile):
                pts.append((start + (ziel - start) * (t / teile + versatz), y))
        pts.append((ziel, y))
    return _rueck(pts, winkel_grad)


def bester_winkel(poly: Polygon, kandidaten=range(0, 180, 15), abstand=0.8):
    """Winkel, bei dem die Reihen am kürzesten sind (für Satin), plus 95%-Länge."""
    best = (None, 1e9)
    for w in kandidaten:
        r = reihen(poly, w, abstand)
        laengen = [b - a for _, segs in r for a, b in segs]
        if not laengen:
            continue
        p99 = float(np.percentile(laengen, 99))
        if p99 < best[1]:
            best = (w, p99)
    return best


def hauptachse_winkel(poly: Polygon) -> float:
    mrr = poly.minimum_rotated_rectangle
    c = list(mrr.exterior.coords)
    kanten = [(c[i], c[i + 1]) for i in range(2)]
    (p, q) = max(kanten, key=lambda e: math.dist(*e))
    return math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) % 180


# --------------------------------------------------------------------------
# Geradstich
# --------------------------------------------------------------------------

def geradstich(punkte, stichlaenge=2.0, geschlossen=False, ecke_grad=35.0):
    """Steppstich entlang einer Linie mit gleichmäßiger Stichlänge.
    Die Eingabe (z. B. Pixel-Mittellinie oder vektorisierte Kontur) hat oft
    Stützpunkte alle 0,05 mm; die werden NICHT alle zu Einstichen, sonst
    entstehen Einstichnester (Fadenriss). Echte Ecken (Knick > ecke_grad)
    bekommen einen Einstich, damit die Form erhalten bleibt."""
    pts = list(punkte)
    if geschlossen and pts[0] != pts[-1]:
        pts.append(pts[0])
    if len(pts) < 2:
        return pts
    # leicht glätten (Pixeltreppen), Ecken bleiben
    lin = LineString(pts)
    if len(pts) > 3 and lin.length > 0:
        vereinfacht = list(lin.simplify(min(0.05, stichlaenge * 0.05)).coords)
        if len(vereinfacht) >= 2:
            pts = vereinfacht

    def knick(a, b, c):
        v1 = (b[0] - a[0], b[1] - a[1]); v2 = (c[0] - b[0], c[1] - b[1])
        l1 = math.hypot(*v1); l2 = math.hypot(*v2)
        if l1 < 1e-9 or l2 < 1e-9:
            return 0.0
        cosw = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
        return math.degrees(math.acos(cosw))

    # Ecken bestimmen (über ca. 0,3 mm Umgebung gemessen)
    ecken = {0, len(pts) - 1}
    for i in range(1, len(pts) - 1):
        j = i - 1
        while j > 0 and math.dist(pts[j], pts[i]) < 0.3:
            j -= 1
        k = i + 1
        while k < len(pts) - 1 and math.dist(pts[k], pts[i]) < 0.3:
            k += 1
        if knick(pts[j], pts[i], pts[k]) > ecke_grad:
            ecken.add(i)
    # Ecken-Gruppen auf einen Punkt reduzieren
    ecken_l = sorted(ecken)
    out = [pts[0]]
    seg_start = 0
    for e in ecken_l[1:]:
        teil = pts[seg_start:e + 1]
        tl = LineString(teil) if len(teil) >= 2 else None
        if tl is None or tl.length < 1e-6:
            seg_start = e
            continue
        if tl.length < 0.25 and e != len(pts) - 1:
            continue  # zu kurz bis zur nächsten Ecke: Ecke überspringen
        n = max(1, int(math.ceil(tl.length / stichlaenge)))
        for i in range(1, n + 1):
            q = tl.interpolate(tl.length * i / n)
            out.append((q.x, q.y))
        seg_start = e
    if math.dist(out[-1], pts[-1]) > 1e-6:
        out.append(pts[-1])
    return out


def ring_ab_punkt(coords, punkt):
    """Dreht einen geschlossenen Ring so, dass er am nächsten Punkt beginnt."""
    pts = list(coords)[:-1] if coords[0] == coords[-1] else list(coords)
    i = min(range(len(pts)), key=lambda k: math.dist(pts[k], punkt))
    return pts[i:] + pts[:i] + [pts[i]]


def bohnenstich(punkte, stichlaenge=2.0):
    """Dreifachstich (vor-zurück-vor) für kräftige feine Linien."""
    base = geradstich(punkte, stichlaenge)
    out = [base[0]]
    for p, q in zip(base, base[1:]):
        out += [q, p, q]
    return out


def vereinige(polys):
    return unary_union(polys)


# --------------------------------------------------------------------------
# Satin entlang der Mittellinie (für gebogene Striche, Ringe, Konturen)
# --------------------------------------------------------------------------

def _maske(poly: Polygon, px_pro_mm: float):
    minx, miny, maxx, maxy = poly.bounds
    w = int(math.ceil((maxx - minx) * px_pro_mm)) + 6
    h = int(math.ceil((maxy - miny) * px_pro_mm)) + 6
    img = np.zeros((h, w), np.uint8)

    def pts(r):
        a = np.array(r.coords)
        return ((a - [minx, miny]) * px_pro_mm + 3).round().astype(np.int32)

    cv2.fillPoly(img, [pts(poly.exterior)], 1)
    for r in poly.interiors:
        cv2.fillPoly(img, [pts(r)], 0)
    return img, (minx, miny)


_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def mittellinie(poly: Polygon, px_pro_mm: float = 10.0, spur_mm: float = 1.5):
    """Mittellinie als ein einziger Pfad oder Ring. None, wenn die Form
    verzweigt ist (dann ist Füllstich besser)."""
    from skimage.morphology import skeletonize

    img, (ox, oy) = _maske(poly, px_pro_mm)
    sk = skeletonize(img.astype(bool))
    pix = set(zip(*np.nonzero(sk)))
    if len(pix) < 3:
        return None

    def nachbarn(p):
        return [(p[0] + a, p[1] + b) for a, b in _NB if (p[0] + a, p[1] + b) in pix]

    # Äste (Sporne) kürzer als spur_mm abschneiden, mehrfach
    spur = spur_mm * px_pro_mm
    for _ in range(3):
        enden = [p for p in pix if len(nachbarn(p)) == 1]
        geaendert = False
        for e in enden:
            weg = [e]
            vor, cur = None, e
            while True:
                nb = [q for q in nachbarn(cur) if q != vor]
                if len(nb) != 1 or len(weg) > spur:
                    break
                vor, cur = cur, nb[0]
                if len(nachbarn(cur)) > 2:
                    break
                weg.append(cur)
            if len(weg) <= spur and len(nachbarn(cur)) > 2:
                for q in weg:
                    pix.discard(q)
                geaendert = True
        if not geaendert:
            break
    # Ecken-Pixel entfernen, die nur Diagonalverbindungen doppeln
    for p in list(pix):
        nb = nachbarn(p)
        if len(nb) > 2:
            orth = [q for q in nb if q[0] == p[0] or q[1] == p[1]]
            if len(orth) == 2 and (orth[0][0] != orth[1][0] and orth[0][1] != orth[1][1]):
                pix.discard(p)
    grade = {p: len(nachbarn(p)) for p in pix}
    if any(g > 2 for g in grade.values()):
        return None
    enden = [p for p, g in grade.items() if g == 1]
    if len(enden) not in (0, 2):
        return None
    start = enden[0] if enden else next(iter(pix))
    weg = [start]
    besucht = {start}
    cur = start
    while True:
        nb = [q for q in nachbarn(cur) if q not in besucht]
        if not nb:
            break
        cur = nb[0]
        weg.append(cur)
        besucht.add(cur)
    if len(besucht) < len(pix) * 0.95:
        return None
    pts = [((c - 3) / px_pro_mm + ox, (r - 3) / px_pro_mm + oy) for r, c in weg]
    ring = not enden
    linie = LineString(pts + ([pts[0]] if ring else [])).simplify(0.15)
    if linie.length < 1.0:
        return None
    # Glätten (gleitender Mittelwert)
    a = np.array(linie.coords)
    if len(a) > 4:
        a = np.array(G_resample(a, 0.5, ring))
        k = 3
        if ring:
            ap = np.vstack([a[-k:], a, a[:k]])
            a = np.array([ap[i:i + 2 * k + 1].mean(0) for i in range(len(a))])
        else:
            b = a.copy()
            for i in range(1, len(a) - 1):
                lo, hi = max(0, i - k), min(len(a), i + k + 1)
                b[i] = a[lo:hi].mean(0)
            a = b
    return [tuple(p) for p in a], ring


def G_resample(a, schritt, ring):
    linie = LineString(list(a) + ([tuple(a[0])] if ring else []))
    n = max(2, int(linie.length / schritt))
    pts = [linie.interpolate(i * linie.length / n).coords[0] for i in range(n + (0 if ring else 1))]
    return pts


def satin_mittellinie(poly: Polygon, dichte: float, zugausgleich: float, max_breite: float,
                      spur_mm: float = 1.5):
    """Zickzack-Satin quer zur Mittellinie. Rückgabe: (punkte, unterlage) oder None."""
    m = mittellinie(poly, 20.0 if max_breite_mm(poly) < 2 else 10.0, spur_mm)
    if m is None:
        return None
    pts, ring = m
    linie = LineString(pts + ([pts[0]] if ring else []))
    if not ring:
        # Enden bis zum Rand verlängern, damit die Strichenden gedeckt sind
        def verl(p, q):
            d = math.dist(p, q) or 1
            return (p[0] + (p[0] - q[0]) / d * max_breite, p[1] + (p[1] - q[1]) / d * max_breite)
        a = list(linie.coords)
        lang = LineString([verl(a[0], a[min(3, len(a) - 1)])] + a + [verl(a[-1], a[max(-4, -len(a))])])
        lang = lang.intersection(poly.buffer(-0.15))
        teile = _linien(lang)
        if not teile:
            return None
        linie = max(teile, key=lambda g: g.length)
    L = linie.length
    schritt = dichte / 2
    n = int(L / schritt)
    if n < 2:
        return None
    rand = poly.boundary
    out = []
    lp_prev = None
    for i in range(n + 1):
        d = i * schritt
        p = linie.interpolate(d)
        q = linie.interpolate(min(L, d + 0.3)) if d + 0.3 <= L else linie.interpolate(d)
        r = linie.interpolate(max(0, d - 0.3))
        tx, ty = q.x - r.x, q.y - r.y
        tl = math.hypot(tx, ty) or 1
        nx, ny = -ty / tl, tx / tl
        quer = LineString([(p.x - nx * max_breite, p.y - ny * max_breite),
                           (p.x + nx * max_breite, p.y + ny * max_breite)])
        s = quer.intersection(poly)
        seg = None
        for g in _linien(s):
            if g.distance(p) < 0.05:
                seg = g
                break
        if seg is None:
            continue
        c = list(seg.coords)
        a, b = c[0], c[-1]
        # a soll auf der "linken" Seite liegen
        if (a[0] - p.x) * nx + (a[1] - p.y) * ny > 0:
            a, b = b, a
        if math.dist(a, b) > max_breite + 0.5:
            return None  # zu breit an dieser Stelle -> kein Satin
        a = (a[0] - nx * zugausgleich, a[1] - ny * zugausgleich)
        b = (b[0] + nx * zugausgleich, b[1] + ny * zugausgleich)
        out.append(a if len(out) % 2 == 0 else b)
    if len(out) < 4:
        return None
    out = kurze_stiche(out)
    unterlage = [linie.interpolate(i * 2.0).coords[0] for i in range(int(L / 2.0) + 1)]
    return out, unterlage


def mittellinien_netz(poly: Polygon, px_pro_mm: float = 20.0, mit_kanten: bool = False, start_pt=None):
    """Für feine, verzweigte Linien (z. B. Gitter): Mittellinie als ein
    durchgehender Weg (Tiefensuche, Rückwege laufen über schon gestickte
    Linien). Rückgabe: Punktliste in mm oder None."""
    from skimage.morphology import skeletonize

    img, (ox, oy) = _maske(poly, px_pro_mm)
    sk = skeletonize(img.astype(bool))
    pix = set(zip(*np.nonzero(sk)))
    if len(pix) < 2:
        return None

    def nb(p):
        return [(p[0] + a, p[1] + b) for a, b in _NB if (p[0] + a, p[1] + b) in pix]

    dt = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    # kurze Seitenäste (Skelett-Artefakte an Ecken und Enden) entfernen
    r_med = float(np.median([dt[p] for p in pix])) if pix else 1.0
    spur = max(2.0, 1.6 * r_med)
    for _ in range(3):
        geaendert = False
        for e in [p for p in pix if len(nb(p)) == 1]:
            if e not in pix:
                continue
            weg_s = [e]; vor, cur = None, e
            while True:
                n_ = [q for q in nb(cur) if q != vor]
                if len(n_) != 1 or len(weg_s) > max(spur, 3.0 * r_med):
                    break
                vor, cur = cur, n_[0]
                if len(nb(cur)) > 2:
                    break
                weg_s.append(cur)
            # Ast kürzer als der Randabstand am Knoten (+30 %): nur ein Skelett-
            # Artefakt in einer breiteren Stelle (z. B. Ecke eines Strichs)
            if len(weg_s) <= max(spur, 1.3 * float(dt[cur]) + dt[e]) and len(nb(cur)) > 2:
                for q in weg_s:
                    pix.discard(q)
                geaendert = True
        if not geaendert:
            break
    if len(pix) < 2:
        return None

    grad = {p: len(nb(p)) for p in pix}
    knoten = {p for p, g in grad.items() if g != 2}
    if not knoten:
        knoten = {next(iter(pix))}
    # Kanten zwischen Knoten verfolgen
    kanten = []
    gesehen = set()
    for k in knoten:
        for n0 in nb(k):
            if (k, n0) in gesehen:
                continue
            weg = [k, n0]
            vor, cur = k, n0
            while cur not in knoten:
                weiter = [q for q in nb(cur) if q != vor and q not in weg[-3:]]
                if not weiter:
                    break
                vor, cur = cur, weiter[0]
                weg.append(cur)
            gesehen.add((k, n0))
            if len(weg) >= 2:
                gesehen.add((weg[-1], weg[-2]))
                kanten.append(weg)
    if not kanten:
        return None
    # Tiefensuche über die Kanten
    adj = {}
    for i, w in enumerate(kanten):
        adj.setdefault(w[0], []).append((i, False))
        adj.setdefault(w[-1], []).append((i, True))
    if start_pt is not None:
        # am Knoten beginnen, der dem letzten Stich am nächsten liegt (kurze
        # Verbindung zum vorigen Buchstaben -> kein Fadenschnitt nötig)
        sx = (start_pt[0] - ox) * px_pro_mm + 3
        sy = (start_pt[1] - oy) * px_pro_mm + 3
        start = min(adj, key=lambda p: (p[1] - sx) ** 2 + (p[0] - sy) ** 2)
    else:
        start = min(adj, key=lambda p: len(adj[p]))  # möglichst an einem Ende beginnen
    benutzt = set()
    pfad = [start]

    def dfs(knoten_p):
        for i, rueck in adj.get(knoten_p, []):
            if i in benutzt:
                continue
            benutzt.add(i)
            w = kanten[i][::-1] if rueck else kanten[i]
            pfad.extend(w[1:])
            dfs(w[-1])
            pfad.extend(w[::-1][1:])  # zurück

    import sys
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
    if mit_kanten:
        schritte = []  # (punkte_mm, neu)

        def mm(w):
            return [((c - 3) / px_pro_mm + ox, (r - 3) / px_pro_mm + oy) for r, c in w]

        def radien(w):
            return [float(dt[p]) / px_pro_mm for p in w]

        def dfs2(knoten_p):
            for i, rueck in adj.get(knoten_p, []):
                if i in benutzt:
                    continue
                benutzt.add(i)
                w = kanten[i][::-1] if rueck else kanten[i]
                frei = (len(adj.get(w[0], [])) == 1, len(adj.get(w[-1], [])) == 1)
                schritte.append((mm(w), True, frei, radien(w)))
                dfs2(w[-1])
                schritte.append((mm(w[::-1]), False, (False, False), None))

        dfs2(start)
        while schritte and not schritte[-1][1]:
            schritte.pop()  # Rückwege am Ende sind unnötig
        return schritte
    dfs(start)
    pts = [((c - 3) / px_pro_mm + ox, (r - 3) / px_pro_mm + oy) for r, c in pfad]
    linie = LineString(pts).simplify(0.15) if len(pts) > 1 else None
    if linie is None or linie.length < 0.5:
        return None
    return list(linie.coords)


def satin_entlang(linie: LineString, poly: Polygon, dichte: float, zugausgleich: float,
                  max_breite: float, verlaengern=(False, False), start_seite: int = 0):
    """Zickzack-Satin entlang einer Linie, Breite = lokale Breite der Form."""
    a = list(linie.coords)
    if len(a) < 2:
        return []
    if verlaengern[0] or verlaengern[1]:
        def verl(p, q):
            d = math.dist(p, q) or 1
            return (p[0] + (p[0] - q[0]) / d * max_breite, p[1] + (p[1] - q[1]) / d * max_breite)
        if verlaengern[0]:
            a = [verl(a[0], a[min(2, len(a) - 1)])] + a
        if verlaengern[1]:
            a = a + [verl(a[-1], a[max(-3, -len(a))])]
        teile = _linien(LineString(a).intersection(poly.buffer(-0.1)))
        if not teile:
            return []
        linie = max(teile, key=lambda g: g.length)
    else:
        linie = LineString(a)
    L = linie.length
    schritt = dichte / 2
    n = max(1, int(L / schritt))
    out = []
    for i in range(n + 1):
        d = min(L, i * schritt)
        p = linie.interpolate(d)
        q = linie.interpolate(min(L, d + 0.25)); r = linie.interpolate(max(0, d - 0.25))
        tx, ty = q.x - r.x, q.y - r.y
        tl = math.hypot(tx, ty) or 1
        nx, ny = -ty / tl, tx / tl
        quer = LineString([(p.x - nx * max_breite, p.y - ny * max_breite),
                           (p.x + nx * max_breite, p.y + ny * max_breite)])
        seg = None
        for g in _linien(quer.intersection(poly)):
            if g.distance(p) < 0.05:
                seg = g
                break
        if seg is None:
            continue
        c = list(seg.coords)
        pa, pb = c[0], c[-1]
        if (pa[0] - p.x) * nx + (pa[1] - p.y) * ny > 0:
            pa, pb = pb, pa
        # an Kreuzungen nicht über die halbe Maximalbreite hinaus
        def kappen(e, s_):
            dd = math.dist(e, (p.x, p.y))
            if dd > max_breite / 2:
                return (p.x + s_ * nx * max_breite / 2, p.y + s_ * ny * max_breite / 2)
            return e
        pa, pb = kappen(pa, -1), kappen(pb, 1)
        pa = (pa[0] - nx * zugausgleich, pa[1] - ny * zugausgleich)
        pb = (pb[0] + nx * zugausgleich, pb[1] + ny * zugausgleich)
        out.append(pa if (len(out) + start_seite) % 2 == 0 else pb)
    return kurze_stiche(out, min_abstand=max(0.25, dichte * 0.7))


KLEMMEN = True
KUERZEN = False  # Kürzen an Knoten brachte mehr Flicken und Stiche (A/B-Test 100 mm)


def satin_netz(poly: Polygon, dichte: float, zugausgleich: float, max_breite: float, start_pt=None):
    """Satinsäulen entlang aller Äste der Mittellinie (kleine Schrift,
    Schreibschrift, feine Linien). Die Säulenbreite kommt aus dem
    Randabstand auf der Mittellinie – dadurch keine Querstiche durch
    Nachbarstriche an Kreuzungen. Rückwege laufen als Steppstich unter
    bereits gestickten Säulen."""
    schritte = mittellinien_netz(poly, 20.0, mit_kanten=True, start_pt=start_pt)
    if not schritte:
        return None
    pts = []
    huelle = poly.buffer(zugausgleich + 0.05)
    huelle_rand = huelle.boundary
    gedeckt = []          # Knoten (Kreuzungen), über die schon eine Säule läuft

    def schon(p):
        return any(math.dist(p, q) < 0.15 for q in gedeckt)

    for weg, neu, frei, rad in schritte:
        if not neu:
            pts += geradstich(list(LineString(weg).simplify(0.08).coords), 1.5)[1:]
            continue
        rad = list(rad)
        if len(rad) > 4:
            # an Kreuzungen wird der Randabstand größer (Inkreis des Knotens):
            # Säulenbreite auf die typische Breite des Astes begrenzen, sonst
            # entstehen fächerförmige Stichhaufen
            m = float(np.median(rad))
            rad = [min(x, 1.15 * m) for x in rad]
        # Säulen, die an einem schon gestickten Knoten ankommen, enden kurz
        # vorher (0,4 mm Überlappung) statt erneut über den Knoten zu laufen
        kuerzen = [0.0, 0.0]
        for k, idx in ((0, 0), (1, -1)):
            if KUERZEN and not frei[k] and schon(weg[idx]):
                kuerzen[k] = max(0.0, rad[idx] - 0.4)
        z = _saeule(weg, rad, dichte, zugausgleich, max_breite / 2, frei, kuerzen)
        # Einstiche, die (durch Glättung in engen Kurven oder verlängerte
        # Enden) über den Rand + Zugausgleich hinausragen, auf den Rand holen
        z = [p if huelle.contains(Point(p)) or not KLEMMEN else nearest_points(huelle_rand, Point(p))[0].coords[0] for p in z]
        pts += z if len(z) >= 2 else weg
        for k, idx in ((0, 0), (1, -1)):
            if not frei[k]:
                gedeckt.append(tuple(weg[idx]))
    return pts if len(pts) >= 2 else None


def _saeule(weg, rad, dichte, zug, r_max, frei, kuerzen=(0.0, 0.0)):
    a = np.array(weg, float)
    r = np.array(rad, float)
    if len(a) < 2:
        return []
    if kuerzen[0] or kuerzen[1]:
        d0 = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
        L0 = d0[-1]
        s0, s1 = kuerzen[0], L0 - kuerzen[1]
        if s1 - s0 < 0.3:
            # Ast kürzer als die Überlappung: mittig kurz halten
            s0, s1 = max(0.0, L0 / 2 - 0.15), min(L0, L0 / 2 + 0.15)
        t = np.concatenate([[s0], d0[(d0 > s0) & (d0 < s1)], [s1]])
        a = np.stack([np.interp(t, d0, a[:, 0]), np.interp(t, d0, a[:, 1])], 1)
        r = np.interp(t, d0, r)
    # glätten (gleitender Mittelwert), Enden fest
    if len(a) > 6:
        k = 3
        b = a.copy(); rb = r.copy()
        for i in range(1, len(a) - 1):
            lo, hi = max(0, i - k), min(len(a), i + k + 1)
            b[i] = a[lo:hi].mean(0); rb[i] = r[lo:hi].mean()
        a, r = b, rb
    # Bogenlänge
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
    L = d[-1]
    if L < 0.05:
        return []
    # freie Enden bis zur Spitze verlängern (Rundung wird mitgestickt)
    vor = r[0] * 0.8 if frei[0] else 0.0
    nach = r[-1] * 0.8 if frei[1] else 0.0
    schritt = dichte / 2
    n = max(2, int((L + vor + nach) / schritt))
    out = []
    for i in range(n + 1):
        s_ = -vor + (L + vor + nach) * i / n
        sc = min(max(s_, 0), L)
        x = np.interp(sc, d, a[:, 0]); y = np.interp(sc, d, a[:, 1])
        rr = np.interp(sc, d, r)
        s1, s2 = max(0, sc - 0.3), min(L, sc + 0.3)
        tx = np.interp(s2, d, a[:, 0]) - np.interp(s1, d, a[:, 0])
        ty = np.interp(s2, d, a[:, 1]) - np.interp(s1, d, a[:, 1])
        tl = math.hypot(tx, ty) or 1.0
        tx, ty = tx / tl, ty / tl
        if s_ < 0:
            x, y = x + tx * s_, y + ty * s_
            rr = rr * math.sqrt(max(0.0, 1 - (s_ / max(vor, 1e-6)) ** 2))
        elif s_ > L:
            ue = s_ - L
            x, y = x + tx * ue, y + ty * ue
            rr = rr * math.sqrt(max(0.0, 1 - (ue / max(nach, 1e-6)) ** 2))
        rr = min(rr, r_max) + zug
        nx, ny = -ty, tx
        seite = 1 if i % 2 == 0 else -1
        out.append((x + seite * nx * rr, y + seite * ny * rr))
    return kurze_stiche(out)



def strich_breite(poly: Polygon, px_pro_mm: float = 40.0) -> float:
    """Typische Strichbreite: 2 × Median des Randabstands auf der Mittellinie.
    Robust gegen Kreuzungen, Knoten und unruhige Kanten."""
    from skimage.morphology import skeletonize

    img, _ = _maske(poly, px_pro_mm)
    dt = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    sk = skeletonize(img.astype(bool))
    werte = dt[sk]
    if len(werte) == 0:
        return 2 * float(dt.max()) / px_pro_mm
    return 2 * float(np.median(werte)) / px_pro_mm


def kurze_stiche(zickzack, min_abstand=0.25, faktor=0.4):
    """Kurze Stiche an Innenkurven: liegen zwei Einstiche derselben Seite
    zu dicht beieinander, wird der zweite Stich verkürzt (Richtung Gegenseite).
    Verhindert Fadenhäufung und Stoffschäden an engen Rundungen."""
    pts = list(zickzack)
    for i in range(2, len(pts)):
        if math.dist(pts[i], pts[i - 2]) < min_abstand:
            gegen = pts[i - 1]
            x, y = pts[i]
            pts[i] = (x + (gegen[0] - x) * faktor, y + (gegen[1] - y) * faktor)
    return pts


def abdeckung(poly: Polygon, punkte, px_pro_mm: float = 20.0, faden_mm: float = 0.4,
              rand_mm: float = 0.2, extra_rand_mm: float = 0.0):
    """Wie gut decken die Stiche die Vorlage ab? Rückgabe: (fehlend_anteil,
    größte_lücke_mm2, über_rand_anteil). Fehlend = Vorlagenfläche (ohne
    schmalen Randsaum), die von keinem Stich getroffen wird."""
    rahmen = int(math.ceil((extra_rand_mm + 2 * rand_mm) * px_pro_mm)) + 2
    img, (ox, oy) = _maske(poly, px_pro_mm)
    img = cv2.copyMakeBorder(img, rahmen, rahmen, rahmen, rahmen, cv2.BORDER_CONSTANT, value=0)
    ox -= rahmen / px_pro_mm; oy -= rahmen / px_pro_mm
    h, w = img.shape
    st = np.zeros_like(img)
    if len(punkte) >= 2:
        a = np.array(punkte, float)
        a = ((a - [ox, oy]) * px_pro_mm + 3).round().astype(np.int32)
        cv2.polylines(st, [a.reshape(-1, 1, 2)], False, 1, max(1, int(round(faden_mm * px_pro_mm))))
    r = max(1, int(round(rand_mm * px_pro_mm)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    kern = cv2.erode(img, k)
    if kern.sum() == 0:
        kern = img
    fehlt = (kern > 0) & (st == 0)
    anz, lab, stats, _ = cv2.connectedComponentsWithStats(fehlt.astype(np.uint8), connectivity=8)
    groesste = (stats[1:, cv2.CC_STAT_AREA].max() / px_pro_mm ** 2) if anz > 1 else 0.0
    ra = 2 * r + int(round(extra_rand_mm * px_pro_mm))
    aussen = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ra + 1, 2 * ra + 1)))
    ueber = ((st > 0) & (aussen == 0)).sum() / max(1, (st > 0).sum())
    return float(fehlt.sum() / max(1, (kern > 0).sum())), float(groesste), float(ueber)


def fehlstellen(poly: Polygon, punkte, px_pro_mm: float = 20.0, faden_mm: float = 0.4,
                rand_mm: float = 0.2, min_mm2: float = 0.03, saum_mm: float = 0.35):
    """Flächen der Vorlage, die von keinem Stich getroffen werden (z. B.
    abgeschnittene Spitzen und Haken), als Polygone in mm – bereits mit der
    Vorlage geschnitten und um einen Saum erweitert, damit ein Flicken
    sauber an die vorhandenen Stiche anschließt."""
    img, (ox, oy) = _maske(poly, px_pro_mm)
    st = np.zeros_like(img)
    if len(punkte) >= 2:
        a = np.array(punkte, float)
        a = ((a - [ox, oy]) * px_pro_mm + 3).round().astype(np.int32)
        cv2.polylines(st, [a.reshape(-1, 1, 2)], False, 1, max(1, int(round(faden_mm * px_pro_mm))))
    r = max(1, int(round(rand_mm * px_pro_mm)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    kern = cv2.erode(img, k)
    fehlt = ((kern > 0) & (st == 0)).astype(np.uint8)
    cs, _ = cv2.findContours(fehlt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if cv2.contourArea(c) / px_pro_mm ** 2 < min_mm2 and len(c) < 6:
            continue
        pts = (c.reshape(-1, 2).astype(float) - 3) / px_pro_mm + [ox, oy]
        if len(pts) >= 3:
            g = Polygon(pts).buffer(0)
        else:
            from shapely.geometry import MultiPoint
            g = MultiPoint([tuple(p) for p in pts]).convex_hull
        g = g.buffer(saum_mm).intersection(poly)
        if g.area / 1.0 < min_mm2:
            continue
        for t in getattr(g, "geoms", [g]):
            if isinstance(t, Polygon) and t.area >= min_mm2:
                out.append(t)
    return out


def weg_innen(poly: Polygon, a, b, px_pro_mm: float = 10.0, stich: float = 1.5):
    """Kürzester Laufstich-Weg von a nach b, der innerhalb der Form bleibt
    (für Verbindungen unter der Decklage statt Sprung + Fadenschnitt)."""
    from shapely.geometry import LineString
    if LineString([a, b]).within(poly.buffer(-0.2)):
        return geradstich([a, b], stich)[1:]
    from skimage.graph import MCP_Geometric
    # Kosten: Innenbereich (0,25 mm vom Rand) billig, Randsaum teuer,
    # außerhalb verboten -> der Laufstich bleibt unter der Decklage
    img, (ox, oy) = _maske(poly.buffer(0.1), px_pro_mm)
    dt = cv2.distanceTransform(img, cv2.DIST_L2, 3) / px_pro_mm
    kosten = np.where(img > 0, np.where(dt >= 0.35, 1.0, 20.0), 1e6)

    def zu_px(p):
        r = int(round((p[1] - oy + 0.1) * px_pro_mm + 3)); c = int(round((p[0] - ox + 0.1) * px_pro_mm + 3))
        return min(max(r, 0), img.shape[0] - 1), min(max(c, 0), img.shape[1] - 1)

    m = MCP_Geometric(kosten)
    m.find_costs([zu_px(a)], [zu_px(b)])
    pfad = m.traceback(zu_px(b))
    pts = [((c - 3) / px_pro_mm + ox - 0.1, (r - 3) / px_pro_mm + oy - 0.1) for r, c in pfad]
    pts = [a] + pts[1:-1] + [b]
    lin = LineString(pts).simplify(0.1)
    return geradstich(list(lin.coords), stich)[1:]


class Einstichraster:
    """Merkt sich die schon gesetzten Einstiche (Raster-Hash) und sagt, wie
    viele davon im Umkreis r liegen."""

    def __init__(self, r: float = 0.5):
        self.r = r
        self.zellen = {}

    def _z(self, p):
        return (int(math.floor(p[0] / self.r)), int(math.floor(p[1] / self.r)))

    def anzahl(self, p):
        zx, zy = self._z(p)
        n = 0
        r2 = self.r * self.r
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for q in self.zellen.get((zx + dx, zy + dy), ()):
                    if (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 <= r2:
                        n += 1
        return n

    def add(self, p):
        self.zellen.setdefault(self._z(p), []).append(p)


def ausduennen(punkte, raster: Einstichraster, max_nachbarn: int = 7, max_stich: float = 7.0, form=None):
    """Entfernt Einstiche in Stichhäufungen (Kreuzungen von Satinsäulen,
    Innenkurven): liegen im Umkreis r schon max_nachbarn Einstiche, wird der
    Punkt ausgelassen, solange der entstehende Stich nicht zu lang wird.
    Profi-Praxis: dichte Einstichnester auf ca. 2 mm sind die häufigste
    Ursache für Fadenriss und Knoten. Rückgabe: (neue Punkte, entfernt)."""
    if len(punkte) < 3:
        for p in punkte:
            raster.add(p)
        return list(punkte), 0
    out = [punkte[0]]
    raster.add(punkte[0])
    weg = 0
    for i in range(1, len(punkte) - 1):
        p = punkte[i]
        neu_len = math.dist(out[-1], punkte[i + 1])
        # nur auslassen, wenn der neue Stich nicht länger wird als der längere
        # der beiden bisherigen (Satin-Zickzack: gleiche Seite -> kurz);
        # Laufstiche und Sehnen über Freiflächen bleiben unberührt
        kurz = neu_len <= 1.02 * max(math.dist(out[-1], p), math.dist(p, punkte[i + 1]))
        # Laufstiche (Rückwege über schon gestickte Säulen): bis 3 mm
        # zusammenfassen, solange der Stich innerhalb der Form bleibt
        lauf_ok = (not kurz and form is not None and neu_len <= 3.0
                   and form.contains(LineString([out[-1], punkte[i + 1]])))
        if kurz and form is not None and neu_len > 0.3:
            # auch der zusammengefasste Satin-Stich muss in der Form bleiben
            kurz = form.buffer(0.3).contains(LineString([out[-1], punkte[i + 1]]))
        if raster.anzahl(p) >= max_nachbarn and neu_len <= max_stich and (kurz or lauf_ok):
            weg += 1
            continue
        out.append(p)
        raster.add(p)
    out.append(punkte[-1])
    raster.add(punkte[-1])
    return out, weg
