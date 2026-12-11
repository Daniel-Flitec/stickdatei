"""Masken -> Polygone (in mm) und Stichgeometrie (Füllstich, Satin, Geradstich)."""
from __future__ import annotations

import math

import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, GeometryCollection
from shapely.ops import unary_union
from shapely.validation import make_valid


# --------------------------------------------------------------------------
# Maske -> Polygone
# --------------------------------------------------------------------------

def maske_zu_polygonen(maske: np.ndarray, px_pro_mm: float, glaettung_mm: float = 0.08,
                       min_flaeche_mm2: float = 0.4) -> list[Polygon]:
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
            teile = int(math.ceil(laenge / stichlaenge_split))
            for t in range(1, teile):
                pts.append((start + (ziel - start) * t / teile, y))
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

def geradstich(punkte, stichlaenge=2.0, geschlossen=False):
    pts = list(punkte)
    if geschlossen and pts[0] != pts[-1]:
        pts.append(pts[0])
    if len(pts) < 2:
        return pts
    out = [pts[0]]
    for p, q in zip(pts, pts[1:]):
        d = math.dist(p, q)
        if d < 1e-6:
            continue
        n = max(1, int(math.ceil(d / stichlaenge)))
        for i in range(1, n + 1):
            out.append((p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n))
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


def satin_mittellinie(poly: Polygon, dichte: float, zugausgleich: float, max_breite: float):
    """Zickzack-Satin quer zur Mittellinie. Rückgabe: (punkte, unterlage) oder None."""
    m = mittellinie(poly)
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
    unterlage = [linie.interpolate(i * 2.0).coords[0] for i in range(int(L / 2.0) + 1)]
    return out, unterlage
