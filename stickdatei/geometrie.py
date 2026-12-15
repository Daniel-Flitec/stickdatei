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


SPITZE_FAKTOR = 1.0  # Ast bleibt, wenn er mehr als 1 Strichhalbbreite über den Knoten hinausragt


def mittellinien_netz(poly: Polygon, px_pro_mm: float = 20.0, mit_kanten: bool = False, start_pt=None,
                      min_ast_mm: float = 0.0):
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
    # Strichzeichnung: ausgefranste Strichränder (Fellstriche) erzeugen viele
    # kurze Skelett-Sporne; die würden als Zickzack-Äste gestickt. Äste unter
    # min_ast_mm, die an einem Knoten enden, sind dann immer Artefakte.
    ast_min_px = min_ast_mm * px_pro_mm
    for _ in range(3 if ast_min_px <= 0 else 6):
        geaendert = False
        for e in [p for p in pix if len(nb(p)) == 1]:
            if e not in pix:
                continue
            weg_s = [e]; vor, cur = None, e
            while True:
                n_ = [q for q in nb(cur) if q != vor]
                if len(n_) != 1 or len(weg_s) > max(spur, 3.0 * r_med, ast_min_px):
                    break
                vor, cur = cur, n_[0]
                if len(nb(cur)) > 2:
                    break
                weg_s.append(cur)
            # Ast kürzer als der Randabstand am Knoten (+30 %): nur ein Skelett-
            # Artefakt in einer breiteren Stelle (z. B. Ecke eines Strichs)
            # Ausnahme Spitzen (z. B. Mittelzacke des „w“, Kehre oben im „r“):
            # ragt der Ast deutlich über den Inkreis am Knoten hinaus, ist er
            # ein echter Strich und bleibt erhalten
            ueberstand = len(weg_s) + float(dt[e]) - float(dt[cur])
            # Kurze Äste sind nur dann Artefakte, wenn sie kaum über den
            # Inkreis am Knoten hinausragen (Ecken-Sporn ≈ 0,4 × Radius). Kurze
            # echte Striche (Schenkel eines fetten „H“, Arme von „E“, „F“, „k“
            # in kleiner Blockschrift) ragen um mehr als den Radius hinaus.
            artefakt = (ueberstand < SPITZE_FAKTOR * r_med
                        or (len(weg_s) <= spur and ueberstand < 1.2 * float(dt[cur])))
            if ast_min_px > 0 and len(nb(cur)) > 2 and len(weg_s) < ast_min_px:
                artefakt, spur_ok = True, True
            else:
                spur_ok = len(weg_s) <= max(spur, 1.3 * float(dt[cur]) + dt[e])
            if spur_ok and artefakt and len(nb(cur)) > 2:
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


def _weg_kostenkarte(poly: Polygon, px_pro_mm: float, gestickt=None):
    # Kosten: Innenbereich (0,35 mm vom Rand) billig, Randsaum teuer,
    # außerhalb verboten -> der Laufstich bleibt unter der Decklage
    img, (ox, oy) = _maske(poly.buffer(0.1), px_pro_mm)
    dt = cv2.distanceTransform(img, cv2.DIST_L2, 3) / px_pro_mm
    kosten = np.where(img > 0, np.where(dt >= 0.35, 1.0, 20.0), 1e6)
    if gestickt is not None and not gestickt.is_empty:
        # schon gestickte Säulen meiden: Laufstiche oben auf dem Satin wären
        # sichtbar, unter noch folgenden Säulen verschwinden sie
        g = np.zeros_like(img)
        def ring(cs):
            return np.round(np.array([((x - ox + 0.1) * px_pro_mm + 3, (y - oy + 0.1) * px_pro_mm + 3)
                                      for x, y in cs])).astype(np.int32)
        for q in _polys(gestickt):
            cv2.fillPoly(g, [ring(q.exterior.coords)], 1)
            for h in q.interiors:
                cv2.fillPoly(g, [ring(h.coords)], 0)
        kosten = np.where((g > 0) & (kosten < 1e6), kosten * GESTICKT_KOSTEN, kosten)

    def zu_px(p):
        r = int(round((p[1] - oy + 0.1) * px_pro_mm + 3)); c = int(round((p[0] - ox + 0.1) * px_pro_mm + 3))
        return min(max(r, 0), img.shape[0] - 1), min(max(c, 0), img.shape[1] - 1)

    def zu_mm(rc):
        r, c = rc
        return ((c - 3) / px_pro_mm + ox - 0.1, (r - 3) / px_pro_mm + oy - 0.1)
    return kosten, zu_px, zu_mm


GESTICKT_KOSTEN = 25.0


def wege_innen(poly: Polygon, a, ziele, px_pro_mm: float = 10.0, gestickt=None):
    """Kosten (mm, Strafaufschlag über gestickten Flächen) und Rückverfolgung
    von a zu mehreren Zielen mit einer einzigen Suche."""
    from skimage.graph import MCP_Geometric
    kosten, zu_px, zu_mm = _weg_kostenkarte(poly, px_pro_mm, gestickt)
    m = MCP_Geometric(kosten)
    cum, _ = m.find_costs([zu_px(a)])
    return [float(cum[zu_px(z)]) / px_pro_mm for z in ziele]


def weg_innen(poly: Polygon, a, b, px_pro_mm: float = 10.0, stich: float = 1.5, gestickt=None):
    """Kürzester Laufstich-Weg von a nach b, der innerhalb der Form bleibt
    (für Verbindungen unter der Decklage statt Sprung + Fadenschnitt)."""
    from shapely.geometry import LineString
    if LineString([a, b]).within(poly.buffer(-0.2)) and (
            gestickt is None or gestickt.is_empty or LineString([a, b]).intersection(gestickt).length < 0.3):
        return geradstich([a, b], stich)[1:]
    from skimage.graph import MCP_Geometric
    kosten, zu_px, zu_mm = _weg_kostenkarte(poly, px_pro_mm, gestickt)
    m = MCP_Geometric(kosten)
    m.find_costs([zu_px(a)], [zu_px(b)])
    pfad = m.traceback(zu_px(b))
    pts = [zu_mm(rc) for rc in pfad]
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
    # Die eigenen letzten Einstiche (gleiche Säule, beide Seiten) zählen
    # nicht: normaler Satin auf 1 mm breiter Säule hat von Natur aus ~6
    # Einstiche im Umkreis 0,5 mm. Ein Nest entsteht nur, wenn ein ANDERER
    # Durchgang (Kreuzung, Überlappung, Rückweg) an dieselbe Stelle sticht.
    # Früher wurden schmale Säulen auf ganzer Länge ausgedünnt (Lücken bis
    # 1 mm je Seite, Probestick „nicht dicht genug“).
    warte = []

    def merken(q):
        warte.append(q)
        if len(warte) > EIGENE_EINSTICHE:
            raster.add(warte.pop(0))
    out = [punkte[0]]
    merken(punkte[0])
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
        merken(p)
    out.append(punkte[-1])
    merken(punkte[-1])
    for q in warte:
        raster.add(q)
    return out, weg


EIGENE_EINSTICHE = 8  # so viele zuletzt gesetzte Einstiche gelten als „eigene“ Säule


def striche(poly: Polygon, px_pro_mm: float = 20.0, start_pt=None, ueberlapp_mm: float = 0.3):
    """Zerlegt eine verbundene Form (z. B. Schreibschrift-Wort) in einzelne
    Striche, wie ein Digitalisierer es von Hand tut: An jeder Kreuzung läuft
    der Strich in die Richtung weiter, die am geradesten anschließt. Jeder
    Strich bekommt seine eigene Teilfläche (mit kleiner Überlappung), damit
    er als einfache, saubere Satinsäule gestickt werden kann – so wie ein
    einzelner Buchstabe ohne Abzweigungen.
    Rückgabe: Liste von Teilflächen (Polygon) in Stickreihenfolge, oder None."""
    from scipy import ndimage

    schritte = mittellinien_netz(poly, px_pro_mm, mit_kanten=True)
    if not schritte:
        return None
    kanten = [(np.array(w, float), float(np.median(r)) if r else 0.3) for w, neu, frei, r in schritte if neu]
    if not kanten:
        return None
    r_typ = float(np.median([k[1] for k in kanten]))
    # Knoten: Endpunkte, die näher als ~1 Strichbreite beieinander liegen, sind ein Knoten
    enden = []
    for i, (w, _) in enumerate(kanten):
        enden.append((i, 0, w[0])); enden.append((i, 1, w[-1]))
    knoten_id = {}
    zentren = []
    for i, s, p in enden:
        for k, z in enumerate(zentren):
            if math.dist(p, z) < 1.2 * r_typ + 0.1:
                knoten_id[(i, s)] = k
                break
        else:
            knoten_id[(i, s)] = len(zentren)
            zentren.append(tuple(p))
    # Kanten, die ganz innerhalb eines Knotens liegen, entfallen
    echte = [i for i in range(len(kanten)) if knoten_id[(i, 0)] != knoten_id[(i, 1)]
             or LineString(kanten[i][0]).length > 2.5 * r_typ]
    if not echte:
        return None

    def richtung(i, s):
        """Richtung der Kante i, vom Knoten weg (s=0 Anfang, s=1 Ende), gemessen über ~1,5 r."""
        w = kanten[i][0] if s == 0 else kanten[i][0][::-1]
        L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(w, axis=0).T))])
        j = int(np.searchsorted(L, max(1.5 * r_typ, 0.6)))
        j = min(max(j, 1), len(w) - 1)
        v = w[j] - w[0]
        n = math.hypot(*v) or 1.0
        return v / n

    # an jedem Knoten die Kantenenden paaren, die am geradesten durchlaufen
    am_knoten = {}
    for i in echte:
        for s in (0, 1):
            am_knoten.setdefault(knoten_id[(i, s)], []).append((i, s))
    partner = {}
    for k, ends in am_knoten.items():
        paare = []
        for a in range(len(ends)):
            for b in range(a + 1, len(ends)):
                if ends[a][0] == ends[b][0]:
                    continue
                d1, d2 = richtung(*ends[a]), richtung(*ends[b])
                abw = math.degrees(math.acos(max(-1.0, min(1.0, float(-(d1 @ d2))))))
                paare.append((abw, ends[a], ends[b]))
        paare.sort()
        frei = set(ends)
        for abw, ea, eb in paare:
            if abw > 55 or ea not in frei or eb not in frei:
                continue
            partner[ea] = eb; partner[eb] = ea
            frei.discard(ea); frei.discard(eb)
    # Ketten bilden
    benutzt = set()
    ketten = []
    for i0 in echte:
        if i0 in benutzt:
            continue
        # zum Kettenanfang laufen
        i, s = i0, 0
        gesehen = {i0}
        while (i, s) in partner:
            j, t = partner[(i, s)]
            if j in gesehen:
                break
            gesehen.add(j)
            i, s = j, 1 - t
        # (i, s) ist jetzt ein freies Ende: von dort die Kette ablaufen
        kette = []
        cur, ende = i, s
        while cur not in benutzt:
            benutzt.add(cur)
            w = kanten[cur][0] if ende == 0 else kanten[cur][0][::-1]
            kette.append(w)
            weiter = partner.get((cur, 1 - ende))
            if weiter is None:
                break
            cur, ende = weiter
        ketten.append(np.concatenate(kette))
    # Spitzen (spitz zulaufende Zacken, z. B. Mitte des „w“): Endet ein Strich
    # an einem Knoten, von dem ein kurzer Ast zu einer freien Spitze führt,
    # und zeigt er ungefähr in diese Richtung, läuft er bis in die Spitze
    # weiter (beide Striche teilen sich die Spitze, wie von Hand digitalisiert)
    grad_k = {k: len(v) for k, v in am_knoten.items()}
    unpaar = {}
    for k, ends in am_knoten.items():
        for e_ in ends:
            if e_ not in partner and len(ends) >= 3:
                unpaar[tuple(np.round(kanten[e_[0]][0][0 if e_[1] == 0 else -1], 6))] = (e_, k)
    for ki, kette in enumerate(ketten):
        for seite in (0, 1):
            p = tuple(np.round(kette[0 if seite == 0 else -1], 6))
            if p not in unpaar:
                continue
            (i, s_), k = unpaar[p]
            d_in = -richtung(i, s_)  # Richtung in den Knoten hinein
            best = None
            for (j, t) in am_knoten[k]:
                if j == i:
                    continue
                grenze_abw = 80.0
                if (j, t) in partner:
                    # Ast gehört schon zu einem Strich: nur teilen, wenn beide
                    # ähnlich steil hineinlaufen (Zacke), nicht bei geradem
                    # Durchlauf (Stamm des „r“)
                    pj = partner[(j, t)]
                    dev_p = math.degrees(math.acos(max(-1.0, min(1.0, float(-(richtung(*pj) @ richtung(j, t)))))))
                    grenze_abw = min(80.0, dev_p + 25.0)
                ander = knoten_id[(j, 1 - t)]
                lang = LineString(kanten[j][0]).length
                if grad_k.get(ander, 1) != 1 or lang > 4 * r_typ + 1.0:
                    continue  # kein Zacken mit freier Spitze
                abw = math.degrees(math.acos(max(-1.0, min(1.0, float(d_in @ richtung(j, t))))))
                if abw <= grenze_abw and (best is None or abw < best[0]):
                    best = (abw, j, t)
            if best is None:
                continue
            _, j, t = best
            w = kanten[j][0] if t == 0 else kanten[j][0][::-1]
            if seite == 1:
                kette = np.concatenate([kette, w])
            else:
                kette = np.concatenate([w[::-1], kette])
        ketten[ki] = kette
    if not ketten:
        return None
    # Randabstand (halbe Strichbreite) entlang jeder Kette aus der Originalform
    img, (ox, oy) = _maske(poly, px_pro_mm)
    dtm = cv2.distanceTransform(img, cv2.DIST_L2, 5) / px_pro_mm
    grad = {k: len(v) for k, v in am_knoten.items()}

    def frei_ende(p):
        # freies Strichende: kein anderer Strich in der Nähe
        for kk, z in enumerate(zentren):
            if math.dist(p, z) < 1.2 * r_typ + 0.1:
                return grad.get(kk, 1) <= 1
        return True

    out = []
    for k in ketten:
        # doppelte Punkte an den Kettengliedern entfernen
        k2 = [tuple(k[0])]
        for q in k[1:]:
            if math.dist(q, k2[-1]) > 1e-6:
                k2.append(tuple(q))
        if len(k2) < 2:
            continue
        rad = []
        for x, y in k2:
            c = int(round((x - ox) * px_pro_mm + 3)); r = int(round((y - oy) * px_pro_mm + 3))
            r = min(max(r, 0), img.shape[0] - 1); c = min(max(c, 0), img.shape[1] - 1)
            rad.append(float(dtm[r, c]))
        out.append((k2, rad, (frei_ende(k2[0]), frei_ende(k2[-1]))))
    if not out:
        return None
    # Reihenfolge: jeweils der nächstgelegene Strich, passende Richtung
    pos = start_pt if start_pt is not None else out[0][0][0]
    rest = out
    folge = []
    while rest:
        j = min(range(len(rest)), key=lambda q: min(math.dist(pos, rest[q][0][0]), math.dist(pos, rest[q][0][-1])))
        w, rad, fr = rest.pop(j)
        if math.dist(pos, w[-1]) < math.dist(pos, w[0]):
            w, rad, fr = w[::-1], rad[::-1], (fr[1], fr[0])
        folge.append((w, rad, fr))
        pos = w[-1]
    return folge


def satin_striche(poly: Polygon, dichte: float, zugausgleich: float, max_breite: float, start_pt=None):
    """Verbundene Schreibschrift Strich für Strich als Satinsäulen (jede wie
    ein einzelner, sauberer Buchstabe). Rückgabe: Liste von Zickzack-Listen."""
    st = striche(poly, start_pt=start_pt)
    if not st:
        return None
    huelle = poly.buffer(zugausgleich + 0.05)
    huelle_rand = huelle.boundary
    saeulen = []
    for w, rad, frei in st:
        m = float(np.median(rad))
        rad = [min(x, 1.15 * m) for x in rad]
        z = _saeule(w, rad, dichte, zugausgleich, max_breite / 2, frei)
        z = [p if huelle.contains(Point(p)) else nearest_points(huelle_rand, Point(p))[0].coords[0] for p in z]
        if len(z) >= 2:
            saeulen.append(z)
    return saeulen or None


def _strahl(poly_rand, c, v, laenge):
    """Abstand vom Punkt c in Richtung v bis zum ersten Treffer auf dem
    Formrand (oder None, wenn innerhalb 'laenge' kein Rand liegt)."""
    seg = LineString([c, (c[0] + v[0] * laenge, c[1] + v[1] * laenge)])
    hit = poly_rand.intersection(seg)
    if hit.is_empty:
        return None
    pts = [g for g in getattr(hit, "geoms", [hit])]
    best = None
    for g in pts:
        for q in g.coords:
            d = math.dist(c, q)
            if d > 1e-4 and (best is None or d < best):
                best = d
    return best


def _glaetten(a, fenster_mm=0.5):
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
    if d[-1] < 1e-6:
        return a
    b = a.copy()
    for i in range(1, len(a) - 1):
        m = (d >= d[i] - fenster_mm / 2) & (d <= d[i] + fenster_mm / 2)
        b[i] = a[m].mean(0)
    return b


INNENRAUM_MIN = 0.6  # mm Stoff, der in engen Innenräumen sichtbar bleiben muss
T_STOSS_FAKTOR = 1.2  # Strich läuft durch, wenn das Ende > 1,2 Halbbreiten + 0,3 mm von seinen Enden weg liegt (fettes „H“)
ECKE_UEBERSTAND = 0.6  # Säulen an geteilten Ecken überlappen um 1 Halbbreite
ECKE_GRAD = 75.0  # schärfere Richtungswechsel (über ±1,2 Halbbreiten) werden geteilt


def _ecken_teilen(a, r_typ, grenze_grad=ECKE_GRAD):
    """Teilt einen Strich an scharfen Ecken (z. B. Spitze unten im „w“):
    Satin über eine spitze Kehre fächert unsauber auf; Profis setzen dort
    zwei Säulen, die sich an der Ecke überlappen."""
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
    L = d[-1]
    h = max(0.45, 1.2 * r_typ)
    if L < 4 * h:
        return [a]
    winkel = np.zeros(len(a))
    for i in range(len(a)):
        if d[i] < h or d[i] > L - h:
            continue
        p0 = np.array([np.interp(d[i] - h, d, a[:, 0]), np.interp(d[i] - h, d, a[:, 1])])
        p2 = np.array([np.interp(d[i] + h, d, a[:, 0]), np.interp(d[i] + h, d, a[:, 1])])
        v1, v2 = a[i] - p0, p2 - a[i]
        n1, n2 = np.hypot(*v1), np.hypot(*v2)
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        winkel[i] = math.degrees(math.acos(max(-1.0, min(1.0, float(v1 @ v2 / (n1 * n2))))))
    teile, start = [], 0
    i = 0
    while i < len(a):
        if winkel[i] > grenze_grad:
            j = i
            while j + 1 < len(a) and winkel[j + 1] > grenze_grad:
                j += 1
            k = i + int(np.argmax(winkel[i:j + 1]))
            if d[k] - d[start] > 1.5 * h:
                teile.append(a[start:k + 1])
                start = k
            i = j + 1
        else:
            i += 1
    teile.append(a[start:])
    return [t for t in teile if len(t) >= 2]


def saeule_am_rand(poly: Polygon, weg, rad_typ, dichte, zug, r_max, frei, ecke=(False, False), verlaengerung=None,
                   min_breite: float = 0.0, gehrung=(None, None)):
    """Satinsäule entlang einer Mittellinie, deren Einstiche exakt auf dem
    Vektorrand liegen (Strahl senkrecht zur Strichrichtung bis zur Kante),
    wie beim Digitalisieren von Hand mit Säule-A/B-Kanten. Freie Enden und
    Ecken werden bis an die Spitze der Vorlage verlängert, die Rundung
    verjüngt sich dabei von selbst."""
    a = _glaetten(np.array(weg, float))
    if len(a) < 2:
        return []
    rand = poly.boundary
    grenze = min(r_max, 1.35 * rad_typ + 0.15)
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
    L = d[-1]
    if L < 0.05:
        return []

    def tangente(s, h=0.5):
        s1, s2 = max(0, s - h), min(L, s + h)
        t = np.array([np.interp(s2, d, a[:, 0]) - np.interp(s1, d, a[:, 0]),
                      np.interp(s2, d, a[:, 1]) - np.interp(s1, d, a[:, 1])])
        n = np.hypot(*t) or 1.0
        return t / n

    # Verlängerung bis zur Spitze/Ecke der Vorlage
    def verl(s, sign, aktiv, ecke_=False):
        if not aktiv:
            return 0.0
        t = tangente(s) * sign
        c = (np.interp(s, d, a[:, 0]), np.interp(s, d, a[:, 1]))
        hit = _strahl(rand, c, t, 3 * rad_typ + 1.0)
        if hit is None:
            return 0.0
        d_ = max(0.0, hit - 0.12)
        # an Ecken nur bis knapp über die Mitte des anderen Strichs (sonst
        # Fächer über die Nachbarsäule); freie Enden bis zur Spitze
        return min(d_, ECKE_UEBERSTAND * rad_typ) if ecke_ else d_

    if verlaengerung is not None:
        vor, nach = verlaengerung
    else:
        vor = verl(0.0, -1, frei[0] or ecke[0], ecke[0] and not frei[0])
        nach = verl(L, 1, frei[1] or ecke[1], ecke[1] and not frei[1])
    # Dichte an der Außenkante halten: Einstiche je Seite werden gesetzt, sobald
    # sie auf IHRER Kante den Abstand „dichte“ erreicht haben. Auf geraden
    # Stücken ergibt das den normalen Satin, in Kurven bleibt die Außenseite
    # geschlossen (sonst klafft sie auf und die Kante wirkt ausgefranst);
    # die Innenseite wird von kurze_stiche entlastet.
    fein = max(0.015, dichte / 16)
    n = max(2, int(round((L + vor + nach) / fein)))
    t0, t1 = tangente(0.0), tangente(L)

    def kante(seite, c, nrm, g_lim, s_):
        v = nrm * seite
        # Reichweite nach der örtlichen Strichbreite (Schreibschriften haben
        # dicke Ab- und dünne Aufstriche), nicht nach dem Mittelwert
        r_loc = rand.distance(Point(tuple(c))) if poly.contains(Point(tuple(c))) else rad_typ
        lim = max(g_lim, min(r_max, 1.35 * r_loc + 0.15) * (g_lim / grenze))
        r = _strahl(rand, tuple(c), tuple(v), lim)
        if r is None:
            # Kreuzung: kein Rand in Reichweite → örtliche bzw. typische Strichbreite
            r = min(max(rad_typ, r_loc), lim)
        aussen = s_ < 0 or s_ > L
        if aussen and r < 0.08:
            return None
        if aussen:
            r = min(r, rad_typ)  # über das Strichende hinaus nie breiter als der Strich
        zug_loc = zug
        if zug > 0 and not aussen:
            # Innenräume offen halten (kleine Schrift: „a“, „e“, „s“): liegt
            # hinter der Kante nur ein schmaler Spalt bis zum nächsten Strich,
            # wird der Zugausgleich so begrenzt, dass mindestens INNENRAUM_MIN
            # Stoff sichtbar bleibt (beide Seiten wachsen je um zug_loc)
            p_ = c + v * (r + 0.02)
            spalt = _strahl(rand, tuple(p_), tuple(v), INNENRAUM_MIN + 2 * zug + 0.05)
            if spalt is not None:
                zug_loc = min(zug, max(0.0, (spalt + 0.02 - INNENRAUM_MIN) / 2))
        halb = r + zug_loc
        if not aussen:
            # Mindestbreite: schmale Säulen sinken sonst in Maschenware ein
            halb = max(halb, min_breite / 2)
        return tuple(c + v * halb)

    # 1. alle Kantenpunkte (beide Seiten) entlang der Mittellinie bestimmen
    roh = []  # (s_, {1: q, -1: q})
    for i in range(n + 1):
        s_ = -vor + (L + vor + nach) * i / n
        sc = min(max(s_, 0.0), L)
        t = t0 if s_ < 0 else (t1 if s_ > L else tangente(sc))
        c = np.array([np.interp(sc, d, a[:, 0]), np.interp(sc, d, a[:, 1])])
        if s_ < 0:
            c = c + t * s_
        elif s_ > L:
            c = c + t * (s_ - L)
        nrm = np.array([-t[1], t[0]])
        # Gehrung an geteilten Ecken: Stiche drehen sich zur Winkelhalbierenden,
        # beide Säulen stoßen sauber aneinander (keine Überkreuzung, kein Fächer)
        g_lim = grenze
        B = 1.5 * rad_typ + 0.2
        for g, abst in ((gehrung[0], s_), (gehrung[1], L - s_)):
            if g is None or abst >= B:
                continue
            gv = np.array(g, float)
            if gv @ nrm < 0:
                gv = -gv
            w_ = 1.0 - max(0.0, abst) / B
            nrm = nrm * (1 - w_) + gv * w_
            nrm = nrm / (np.hypot(*nrm) or 1.0)
            g_lim = grenze * (1 + 1.5 * w_)
        roh.append((s_, {1: kante(1, c, nrm, g_lim, s_), -1: kante(-1, c, nrm, g_lim, s_)}))
    # 2. Kanten als Schienen: auf jeder Seite dürfen die Einstiche entlang der
    # Kante nie zurücklaufen. In engen Innenkurven (Bogen von „u“, „s“, „a“
    # in kleiner Blockschrift) kreuzen sich sonst die Strahlen hinter dem
    # Krümmungsmittelpunkt und alle Stiche enden im selben Punkt (Fächer,
    # Einstichnest). Wie bei Satin mit zwei Schienen werden die Innenpunkte
    # dort gleichmäßig über den Innenbogen verteilt.
    for seite in (1, -1):
        _schiene_glaetten(roh, seite, rand, rad_typ * 1.2 / max(1e-6, (L + vor + nach) / n), L)
    # 3. Einstiche setzen
    out = []
    letzte = {1: None, -1: None}
    seite_jetzt = 1
    for i, (s_, qs) in enumerate(roh):
        seite = seite_jetzt
        q = qs[seite]
        if q is None:
            continue
        lq, lg = letzte[seite], letzte[-seite]
        if lq is not None and i < n:
            # weiter erst, wenn eine der beiden Kanten den Abstand erreicht
            # hat – in Kurven gibt die Außenkante den Takt vor
            qg = qs[-seite] if lg is not None else None
            # versetzt: die Gegenkante ist eine halbe Teilung weiter
            if math.dist(lq, q) < dichte and (qg is None or math.dist(lg, qg) < dichte / 2):
                continue
        out.append(q)
        letzte[seite] = q
        seite_jetzt = -seite
    return kurze_stiche(out)


def _schiene_glaetten(roh, seite, rand, halb_fenster=20, L_=1e9):
    """Kantenpunkte einer Seite monoton entlang des Formrands machen und
    Stellen, an denen sie stehen bleiben oder zurücklaufen, gleichmäßig
    verteilen (lineare Interpolation entlang des Rands)."""
    idx = [k for k, (s_, qs) in enumerate(roh) if qs[seite] is not None and 0.0 <= s_ <= L_]
    if len(idx) < 3:
        return
    ringe = [g for g in getattr(rand, "geoms", [rand])]
    pts = [roh[k][1][seite] for k in idx]
    # Ring, auf dem die meisten Punkte liegen (Außenkontur oder Innenraum)
    def ring_von(p):
        P_ = Point(p)
        return min(range(len(ringe)), key=lambda j: ringe[j].distance(P_))
    rid = [ring_von(p) for p in pts]
    nah = [ringe[r_].distance(Point(p)) < 0.6 for r_, p in zip(rid, pts)]
    # nur zusammenhängende Läufe bearbeiten: derselbe Ring, nahe am Rand,
    # ohne Sprung (z. B. Kantenwechsel an einer Kreuzung wie beim „H“)
    def zusammen(k):
        if rid[k] != rid[k - 1] or not nah[k] or not nah[k - 1] or idx[k] != idx[k - 1] + 1:
            return False
        if math.dist(pts[k], pts[k - 1]) > 0.35:
            return False
        r_ = ringe[rid[k]]
        du = abs(r_.project(Point(pts[k])) - r_.project(Point(pts[k - 1])))
        du = min(du, r_.length - du)
        return du < 0.5
    start = 0
    while start < len(idx):
        ende = start
        while ende + 1 < len(idx) and zusammen(ende + 1):
            ende += 1
        _lauf_glaetten(roh, seite, idx[start:ende + 1], pts[start:ende + 1], ringe[rid[start]], halb_fenster)
        start = ende + 1


def _lauf_glaetten(roh, seite, idx, pts, ring, halb_fenster=20):
    if len(idx) < 3:
        return
    Lr = ring.length
    if Lr < 1e-6:
        return
    nah = [ring.distance(Point(p)) < 0.6 for p in pts]
    u = [ring.project(Point(p)) for p in pts]
    # Umlauf am Ringanfang auflösen
    for k in range(1, len(u)):
        while u[k] - u[k - 1] > Lr / 2:
            u[k] -= Lr
        while u[k] - u[k - 1] < -Lr / 2:
            u[k] += Lr
    richtung = 1.0 if u[-1] >= u[0] else -1.0
    v = [x * richtung for x in u]
    # kumulatives Maximum: Rückläufe werden zu Stillstand
    m = list(v)
    for k in range(1, len(m)):
        m[k] = max(m[k], m[k - 1])
    if all(abs(m[k] - v[k]) < 1e-6 for k in range(len(v))):
        # nichts läuft zurück; Stillstände prüfen
        pass
    # gleitender Mittelwert über rund eine Strichbreite: verteilt schnelle
    # Sprünge und Stillstände gleichmäßig (bleibt monoton)
    h = max(1, int(halb_fenster))
    cs = np.concatenate([[0.0], np.cumsum(m)])
    neu = []
    for k in range(len(m)):
        w_ = min(h, k, len(m) - 1 - k)
        neu.append(float((cs[k + w_ + 1] - cs[k - w_]) / (2 * w_ + 1)))
    for k_, x, war, ok in zip(idx, neu, v, nah):
        if not ok or abs(x - war) < 1e-6:
            continue
        p_alt = np.array(roh[k_][1][seite], float)
        r_alt = ring.interpolate(ring.project(Point(p_alt)))
        off = p_alt - np.array([r_alt.x, r_alt.y])
        x_ = (x * richtung) % Lr
        q = ring.interpolate(x_)
        q1, q2 = ring.interpolate((x_ - 0.05) % Lr), ring.interpolate((x_ + 0.05) % Lr)
        tg = np.array([q2.x - q1.x, q2.y - q1.y])
        nt = np.hypot(*tg)
        neu_p = np.array([q.x, q.y])
        lo = float(np.hypot(*off))
        if nt > 1e-9 and lo > 1e-6:
            nv = np.array([-tg[1], tg[0]]) / nt
            if nv @ off < 0:
                nv = -nv
            neu_p = neu_p + nv * lo  # Zugausgleich/Mindestbreite beibehalten
        roh[k_][1][seite] = (float(neu_p[0]), float(neu_p[1]))


def _schnitt(p1, p2, p3, p4):
    """Schnitt der Strecke p1→p2 mit p3→p4: Abstand von p1 bis zum
    Schnittpunkt, oder None, wenn sie sich nicht schneiden."""
    p1, p2, p3, p4 = (np.asarray(v, float) for v in (p1, p2, p3, p4))
    r, s_ = p2 - p1, p4 - p3
    den = r[0] * s_[1] - r[1] * s_[0]
    if abs(den) < 1e-12:
        return None
    qp = p3 - p1
    t = (qp[0] * s_[1] - qp[1] * s_[0]) / den
    u = (qp[0] * r[1] - qp[1] * r[0]) / den
    if 1e-6 < t < 1 and 0 <= u <= 1:
        return float(t * np.hypot(*r))
    return None


def _saeulen_flaeche(z):
    """Fläche, die eine Zickzack-Säule bedeckt (linke + rechte Einstiche)."""
    from shapely.geometry import MultiPoint
    if len(z) < 3:
        return LineString(z).buffer(0.2) if len(z) == 2 else Polygon()
    teile = [MultiPoint(z[i:i + 3]).convex_hull for i in range(len(z) - 2)]
    return unary_union(teile).buffer(0.05)


def satin_striche_rand(poly: Polygon, dichte: float, zugausgleich: float, max_breite: float, start_pt=None,
                       min_breite: float = 0.0, mit_mitte: bool = False):
    """Wie satin_striche, aber Säulenkanten exakt am Vektorrand und
    Teilung an spitzen Ecken (jede Säule so sauber wie ein Einzelstrich).
    Strichenden, an denen kein anderer Strich weiterläuft (z. B. Fuß des
    „r“, Kugelenden), werden bis an den Rand der Vorlage verlängert."""
    st = striche(poly, start_pt=start_pt)
    if not st:
        return None
    rand = poly.boundary
    teile_alle = []
    gehr = {}
    for w, rad, frei in st:
        m = float(np.median(rad))
        teile = _ecken_teilen(_glaetten(np.array(w, float)), m)
        for k, t in enumerate(teile):
            f0 = frei[0] if k == 0 else False
            f1 = frei[1] if k == len(teile) - 1 else False
            e0, e1 = k > 0, k < len(teile) - 1
            teile_alle.append([t, m, (f0, f1), (e0, e1)])
        # Gehrungslinie je Ecke: Winkelhalbierende der beiden Schenkel
        for k in range(len(teile) - 1):
            a1, a2 = np.array(teile[k], float), np.array(teile[k + 1], float)
            h = max(0.45, 1.2 * m)
            def richt(arr, vom_ende):
                d_ = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(arr, axis=0).T))])
                if vom_ende:
                    q = np.array([np.interp(d_[-1] - h, d_, arr[:, 0]), np.interp(d_[-1] - h, d_, arr[:, 1])])
                    v_ = q - arr[-1]
                else:
                    q = np.array([np.interp(h, d_, arr[:, 0]), np.interp(h, d_, arr[:, 1])])
                    v_ = q - arr[0]
                return v_ / (np.hypot(*v_) or 1.0)
            b = richt(a1, True) + richt(a2, False)
            nb_ = np.hypot(*b)
            if nb_ > 0.2:
                b = b / nb_
                gehr[(len(teile_alle) - len(teile) + k, 1)] = tuple(b)
                gehr[(len(teile_alle) - len(teile) + k + 1, 0)] = tuple(b)
    # 1. Durchgang: Säulen mit Verlängerung nur an freien Enden und Ecken
    # Eck-Stöße zwischen zwei verschiedenen Strichen (z. B. Schulter von
    # „r“ und „n“): ebenfalls auf Gehrung stoßen lassen
    def aus_richtung(t, seite, m):
        arr = np.array(t, float)
        d_ = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(arr, axis=0).T))])
        h = min(max(0.45, 1.2 * m), d_[-1])
        if seite == 0:
            q = np.array([np.interp(h, d_, arr[:, 0]), np.interp(h, d_, arr[:, 1])]); v_ = q - arr[0]
        else:
            q = np.array([np.interp(d_[-1] - h, d_, arr[:, 0]), np.interp(d_[-1] - h, d_, arr[:, 1])]); v_ = q - arr[-1]
        return v_ / (np.hypot(*v_) or 1.0)
    for i, (ti, mi, fi, ei) in enumerate(teile_alle):
        for si in (0, 1):
            if fi[si] or ei[si] or (i, si) in gehr:
                continue
            pi = ti[0] if si == 0 else ti[-1]
            for j, (tj, mj, fj, ej) in enumerate(teile_alle):
                if j <= i:
                    continue
                for sj in (0, 1):
                    if fj[sj] or ej[sj] or (j, sj) in gehr:
                        continue
                    pj = tj[0] if sj == 0 else tj[-1]
                    if math.dist(pi, pj) > 1.5 * max(mi, mj) + 0.2:
                        continue
                    b = aus_richtung(ti, si, mi) + aus_richtung(tj, sj, mj)
                    nb_ = np.hypot(*b)
                    if nb_ > 0.2:
                        gehr[(i, si)] = tuple(b / nb_)
                        gehr[(j, sj)] = tuple(b / nb_)

    def g_(i):
        return (gehr.get((i, 0)), gehr.get((i, 1)))
    # an Gehrungen nicht verlängern: die Ecke wird über die Gehrung gedeckt
    ecken = [(e[0] and g_(i)[0] is None, e[1] and g_(i)[1] is None) for i, (t, m, f, e) in enumerate(teile_alle)]
    erste = [saeule_am_rand(poly, t, m, dichte, zugausgleich, max_breite / 2, f, ecken[i], min_breite=min_breite,
                            gehrung=g_(i)) for i, (t, m, f, e) in enumerate(teile_alle)]
    flaechen = [_saeulen_flaeche(z) for z in erste]
    # 2. Durchgang: Enden an Kreuzungen (T-Stöße) bis an die Kante des
    # durchlaufenden Strichs zurücknehmen (0,3 mm Überlappung), statt quer
    # über ihn zu fächern – wie beim Digitalisieren von Hand
    def enden_nahe(i, p, abstand):
        """Endet ein anderer Strich nahe p? (Eck-Stoß statt T-Stoß)"""
        for j, (tj, mj, fj, ej) in enumerate(teile_alle):
            if j != i and min(math.dist(p, tj[0]), math.dist(p, tj[-1])) < abstand:
                return True
        return False

    def durchlaufend(i, p, m):
        """Flächen der Striche, die an p durchlaufen (T-Stoß)."""
        out = []
        for j, (tj, mj, fj, ej) in enumerate(teile_alle):
            if j == i or flaechen[j].is_empty:
                continue
            if LineString(tj).distance(Point(p)) < 1.3 * max(m, mj) and \
                    min(math.dist(p, tj[0]), math.dist(p, tj[-1])) > T_STOSS_FAKTOR * mj + 0.3:
                out.append(flaechen[j])
        return unary_union(out) if out else None

    for i, (t, m, f, e) in enumerate(teile_alle):
        a = np.array(t, float)
        dd = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
        L = dd[-1]
        s0, s1 = 0.0, L
        for seite in (0, 1):
            if f[seite] or e[seite]:
                continue
            andere = durchlaufend(i, tuple(a[0] if seite == 0 else a[-1]), m)
            if andere is None:
                continue
            innen = andere.buffer(-0.05)
            idx = range(len(a)) if seite == 0 else range(len(a) - 1, -1, -1)
            grenze = None
            for k in idx:
                if not innen.contains(Point(a[k])):
                    grenze = dd[k]
                    break
            if grenze is None:
                continue
            if seite == 0:
                s0 = max(0.0, grenze - 0.3)
            else:
                s1 = min(L, grenze + 0.3)
        # kurze Querbalken (fettes „H“) dürfen stärker gekürzt werden: der Rest
        # muss nur 1,5 Halbbreiten lang bleiben
        if (s0 > 0 or s1 < L) and s1 - s0 >= min(0.5 * L, max(0.6, 1.5 * m)) and s1 - s0 > 0.6:
            tt = np.concatenate([[s0], dd[(dd > s0) & (dd < s1)], [s1]])
            neu = np.stack([np.interp(tt, dd, a[:, 0]), np.interp(tt, dd, a[:, 1])], 1)
            teile_alle[i][0] = neu
            erste[i] = saeule_am_rand(poly, neu, m, dichte, zugausgleich, max_breite / 2, f, ecken[i],
                                      min_breite=min_breite, gehrung=g_(i))
            flaechen[i] = _saeulen_flaeche(erste[i])
    # 3. Durchgang: übrige Enden verlängern, wenn dahinter Vorlage liegt,
    # die kein anderer Strich deckt
    saeulen = []
    for i, (t, m, f, e) in enumerate(teile_alle):
        andere = unary_union([fl for j, fl in enumerate(flaechen) if j != i and not fl.is_empty])
        ext = []
        for seite in (0, 1):
            p = t[0] if seite == 0 else t[-1]
            q = t[min(len(t) - 1, 8)] if seite == 0 else t[max(0, len(t) - 9)]
            v = np.array(p, float) - np.array(q, float)
            nv = np.hypot(*v)
            if nv < 1e-6:
                ext.append(None); continue
            v = v / nv
            hit = _strahl(rand, tuple(p), tuple(v), 3 * m + 1.0)
            if f[seite] or e[seite] or hit is None or enden_nahe(i, tuple(p), 1.5 * m + 0.2):
                ext.append(None); continue
            hit = max(0.0, hit - 0.12)
            probe = [Point(p[0] + v[0] * hit * x, p[1] + v[1] * hit * x) for x in (0.6, 0.85)]
            frei_flaeche = not any(andere.contains(pp) for pp in probe)
            ext.append(hit if frei_flaeche and hit > 0.6 * m else None)
        if ext[0] is None and ext[1] is None:
            z = erste[i]
        else:
            # automatische Verlängerung der anderen Seite wie im 1. Durchgang
            z0 = erste[i]
            d_auto = _auto_verl(poly, t, m, f, ecken[i])
            vor = ext[0] if ext[0] is not None else d_auto[0]
            nach = ext[1] if ext[1] is not None else d_auto[1]
            z = saeule_am_rand(poly, t, m, dichte, zugausgleich, max_breite / 2, f, ecken[i], (vor, nach),
                               min_breite=min_breite, gehrung=g_(i)) or z0
        if len(z) >= 2:
            saeulen.append((z, _glaetten(np.array(t, float)).tolist()) if mit_mitte else z)
    return saeulen or None


def _auto_verl(poly, t, m, f, e):
    a = _glaetten(np.array(t, float))
    rand = poly.boundary
    out = []
    for seite, aktiv in ((0, f[0] or e[0]), (1, f[1] or e[1])):
        if not aktiv:
            out.append(0.0); continue
        p = a[0] if seite == 0 else a[-1]
        q = a[min(len(a) - 1, 10)] if seite == 0 else a[max(0, len(a) - 11)]
        v = p - q
        n = np.hypot(*v) or 1.0
        hit = _strahl(rand, tuple(p), tuple(v / n), 3 * m + 1.0)
        d_ = max(0.0, hit - 0.12) if hit else 0.0
        out.append(min(d_, ECKE_UEBERSTAND * m) if (e[seite] and not f[seite]) else d_)
    return tuple(out)


def lange_stiche_teilen(punkte, max_len: float):
    """Teilt Stiche länger als max_len in gleich lange Teile (Split-Satin).
    Die Teilungspunkte werden versetzt; in Bögen laufen sie sonst zur Mitte
    zusammen und bilden ein Nest (Müller-Logo 160 mm: 12 Einstiche auf 1 mm).
    Für jeden Teilungspunkt wird unter mehreren Lagen die gewählt, die am
    weitesten von den zuletzt gesetzten Teilungspunkten entfernt liegt."""
    if len(punkte) < 2 or max_len <= 0:
        return list(punkte)
    out = [punkte[0]]
    letzte = []
    for a, b in zip(punkte, punkte[1:]):
        d = math.dist(a, b)
        if d > max_len:
            n = int(math.ceil(d / max_len))
            for j in range(1, n):
                kand = []
                for v in (0.0, -0.16, 0.16, -0.08, 0.08):
                    t = j / n + v / n
                    q = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                    naechst = min((math.dist(q, r) for r in letzte[-12:]), default=9.9)
                    kand.append((naechst, q))
                bester = max(kand, key=lambda k: k[0])
                dicht = sum(1 for r in letzte[-16:] if math.dist(bester[1], r) < 0.5)
                if dicht >= 4 and d <= 1.4 * max_len:
                    # Innenbogen: Teilungspunkte drängen sich -> diesen Stich
                    # ungeteilt lassen (leicht länger statt Einstichnest)
                    break
                q = bester[1]
                out.append(q)
                letzte.append(q)
        out.append(b)
    return out
