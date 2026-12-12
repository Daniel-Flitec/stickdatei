"""Digitalisierung: aus Farbflächen werden Stickobjekte mit Unterlage,
Zugausgleich, sinnvoller Stichart und optimierter Reihenfolge."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union

from . import geometrie as G


@dataclass
class Parameter:
    fuell_abstand: float = 0.42      # mm zwischen Füllstichreihen
    fuell_stichlaenge: float = 3.5   # mm
    satin_abstand: float = 0.40      # mm (Dichte je Seite)
    satin_max: float = 7.0           # breiter -> Füllstich
    satin_kurve_max: float = 5.5     # Satin entlang gebogener Mittellinie
    zugausgleich_fuell: float = 0.20 # mm je Seite
    zugausgleich_satin: float = 0.25
    geradstich_laenge: float = 1.8
    duenn_unter: float = 0.6         # schmaler als das -> Steppstich
    linie_unter: float = 0.80        # typische Strichbreite darunter -> Steppstich/Dreifachstich (feine Linien, kleine Schrift)
    schmal_satin_bis: float = 1.2    # typische Strichbreite bis hier -> schmale Satinsäulen
    min_satin: float = 1.0           # feine Linien/kleine Schrift auf diese Satinbreite bringen (0 = Steppstich)
    kleinstdetails_weglassen: bool = True
    ueberlappung: float = 0.30       # mm, um die frühere Farben unter spätere laufen
    unterlage: bool = True
    unterlage_abstand: float = 2.0
    gitter_unterlage: bool = True
    sprung_trim_ab: float = 3.0      # Sprünge länger als das -> Fadenschnitt (Wilcom/BERNINA: < 3 mm meist unsichtbar)
    verbinde_max: float = 12.0       # bis zu dieser Länge innerhalb der Fläche laufen statt springen
    min_stich: float = 0.25
    text_satin: bool = False         # experimentell: Satin-Netz auch für breitere Schreibschrift (erzeugt dort Stichnester, daher aus)
    max_einstiche_r05: int = 5       # höchstens so viele Einstiche im Umkreis 0,5 mm (ca. 9 je mm²)


@dataclass
class Lauf:
    """Zusammenhängende Stichfolge ohne Sprung."""
    punkte: list
    art: str  # "unterlage", "fuell", "satin", "gerad", "verbindung"


@dataclass
class Objekt:
    poly: Polygon
    art: str
    winkel: float
    laeufe: list = field(default_factory=list)


@dataclass
class Farbblock:
    farbe_index: int
    objekte: list = field(default_factory=list)


# --------------------------------------------------------------------------
# Label-Bild aufräumen
# --------------------------------------------------------------------------

def kleine_inseln_entfernen(label_bild: np.ndarray, n: int, min_px: int) -> np.ndarray:
    out = label_bild.copy()
    kern = np.ones((3, 3), np.uint8)
    for c in range(-1, n):
        m = (out == c).astype(np.uint8)
        anz, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, anz):
            if stats[i, cv2.CC_STAT_AREA] >= min_px:
                continue
            x, y, w, h = stats[i, :4]
            x0, y0 = max(x - 2, 0), max(y - 2, 0)
            x1, y1 = min(x + w + 2, out.shape[1]), min(y + h + 2, out.shape[0])
            komp = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
            ring = cv2.dilate(komp, kern, iterations=2).astype(bool) & ~komp.astype(bool)
            nachbarn = out[y0:y1, x0:x1][ring]
            nachbarn = nachbarn[nachbarn != c]
            if len(nachbarn):
                werte, anz_w = np.unique(nachbarn, return_counts=True)
                out[y0:y1, x0:x1][komp.astype(bool)] = werte[anz_w.argmax()]
    return out


# --------------------------------------------------------------------------
# Objekte erzeugen
# --------------------------------------------------------------------------

def _abschnitt_poly(sec, winkel, abstand=0.4):
    from shapely.geometry import box
    boxen = [box(a, y - abstand * 0.55, b, y + abstand * 0.55) for y, a, b in sec]
    return affinity.rotate(unary_union(boxen), winkel, origin=(0, 0))


def _varianten(sec):
    """4 Startvarianten eines Abschnitts: Reihenfolge vorwärts/rückwärts,
    Start links/rechts."""
    for rueck in (False, True):
        s = list(reversed(sec)) if rueck else list(sec)
        for rechts in (False, True):
            if rechts:
                # gespiegelte Richtung: a/b tauschen über negative x-Achse ist
                # unhandlich, daher kennzeichnen und unten umsetzen
                yield s, True
            else:
                yield s, False


def _stiche_abschnitt(sec, art, winkel, P: Parameter, rechts: bool, reihen_start: int):
    if rechts:
        # Spiegeln (x -> -x), sticken, zurückspiegeln
        gesp = [(y, -b, -a) for y, a, b in sec]
        if art == "satin":
            pts = G.satin_abschnitt(gesp, 0, P.zugausgleich_satin, P.satin_max)
        else:
            pts = G.fuellstich_abschnitt(gesp, 0, P.fuell_stichlaenge, P.zugausgleich_fuell,
                                         reihen_start=reihen_start)
        pts = [(-x, y) for x, y in pts]
        return G._rueck(pts, winkel)
    if art == "satin":
        return G.satin_abschnitt(sec, winkel, P.zugausgleich_satin, P.satin_max)
    return G.fuellstich_abschnitt(sec, winkel, P.fuell_stichlaenge, P.zugausgleich_fuell,
                                  reihen_start=reihen_start)


def _verbinden(von, nach, erlaubt, P: Parameter):
    """Verbindungsstiche innerhalb der erlaubten Fläche, sonst None (=Sprung)."""
    d = math.dist(von, nach)
    if d < 0.8:
        return []
    if d > P.verbinde_max or erlaubt is None or erlaubt.is_empty:
        return None
    if erlaubt.contains(LineString([von, nach])):
        return G.geradstich([von, nach], 3.0)[1:-1]
    return None


def _randweg(poly, von, nach, max_len=40.0, abstand=2.5):
    """Verbindung entlang der (leicht nach innen versetzten) Kontur.
    Solche Stiche liegen am Rand und werden von Überlappung/Kontur verdeckt."""
    a, b = Point(von), Point(nach)
    for teil in G._polys(poly.buffer(-0.25, join_style=2)):
        for ring in [teil.exterior] + list(teil.interiors):
            if ring.distance(a) > 1.0 or ring.distance(b) > 1.0:
                continue
            L = ring.length
            da, db = ring.project(a), ring.project(b)
            vor = (db - da) % L
            rueck = L - vor
            weg, richtung = (vor, 1) if vor <= rueck else (rueck, -1)
            if weg > max_len:
                return None
            n = max(1, int(math.ceil(weg / abstand)))
            pts = [ring.interpolate((da + richtung * weg * k / n) % L).coords[0] for k in range(n + 1)]
            return pts
    return None


def strichbreite(poly: Polygon) -> float:
    """Typische Strichbreite; anders als der größte Inkreis nicht von
    Kreuzungen oder Knoten verfälscht."""
    if poly.area > 400:
        return 2 * poly.area / max(poly.length, 1e-6)  # große Flächen: schnell
    return G.strich_breite(poly)


pruef_log: list = []
ausgeduennt = [0]


def erzeuge_objekt(poly: Polygon, P: Parameter, start, fuellwinkel: float | None):
    """Erzeugt das Objekt und prüft danach die Form: Die Stiche müssen die
    Vektorvorlage lückenlos abdecken, dürfen nicht über den Rand laufen und
    die Dichtegrenze nicht überschreiten. Reihenfolge der Versuche:
    1. Standard-Stichart, 2. dieselbe mit Satin-Flicken an Fehlstellen,
    3. Satin entlang des Mittellinien-Netzes (ggf. mit Flicken),
    4. sichere Stichart Füllstich. Genommen wird der erste Versuch, der die
    Prüfung besteht; sonst der beste mit Warnung auf dem Produktionsblatt."""
    obj = _mit_dichte(poly, P, start, fuellwinkel, "standard")
    if obj is None or not obj.laeufe:
        return obj
    ok, werte = _form_ok(obj, poly, P)
    if ok or obj.art == "fuell":
        pruef_log.append(("ok" if ok else "warnung", poly.bounds, obj.art, werte, None))
        return obj
    versuche = []
    netz = _mit_dichte(poly, P, start, fuellwinkel, "netz")
    # etwas Spielraum: Einstichnester werden danach ohnehin ausgedünnt
    grenze = max(GRENZE_EINSTICHE, _max_dichte(obj)) + 3
    gueltig = lambda k: k is not None and k.laeufe and k.art != "fuell"
    # Satin-Netz zuerst (folgt jeder Spitze), Flicken nur wenn nötig
    reihe = [lambda: netz, lambda: _flicken(netz, poly, P) if gueltig(netz) else None,
             lambda: _flicken(obj, poly, P)]
    for erzeuge in reihe:
        k = erzeuge()
        if not gueltig(k):
            continue
        ok2, werte2 = _form_ok(k, poly, P)
        versuche.append((werte2, k))
        if ok2 and _dichte_ausgeduennt(k, P) <= grenze:
            pruef_log.append(("geflickt" if k is not netz else "netz", poly.bounds, obj.art, werte, werte2))
            return k
    ersatz = _erzeuge_objekt(poly, P, start, fuellwinkel, True)
    if ersatz is not None and ersatz.laeufe:
        ok2, werte2 = _form_ok(ersatz, poly, P)
        if ok2:
            pruef_log.append(("ersetzt", poly.bounds, obj.art, werte, werte2))
            return ersatz
        versuche.append((werte2, ersatz))
    versuche.append((werte, obj))
    werte_b, best = min(versuche, key=lambda v: v[0][0] + v[0][2])
    pruef_log.append(("warnung", poly.bounds, best.art, werte_b, None))
    return best


def _mit_dichte(poly, P, start, fuellwinkel, modus):
    """Objekt erzeugen; liegen in einer Säule (z. B. an Kreuzungen) zu viele
    Einstiche, wird der Satin-Stichabstand schrittweise etwas geöffnet."""
    obj = _erzeuge_objekt(poly, P, start, fuellwinkel, False, modus)
    if obj is None or not obj.laeufe:
        return obj
    for faktor in (1.08, 1.16, 1.25):
        if obj.art == "fuell" or _max_dichte(obj) <= GRENZE_EINSTICHE:
            break
        alt = _erzeuge_objekt(poly, replace(P, satin_abstand=P.satin_abstand * faktor), start, fuellwinkel, False, modus)
        if alt is not None and alt.laeufe and _max_dichte(alt) < _max_dichte(obj):
            obj = alt
    return obj


GRENZE_EINSTICHE = 16


def _max_dichte(obj):
    """Höchste Einstichzahl je mm² im Objekt (wie die Dichteprüfung der
    DST-Datei: Kleinststiche unter min_stich fallen dort ohnehin weg)."""
    pts = []
    for l in obj.laeufe:
        for p in l.punkte:
            if not pts or math.dist(pts[-1], p) >= 0.25:
                pts.append(p)
    a = np.array(pts, float)
    if len(a) == 0:
        return 0
    m = 0
    for ox in (0.0, 0.25, 0.5, 0.75):      # Raster in jeder Lage prüfen
        for oy in (0.0, 0.25, 0.5, 0.75):
            _, anz = np.unique(np.floor(a - a.min(0) + (ox, oy)).astype(int), axis=0, return_counts=True)
            m = max(m, int(anz.max()))
    return m


def _dichte_ausgeduennt(obj, P):
    """Dichte, wie sie nach dem Ausdünnen der Einstichnester übrig bleibt."""
    import copy
    k = copy.copy(obj)
    raster = G.Einstichraster(0.5)
    form = obj.poly.buffer(0.05)
    k.laeufe = [Lauf(G.ausduennen(l.punkte, raster, P.max_einstiche_r05, P.satin_max, form)[0], l.art)
                for l in obj.laeufe]
    return _max_dichte(k)


def _flicken(obj, poly, P):
    pts = [p for l in obj.laeufe for p in l.punkte]
    stellen = G.fehlstellen(poly, pts)
    if not stellen:
        return None
    stuecke = []
    for f in stellen:
        w, _ = G.bester_winkel(f, abstand=P.satin_abstand)
        if w is None:
            continue
        for sec in G.abschnitte(G.reihen(f, w, P.satin_abstand), max_versatz=1.0):
            sp = G.satin_abschnitt(sec, w, 0.0, P.satin_max)
            if len(sp) >= 2:
                stuecke.append(sp)
    if not stuecke:
        return None
    import copy
    laeufe = list(obj.laeufe)
    # Flicken vor die letzte Decklage setzen, damit diese die Übergänge deckt;
    # Verbindungen als Laufstich innerhalb der Form (kein Sprung, kein Schnitt)
    idx = max((i for i, l in enumerate(laeufe) if l.art == "satin"), default=len(laeufe) - 1)
    ziel = laeufe[idx].punkte[0]
    pos = laeufe[idx - 1].punkte[-1] if idx > 0 else ziel
    kette = [pos]
    while stuecke:
        j = min(range(len(stuecke)), key=lambda k: min(math.dist(pos, stuecke[k][0]), math.dist(pos, stuecke[k][-1])))
        sp = stuecke.pop(j)
        if math.dist(pos, sp[-1]) < math.dist(pos, sp[0]):
            sp = sp[::-1]
        kette += G.weg_innen(poly, pos, sp[0]) + list(sp[1:])
        pos = kette[-1]
    kette += G.weg_innen(poly, pos, ziel)
    neu = copy.copy(obj)
    neu.laeufe = laeufe[:idx] + [Lauf(kette, "satin")] + laeufe[idx:]
    return neu


def _form_ok(obj, poly, P=None):
    pts = [p for l in obj.laeufe for p in l.punkte]
    # Feine Linien werden absichtlich auf min_satin verbreitert (Profi-Praxis),
    # dazu kommen Zugausgleich und die verlängerten Säulenenden: das zählt
    # nicht als "über den Rand gestickt"
    extra = 0.0
    if P is not None and obj.art != "fuell":
        sb = strichbreite(poly)
        extra = max(0.0, (P.min_satin - sb) / 2) + P.zugausgleich_satin + 0.4 * max(sb, P.min_satin)
    fehlt, luecke, ueber = G.abdeckung(poly, pts, extra_rand_mm=extra)
    return (fehlt <= 0.03 and luecke <= 0.5 and ueber <= 0.05), (fehlt, luecke, ueber)


def _erzeuge_objekt(poly: Polygon, P: Parameter, start, fuellwinkel: float | None, nur_fuell: bool,
                    modus: str = "standard"):
    breite = G.max_breite_mm(poly)
    strich = strichbreite(poly)
    linienartig = (not nur_fuell) and (breite < P.duenn_unter or (strich < P.linie_unter and breite < max(1.6, 2.5 * strich)))
    if linienartig:
        diag = math.dist(poly.bounds[:2], poly.bounds[2:])
        # Kleinstdetails (z. B. ®-Zeichen von 2–3 mm) sind nicht sauber
        # stickbar; professionelle Dateien lassen sie weg
        if P.kleinstdetails_weglassen and strich < 0.45 and diag < 4.5:
            return None
        # Wie in professionell digitalisierten Dateien: feine Linien und kleine
        # Schrift als schmale Satinsäule mit Mindestbreite (Standard 1,0 mm),
        # statt als dünner Steppstich
        if P.min_satin > 0:
            # lange feine Linien (z. B. Gitter) bleiben schlanker als Schrift,
            # wie im Profi-Stick: 0,8 mm reichen dort für saubere Deckung
            ziel = min(P.min_satin, 0.8) if diag > 15 else P.min_satin
            breiter = poly.buffer(max(0.0, (ziel - strich) / 2), join_style=1)
            if isinstance(breiter, Polygon) and not breiter.is_empty:
                pts = G.satin_netz(breiter, max(P.satin_abstand, 0.48), 0.05, max(1.6, ziel + 0.4), start_pt=start)
                if pts:
                    obj = Objekt(breiter, "satin", 0)
                    obj.laeufe = [Lauf(pts, "satin")]
                    return obj
    if linienartig:
        obj = Objekt(poly, "gerad", 0)
        schritte = G.mittellinien_netz(poly, mit_kanten=True, start_pt=start)
        if schritte:
            # Steppstich auf der Mittellinie; ab 0,35 mm Linienbreite als
            # Dreifachstich, damit die Linie kräftig genug wird. Rückwege nur
            # einfach, damit an Kreuzungen nicht zu viele Einstiche entstehen.
            laenge = 1.5 if breite < 1.2 else P.geradstich_laenge
            pts = []
            for weg, neu, _, _r in schritte:
                lw = LineString(weg)
                # lange Linien gerade ziehen (Knick an Kreuzungen entfernen),
                # kurze Schriftbögen fein lassen
                gross = math.dist(poly.bounds[:2], poly.bounds[2:]) > 15
                weg = list(lw.simplify(0.3 if (gross or lw.length > 8) else 0.1).coords)
                if neu and strich >= 0.35:
                    teil = G.bohnenstich(weg, laenge)
                else:
                    teil = G.geradstich(weg, laenge if neu else 2.5)
                pts += teil if not pts else teil[1:]
            obj.laeufe.append(Lauf(pts, "gerad"))
        else:
            ring = G.ring_ab_punkt(list(poly.exterior.coords), start)
            obj.laeufe.append(Lauf(G.geradstich(ring, P.geradstich_laenge), "gerad"))
        return obj

    # Dichte an die Elementbreite anpassen: schmale Säulen lockerer (sonst
    # Fadenriss durch zu viele Einstiche), breite Satins etwas dichter
    # (sonst scheint der Stoff durch). Basis ist der Wert des Stoffprofils.
    from dataclasses import replace as _ersetze
    if strich < 1.0:
        P = _ersetze(P, satin_abstand=max(P.satin_abstand, 0.50))
    elif strich < 2.0:
        P = _ersetze(P, satin_abstand=max(P.satin_abstand, 0.45))
    elif strich > 4.0:
        P = _ersetze(P, satin_abstand=max(0.36, P.satin_abstand - 0.03))
    if breite < 4.0:
        # kleine Füllflächen: etwas lockerer, kürzere Stiche
        P = _ersetze(P, fuell_abstand=P.fuell_abstand + 0.03, fuell_stichlaenge=min(P.fuell_stichlaenge, 3.0))

    # Kleine Schrift / schmale Striche (bis ca. 1,2 mm): schmale Satinsäulen
    # entlang der Mittellinie, funktioniert für jede Buchstabenform
    schmal_bis, breit_bis = (1.6, 3.2) if P.text_satin else (P.schmal_satin_bis, 2.2)
    if not nur_fuell and strich < schmal_bis and breite < breit_bis:
        zug = min(P.zugausgleich_satin, 0.06 if strich < 1.0 else 0.12)
        pts = G.satin_netz(poly, P.satin_abstand, zug, max(1.6, breite + 0.2), start_pt=start)
        if pts:
            if math.dist(start, pts[-1]) < math.dist(start, pts[0]):
                pass  # Reihenfolge der Äste bleibt; Start ist der erste Ast
            obj = Objekt(poly, "satin", 0)
            obj.laeufe = [Lauf(pts, "satin")]
            return obj

    # Zugausgleich bei schmalen Formen begrenzen, sonst werden sie zu fett
    if breite < 2.0:
        from dataclasses import replace
        P = replace(P, zugausgleich_fuell=min(P.zugausgleich_fuell, breite * 0.08),
                    zugausgleich_satin=min(P.zugausgleich_satin, breite * 0.1))

    art, winkel = "fuell", None
    if breite <= P.satin_max and not nur_fuell:
        sm = None
        if breite <= P.satin_kurve_max and modus == "netz":
            # Satin entlang des Mittellinien-Netzes; Säulenbreite aus dem
            # Randabstand, Strichenden werden bis zur Spitze mitgenommen
            # (zweiter Versuch, wenn die einfache Mittellinie die Form nicht deckt)
            deck = G.satin_netz(poly, P.satin_abstand, P.zugausgleich_satin, P.satin_kurve_max, start_pt=start)
            if deck:
                mitte = G.mittellinien_netz(poly, 20.0, start_pt=start)
                sm = (deck, mitte if mitte else [deck[0], deck[0]])
        elif breite <= P.satin_kurve_max:
            sm = G.satin_mittellinie(poly, P.satin_abstand, P.zugausgleich_satin, P.satin_kurve_max,
                                     spur_mm=max(0.3, breite * 0.75))
            if sm is not None:
                deck, mitte = sm
                if math.dist(start, mitte[-1]) < math.dist(start, mitte[0]):
                    sm = (list(reversed(deck)), list(reversed(mitte)))
            elif P.text_satin:
                # verbundene Schreibschrift (verzweigte Mittellinie): Satin
                # entlang aller Äste, Stiche immer quer zum Strich wie beim Profi
                deck = G.satin_netz(poly, P.satin_abstand, P.zugausgleich_satin, P.satin_kurve_max, start_pt=start)
                if deck:
                    mitte = G.mittellinien_netz(poly, 20.0, start_pt=start)
                    sm = (deck, mitte if mitte else [deck[0], deck[0]])
        if sm is not None:
            deck, mitte = sm
            obj = Objekt(poly, "satin", 0)
            # Unterlage läuft die Mittellinie ab und endet wieder am Start,
            # danach beginnt die Decklage am selben Punkt
            if P.unterlage and strich >= 1.4:
                # Unterlage nach Säulenbreite (Prinzip wie BERNINA/Wilcom):
                # bis 3 mm Mittellauf, darüber zusätzlich Konturlauf
                # Mittellauf mit 2,5 mm Stichen: hält die Säule, ohne an
                # Kreuzungen (Hin- und Rückweg) Einstichnester zu bilden
                lauf = Lauf(G.geradstich(mitte, 2.5), "unterlage")
                if strich > 3.0:  # Konturlauf nur bei wirklich breiten Säulen (typische Strichbreite, nicht Knotenbreite)
                    for teil in G._polys(poly.buffer(-0.35, join_style=2)):
                        if teil.length > 2:
                            ring = G.ring_ab_punkt(list(teil.exterior.coords), lauf.punkte[-1])
                            lauf.punkte += G.geradstich(ring, 2.5)
                lauf.punkte += list(deck)
            else:
                lauf = Lauf(deck, "satin")
            obj.laeufe = [lauf]
            return obj
        w, p99 = G.bester_winkel(poly)
        if w is not None and p99 <= P.satin_max:
            art, winkel = "satin", w
    if art == "fuell":
        winkel = fuellwinkel if fuellwinkel is not None else (G.hauptachse_winkel(poly) + 0) % 180
    obj = Objekt(poly, art, winkel)
    pos = start

    # ---- Unterlage ----
    unterlage_laeufe = []
    if P.unterlage and breite >= 1.6:
        innen = poly.buffer(-0.35 if art == "satin" else -0.45, join_style=2)
        for teil in G._polys(innen):
            if teil.length < 2:
                continue
            ring = G.ring_ab_punkt(list(teil.exterior.coords), pos)
            unterlage_laeufe.append(G.geradstich(ring, 2.5))
            pos = unterlage_laeufe[-1][-1]
        if art == "satin" and strich >= 4.0:
            # breite Satinsäulen: zusätzlich Zickzack-Unterlage
            for teil in G._polys(poly.buffer(-0.5, join_style=2)):
                r = G.reihen(teil, winkel, 2.0)
                for sec in G.abschnitte(r):
                    unterlage_laeufe.append(G.satin_abschnitt(sec, winkel, 0.0, 99, 99))
        if art == "fuell" and breite >= 3.0 and P.gitter_unterlage:
            innen2 = poly.buffer(-0.7, join_style=2)
            for teil in G._polys(innen2):
                r = G.reihen(teil, (winkel + 90) % 180, P.unterlage_abstand)
                for sec in G.abschnitte(r):
                    unterlage_laeufe.append(
                        G.fuellstich_abschnitt(sec, (winkel + 90) % 180, 3.0, 0.0))
    erlaubt_u = poly.buffer(0.05)
    laeufe = _ordne_laeufe(unterlage_laeufe, start, erlaubt_u, P, "unterlage")
    if laeufe:
        pos = laeufe[-1].punkte[-1]

    # ---- Decklage ----
    abstand = P.satin_abstand / 2 if art == "satin" else P.fuell_abstand
    r = G.reihen(poly, winkel, abstand)
    secs = G.abschnitte(r)
    # Reihennummer je Abschnitt für sauberes Ziegelmuster
    y0 = r[0][0] if r else 0
    offen = [(s, _abschnitt_poly(s, winkel, abstand)) for s in secs if s]
    erledigt = []
    while offen:
        best = None
        for i, (s, sp) in enumerate(offen):
            for var, rechts in _varianten(s):
                rs = int(round((var[0][0] - y0) / abstand))
                pts = _stiche_abschnitt(var, art, winkel, P, rechts, rs)
                d = math.dist(pos, pts[0])
                if best is None or d < best[0]:
                    best = (d, i, pts)
        _, i, pts = best
        rest = [sp for k, (s, sp) in enumerate(offen) if k != i]
        # Verbindung nur über noch nicht gestickte Fläche (wird überdeckt)
        erlaubt = unary_union(rest + [offen[i][1]]).buffer(0.1) if rest else offen[i][1].buffer(0.1)
        verb = _verbinden(pos, pts[0], erlaubt, P)
        if verb is None:
            verb = _randweg(poly, pos, pts[0])
        if verb is None or not laeufe:
            laeufe.append(Lauf(pts, art))
        else:
            laeufe[-1].punkte += verb + pts
        pos = pts[-1]
        erledigt.append(offen.pop(i)[1])
    obj.laeufe = laeufe
    return obj


def _ordne_laeufe(liste, start, erlaubt, P, art):
    """Läufe nach Nähe ordnen und, wo möglich, ohne Sprung verbinden."""
    out = []
    pos = start
    rest = list(liste)
    while rest:
        i = min(range(len(rest)), key=lambda k: min(math.dist(pos, rest[k][0]), math.dist(pos, rest[k][-1])))
        pts = rest.pop(i)
        if math.dist(pos, pts[-1]) < math.dist(pos, pts[0]):
            pts = list(reversed(pts))
        verb = _verbinden(pos, pts[0], erlaubt, P) if out else None
        if verb is not None and out:
            out[-1].punkte += verb + pts
        else:
            out.append(Lauf(list(pts), art))
        pos = pts[-1]
    return out


weggelassen: list = []


def digitalisiere(polys_je_farbe: dict[int, list[Polygon]], reihenfolge: list[int], P: Parameter,
                  fuellwinkel: float | None = None):
    bloecke = []
    pos = (0.0, 0.0)
    for c in reihenfolge:
        polys = list(polys_je_farbe.get(c, []))
        if not polys:
            continue
        block = Farbblock(c)
        raster = G.Einstichraster(0.5)
        while polys:
            pt = Point(pos)
            i = min(range(len(polys)), key=lambda k: polys[k].distance(pt))
            poly = polys.pop(i)
            start = nearest_points(poly.exterior, pt)[0].coords[0]
            obj = erzeuge_objekt(poly, P, start, fuellwinkel)
            if obj is None:
                weggelassen.append(poly)
                continue
            if obj.laeufe:
                # Einstichnester (Kreuzungen, Innenkurven, Übergänge zwischen
                # Buchstaben) ausdünnen, auch über Objektgrenzen hinweg
                vorher = [list(l.punkte) for l in obj.laeufe]
                form_innen = obj.poly.buffer(0.05)
                probe = G.Einstichraster(raster.r)
                probe.zellen = {k: list(v) for k, v in raster.zellen.items()}
                neu, n_weg = [], 0
                for l in obj.laeufe:
                    pk, n = G.ausduennen(l.punkte, probe, P.max_einstiche_r05, P.satin_max, form_innen)
                    neu.append(pk); n_weg += n
                # Deckung nach dem Ausdünnen erneut prüfen; würde eine Lücke
                # entstehen, bleibt das Objekt unverändert
                if n_weg:
                    f1, l1, _ = G.abdeckung(obj.poly, [q for pk in neu for q in pk])
                    f0, l0, _ = G.abdeckung(obj.poly, [q for pk in vorher for q in pk])
                    if f1 > max(0.03, f0 + 0.005) or l1 > max(0.5, l0 + 0.1):
                        neu, n_weg = vorher, 0
                        for pk in neu:
                            for q in pk:
                                probe.add(q)
                raster = probe
                for l, pk in zip(obj.laeufe, neu):
                    l.punkte = pk
                ausgeduennt[0] += n_weg
                block.objekte.append(obj)
                pos = obj.laeufe[-1].punkte[-1]
        bloecke.append(block)
    return bloecke


def bestimme_reihenfolge(farben, anteile, label_ids):
    """Große/helle Flächen zuerst, dunkle Details (Konturen, Schrift) zuletzt."""
    from skimage.color import rgb2lab

    def L(rgb):
        return float(rgb2lab(np.array([[rgb]], float) / 255.0)[0, 0, 0])

    def schluessel(c):
        dunkel_detail = L(farben[c]) < 35 and anteile[c] < 0.35
        return (1 if dunkel_detail else 0, -anteile[c])

    return sorted(label_ids, key=schluessel)


def masken_mit_ueberlappung(label_bild, reihenfolge, px_pro_mm, ueberlappung_mm):
    """Jede Farbe läuft um 'ueberlappung' unter die später gestickten Farben,
    damit keine Lücken (Blitzer) zwischen den Farben entstehen."""
    r = max(1, int(round(ueberlappung_mm * px_pro_mm)))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    masken = {}
    for i, c in enumerate(reihenfolge):
        m = (label_bild == c).astype(np.uint8)
        spaeter = np.isin(label_bild, reihenfolge[i + 1:]).astype(np.uint8)
        if spaeter.any():
            m = m | (cv2.dilate(m, kern) & spaeter)
        masken[c] = m
    return masken
