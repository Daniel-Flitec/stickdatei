"""Qualitätsprüfung vor der Ausgabe (Profi-Grenzen).

Daniels Vorgabe: Es darf nur eine Stickdatei herauskommen, die zu 100 %
stickbar ist. Verstößt eine Datei gegen eine Grenze, gibt das Programm sie
nicht frei, nennt den Grund und schlägt eine Lösung vor (z. B. größere
Endbreite).

Lehren aus Probestick Müller-Logo (12.12.2026, 120 mm, schwarzer Jersey):
- Innenräume der kleinen Fettschrift waren nur 0,7–0,9 mm breit. Mit 40er
  Garn (~0,4 mm) und Zug auf Maschenware laufen sie zu, das Garn staut sich
  auf vorhandenen Stichen („Klumpen“, „Garten“ wird zu „Qorten“) und der
  Faden reißt (Orange).
- Weiße Füllung auf Schwarz mit 0,40 mm Reihen deckte nicht (Stoff scheint in
  Reihen durch).
"""
from __future__ import annotations

import math

import shapely
from shapely.geometry import Polygon

# Kleinster stickbarer Innenraum (Loch in „a“, „e“, „o“ …): Fadenbreite
# 0,4 mm je Seite + Spiel. Darunter läuft er zu.
INNENRAUM_STICK_MIN = 0.55  # Profi-Datei Flitec_90.PES stickt 0,56–0,59 mm sauber
INNENRAUM_ANTEIL_STRICH = 0.75
# So weit darf das Programm Striche selbst verschlanken, um Innenräume zu
# öffnen (Profi-Technik „Counter öffnen“); mehr verfälscht die Schrift.
OEFFNEN_MAX = 0.2
# Mindest-Strichbreite nach dem Verschlanken (darunter sinkt Satin ein)
STRICH_MIN_NACH_OEFFNEN = 0.8
GRENZE_NEST = 8


def innenraum_breite(poly: Polygon, belegt=None) -> float | None:
    """Kleinste Breite der Löcher (Innenräume) eines Buchstabens in mm
    (Durchmesser des größten einbeschriebenen Kreises), None ohne Loch.
    Löcher, die eine andere Garnfarbe ausfüllt (Wappen, Bilder), sind keine
    Innenräume: dort liegt Stich an Stich, nichts kann zulaufen."""
    breiten = []
    for ring in poly.interiors:
        loch = Polygon(ring)
        if loch.area < 0.02:
            continue
        if belegt is not None and loch.intersection(belegt).area > 0.5 * loch.area:
            continue
        kreis = shapely.maximum_inscribed_circle(loch, 0.01)
        breiten.append(2 * kreis.length)
    return min(breiten) if breiten else None


def innenraeume_pruefen(polys_je_farbe: dict, strichbreite, log=print):
    """Prüft je Farbe die Innenräume. Sind sie zu eng, werden die Striche
    dieser Farbe so weit verschlankt, dass die Innenräume INNENRAUM_STICK_MIN
    erreichen (höchstens OEFFNEN_MAX je Seite). Rückgabe:
    (neue_polys, hinweise, fehler, groessen_faktor)."""
    hinweise, fehler = [], []
    faktor = 1.0
    neu = {}
    from shapely.ops import unary_union
    for c, polys in polys_je_farbe.items():
        belegt = unary_union([p for cc, ps in polys_je_farbe.items() if cc != c for p in ps])
        ib = lambda q: innenraum_breite(q, belegt)
        # erforderliche Innenraumbreite je Buchstabe: mindestens 0,6 mm und bei
        # fetten Schriften 65 % der Strichbreite (dicke Satinsäulen drücken mit
        # Zugausgleich und Fadenvolumen stärker in den Innenraum). Referenz:
        # Profi-Datei „Der Insektenschutz“ (dünne Striche) stickt 0,56 mm sauber,
        # fette Müller-Unterzeile mit 0,76 mm lief zu.
        defizit, w, req_w = 0.0, None, INNENRAUM_STICK_MIN
        for q in polys:
            b = ib(q)
            if b is None:
                continue
            req = max(INNENRAUM_STICK_MIN, min(1.0, INNENRAUM_ANTEIL_STRICH * strichbreite(q)))
            if req - b > defizit:
                defizit, w, req_w = req - b, b, req
        if defizit <= 0.02:
            neu[c] = polys
            continue
        e = defizit / 2 + 0.01
        betroffen = [q for q in polys if ib(q) is not None or _gleiche_zeile(q, polys)]
        mit_loch = [q for q in betroffen if ib(q) is not None]
        strich_min = min((strichbreite(q) for q in mit_loch), default=9.9)
        if e <= OEFFNEN_MAX and strich_min - 2 * e >= STRICH_MIN_NACH_OEFFNEN:
            ids = {id(q) for q in betroffen}
            aus = []
            for q in polys:
                if id(q) in ids:
                    # kleine Teile (Akzente, Punkte) nur so weit, wie ihr Strich erlaubt
                    e_q = min(e, max(0.0, (strichbreite(q) - STRICH_MIN_NACH_OEFFNEN) / 2))
                    r = q.buffer(-e_q, join_style=1) if e_q > 0 else q
                    teile = [g for g in getattr(r, "geoms", [r]) if g.area > 0.05]
                    aus.extend(teile if teile else [q])
                else:
                    aus.append(q)
            neu[c] = aus
            hinweise.append(
                f"Innenräume nur {w:.2f} mm breit (bei dieser Strichstärke stickbar ab {req_w:.2f} mm): Striche dieser Farbe "
                f"um {2 * e:.2f} mm verschlankt, damit „a“, „e“, „o“ … offen bleiben. Abweichung von der Vorlage; "
                f"originalgetreu erst ab Faktor {req_w / w:.2f} der Größe.")
            log(f"Innenräume {w:.2f} mm -> Striche um {2 * e:.2f} mm verschlankt")
        else:
            neu[c] = polys
            faktor = max(faktor, req_w / w)
            fehler.append(f"Innenräume nur {w:.2f} mm breit (mindestens {req_w:.2f} mm), "
                          f"die Schrift läuft zu und der Faden kann reißen.")
    return neu, hinweise, fehler, faktor


# Strichzeichnung (Linienbild, z. B. Tierportrait): Innenräume sind kleine
# Lichter (Augenglanz, Nasenlicht) und Zwischenräume zwischen Linien. Sie
# werden örtlich aufgeweitet statt alle Striche zu verschlanken.
ZEICHNUNG_LOCH_MIN = 0.9      # mm, so breit muss ein Licht bleiben (Satin 0,4 mm Garn je Seite + Zug)
ZEICHNUNG_OEFFNEN_MAX = 0.3   # mm je Seite, mehr verfälscht das Motiv


def ist_strichzeichnung(polys_je_farbe: dict, strichbreite) -> bool:
    """Linienbild erkennen: eine Garnfarbe, viele Einzelobjekte, überwiegend
    feine Striche (Median unter 0,8 mm). Schriftzüge haben weniger Objekte
    oder breitere Striche und bleiben beim Schrift-Verfahren."""
    if len(polys_je_farbe) != 1:
        return False
    polys = next(iter(polys_je_farbe.values()))
    if len(polys) < 40:
        return False
    sb = sorted(strichbreite(q) for q in polys)
    return sb[len(sb) // 2] < 0.8


def lichter_oeffnen(polys_je_farbe: dict, log=print):
    """Zu enge Löcher (Lichter) einer Strichzeichnung örtlich auf
    ZEICHNUNG_LOCH_MIN aufweiten. Rückgabe: (polys, hinweise, fehler)."""
    hinweise, fehler, neu = [], [], {}
    for c, polys in polys_je_farbe.items():
        aus = []
        for q in polys:
            loecher = []
            for ring in q.interiors:
                loch = Polygon(ring)
                if loch.area < 0.02:
                    continue
                w = 2 * shapely.maximum_inscribed_circle(loch, 0.01).length
                if w >= ZEICHNUNG_LOCH_MIN:
                    continue
                e = (ZEICHNUNG_LOCH_MIN - w) / 2 + 0.01
                if e > ZEICHNUNG_OEFFNEN_MAX:
                    fehler.append(f"Licht bei x={loch.centroid.x:.0f}, y={loch.centroid.y:.0f} mm nur {w:.2f} mm breit, "
                                  f"läuft zu.")
                    continue
                loecher.append((loch, w, e))
            if loecher:
                r = q
                for loch, w, e in loecher:
                    r = r.difference(loch.buffer(e, join_style=1))
                teile = [g for g in getattr(r, "geoms", [r]) if g.area > 0.05]
                aus.extend(teile)
                for loch, w, e in loecher:
                    hinweise.append(f"Licht bei x={loch.centroid.x:.0f}, y={loch.centroid.y:.0f} mm von {w:.2f} auf "
                                    f"{ZEICHNUNG_LOCH_MIN:.2f} mm aufgeweitet (umliegende Linie dort {e:.2f} mm je Seite schmaler), "
                                    f"damit es beim Sticken offen bleibt. Abweichung von der Vorlage.")
                log(f"Strichzeichnung: {len(loecher)} enge Lichter aufgeweitet")
            else:
                aus.append(q)
        neu[c] = aus
    return neu, hinweise, fehler


def _gleiche_zeile(q, polys):
    """Gehört q zu einer Zeile mit Buchstaben, die Löcher haben? (dann wird
    die ganze Zeile gleichmäßig verschlankt)"""
    b = q.bounds
    h = b[3] - b[1]
    for p in polys:
        if p is q or not p.interiors:
            continue
        pb = p.bounds
        ph = pb[3] - pb[1]
        ueb = min(b[3], pb[3]) - max(b[1], pb[1])
        if h > 0 and ph > 0 and ueb >= 0.6 * min(h, ph) and max(h, ph) <= 1.6 * min(h, ph):
            return True
    return False


def freigabe(fehler: list[str], faktor: float, breite_mm: float, hoehe_mm: float) -> str | None:
    """Text für den Abbruch oder None, wenn die Datei freigegeben ist."""
    if not fehler:
        return None
    vorschlag = math.ceil(breite_mm * faktor / 5.0) * 5
    zeilen = ["QUALITÄTSPRÜFUNG NICHT BESTANDEN – keine Stickdatei ausgegeben:"]
    zeilen += [f"  - {f}" for f in fehler]
    if faktor > 1.0:
        zeilen.append(f"Lösung: Endbreite mindestens {vorschlag} mm (statt {breite_mm:.0f} mm) wählen, "
                      f"oder die kleine Schrift in der Vorlage größer/schlanker setzen.")
    zeilen.append("Mit --trotzdem wird die Datei dennoch erzeugt (nicht empfohlen).")
    return "\n".join(zeilen)
