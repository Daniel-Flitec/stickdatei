"""Qualitätssperre (Probestick Müller-Logo 12.12.2026: kleine Fettschrift
lief zu, Orange riss). Eine Datei wird nur ausgegeben, wenn sie stickbar ist."""
import math

import pyembroidery as pe
from shapely.geometry import Point, box

import stickdatei.qualitaet as Q
from stickdatei.digitize import strichbreite
from stickdatei.export import nester_begrenzen, nester_pruefung


def _o(innen, strich):
    r = innen / 2
    return Point(0, 0).buffer(r + strich, 64).difference(Point(0, 0).buffer(r, 64))


def test_enger_innenraum_wird_geoeffnet():
    # „o“ mit 0,75 mm Loch und 1,2 mm Strich: knapp zu eng -> Striche werden
    # verschlankt (Hinweis), keine Sperre
    neu, hinw, fehler, _ = Q.innenraeume_pruefen({0: [_o(0.75, 1.2)]}, strichbreite, log=lambda *a: None)
    assert not fehler and hinw
    assert Q.innenraum_breite(neu[0][0]) >= 0.85


def test_viel_zu_enger_innenraum_sperrt_mit_groessenvorschlag():
    neu, hinw, fehler, faktor = Q.innenraeume_pruefen({0: [_o(0.3, 1.4)]}, strichbreite, log=lambda *a: None)
    assert fehler and faktor > 2.5
    text = Q.freigabe(fehler, faktor, 120, 36)
    assert "NICHT BESTANDEN" in text and "Endbreite mindestens" in text


def test_loch_mit_anderer_farbe_ist_kein_innenraum():
    # Wappen: im Loch liegt eine andere Garnfarbe -> kann nicht zulaufen
    ring = _o(0.3, 1.4)
    neu, hinw, fehler, _ = Q.innenraeume_pruefen({0: [ring], 1: [Point(0, 0).buffer(0.2)]}, strichbreite,
                                                log=lambda *a: None)
    assert not fehler and not hinw


def test_teilungspunkt_im_nest_wird_verschoben():
    # 8 Einstiche dicht bei (0|0), danach ein geteilter Satinstich, dessen
    # Mitte genau dort liegt: Weglassen ergäbe 7 mm Stich -> verschieben
    pat = pe.EmbPattern()
    for k in range(8):
        a = k * math.pi / 4
        pat.add_stitch_absolute(pe.STITCH, round(2.5 * math.cos(a) * 10), round(2.5 * math.sin(a) * 10))
        pat.add_stitch_absolute(pe.STITCH, round(0.2 * math.cos(a) * 10), round(0.2 * math.sin(a) * 10))
    pat.add_stitch_absolute(pe.STITCH, -35, 0)
    pat.add_stitch_absolute(pe.STITCH, 0, 0)
    pat.add_stitch_absolute(pe.STITCH, 35, 0)
    pat.add_stitch_absolute(pe.STITCH, 35, 20)
    nester_begrenzen(pat, 8, max_stich=4.0)
    assert nester_pruefung(pat) <= 8
    st = [(x / 10, y / 10) for x, y, c in pat.stitches if (c & pe.COMMAND_MASK) == pe.STITCH]
    assert max(math.dist(a, b) for a, b in zip(st, st[1:])) <= 4.6


def test_strichzeichnung_lichter_oeffnen():
    """Linienbild (Hundekopf 12/2026): enge Lichter (Augenglanz 0,65 mm)
    werden örtlich auf 0,9 mm aufgeweitet statt das Motiv zu sperren."""
    from shapely.geometry import Point
    from stickdatei import qualitaet as Q
    ring = Point(0, 0).buffer(2.0).difference(Point(0, 0).buffer(0.325))
    neu, hinw, fehler = Q.lichter_oeffnen({0: [ring]}, log=lambda *a: None)
    assert not fehler and hinw
    loch = neu[0][0].interiors[0]
    import shapely
    from shapely.geometry import Polygon
    assert 2 * shapely.maximum_inscribed_circle(Polygon(loch), 0.01).length >= Q.ZEICHNUNG_LOCH_MIN - 0.02


def test_strichzeichnung_erkennung():
    from shapely.geometry import box
    from stickdatei import qualitaet as Q
    from stickdatei import digitize as D
    striche = [box(i * 2, 0, i * 2 + 0.5, 8) for i in range(45)]
    assert Q.ist_strichzeichnung({0: striche}, D.strichbreite)
    assert not Q.ist_strichzeichnung({0: striche[:10]}, D.strichbreite)
