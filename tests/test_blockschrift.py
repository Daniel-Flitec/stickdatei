"""Kleine fette Blockschrift in Bildern (z. B. Logo-Unterzeile, 6 mm hoch)."""
import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

import stickdatei.geometrie as G


def _fettes_h():
    # 6 mm hohes „H“: Schenkel 2,2 mm, Querbalken 1,4 mm (wie Arial Black)
    return unary_union([box(0, 0, 2.2, 5.8), box(3.8, 0, 6.0, 5.8), box(2.0, 2.2, 4.0, 3.6)]).buffer(0.05).buffer(-0.05)


def test_kurze_schenkel_bleiben_erhalten():
    # Die vier Schenkel ragen nur ~1,8 mm über den Knoten hinaus; früher
    # wurden drei davon als Skelett-Artefakt abgeschnitten (61 % Lücke)
    st = G.striche(_fettes_h())
    assert st is not None and len(st) == 3
    saeulen = G.satin_striche_rand(_fettes_h(), 0.36, 0.2, 5.8, min_breite=1.0, mit_mitte=True)
    assert saeulen and len(saeulen) == 3


def test_innenraum_bleibt_offen():
    # zwei Striche mit 0,75 mm Spalt (Innenraum von „a“/„e“): der
    # Zugausgleich darf den Spalt nicht unter INNENRAUM_MIN zuziehen
    poly = unary_union([box(0, 0, 8, 1.4), box(0, 2.15, 8, 3.55), box(0, 0, 1.4, 3.55)])
    pts = []
    for z in G.satin_striche_rand(poly, 0.36, 0.2, 3.0, min_breite=1.0, mit_mitte=True) or []:
        punkte = z[0] if isinstance(z, tuple) else z
        pts += [p for p in punkte if 3.0 < p[0] < 7.0]
    innen_unten = [p[1] for p in pts if 1.0 < p[1] < 1.9]
    innen_oben = [p[1] for p in pts if 1.9 <= p[1] < 2.8]
    assert innen_unten and innen_oben
    assert min(innen_oben) - max(innen_unten) >= G.INNENRAUM_MIN - 0.05


def test_maschenware_keine_langen_satinstiche():
    import stickdatei.digitize as D
    import stickdatei.stoffe as S
    P = S.wende_an(D.Parameter(), S.finde_stoff("jersey"))
    assert P.satin_teilen_ab <= 4.0


def test_spalt_zwischen_flaechen_bleibt_offen():
    # Fensterkreuz: vier Felder mit 0,6 mm Abstand dürfen nicht zuwachsen
    import stickdatei.digitize as D
    import stickdatei.stoffe as S
    P = S.wende_an(D.Parameter(), S.finde_stoff("jersey"))
    felder = [box(0, 0, 4.8, 4.5), box(5.4, 0, 10.2, 4.5)]
    bl = D.digitalisiere({0: felder}, [0], P)
    links = [p[0] for o in bl[0].objekte for l in o.laeufe for p in l.punkte if p[0] < 5.1]
    rechts = [p[0] for o in bl[0].objekte for l in o.laeufe for p in l.punkte if p[0] >= 5.1]
    assert min(rechts) - max(links) >= 0.3


def test_fensterfelder_bleiben_getrennt():
    # vier Scheiben 4,8 × 4,5 mm mit 0,6 mm Kreuz (Müller-Logo, 120 mm):
    # auch als Satin darf der Zugausgleich das Kreuz nicht zunähen
    import stickdatei.digitize as D
    import stickdatei.stoffe as S
    P = S.wende_an(D.Parameter(), S.finde_stoff("jersey"))
    felder = [box(0, 0, 4.8, 4.5), box(5.4, 0, 10.2, 4.5), box(0, 5.1, 4.8, 9.6), box(5.4, 5.1, 10.2, 9.6)]
    bl = D.digitalisiere({0: felder}, [0], P)
    pts = [p for o in bl[0].objekte for l in o.laeufe for p in l.punkte]
    links = [p[0] for p in pts if p[0] < 5.1]
    rechts = [p[0] for p in pts if p[0] >= 5.1]
    oben = [p[1] for p in pts if p[1] < 4.8]
    unten = [p[1] for p in pts if p[1] >= 4.8]
    assert min(rechts) - max(links) >= 0.3
    assert min(unten) - max(oben) >= 0.3


def test_breiter_bogen_ohne_faecher():
    # fettes „u“ (Strich 3,7 mm, enger Innenbogen): keine sich kreuzenden
    # Fächerstiche – sonst lieber Füllstich
    import stickdatei.digitize as D
    import stickdatei.stoffe as S
    from shapely.geometry import Point
    P = S.wende_an(D.Parameter(), S.finde_stoff("jersey"))
    aussen = unary_union([box(0, 0, 9.0, 8.0), Point(4.5, 8.0).buffer(4.5)])
    innen = unary_union([box(3.7, -1, 5.3, 8.0), Point(4.5, 8.0).buffer(0.8)])
    u = aussen.difference(innen).intersection(box(0, 0, 9.0, 12.5))
    bl = D.digitalisiere({0: [u]}, [0], P)
    for o in bl[0].objekte:
        assert D._kreuzungen(o) <= D.KREUZUNG_MAX + 0.01


def test_h_querbalken_endet_an_den_schenkeln():
    # Querbalken lief früher in die Schenkel hinein (dichter Zickzack-Knoten
    # im „H“ von „Haus“); er darf höchstens ~0,4 mm in den Schenkel ragen
    saeulen = G.satin_striche_rand(_fettes_h(), 0.36, 0.2, 5.8, min_breite=1.0, mit_mitte=True)
    quer = [z[0] if isinstance(z, tuple) else z for z in saeulen]
    quer = [p for p in quer if max(q[1] for q in p) - min(q[1] for q in p) < 3.0]
    assert len(quer) == 1
    xs = [q[0] for q in quer[0]]
    assert min(xs) >= 2.2 - 0.4 and max(xs) <= 3.8 + 0.4
