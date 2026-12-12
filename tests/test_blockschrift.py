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
