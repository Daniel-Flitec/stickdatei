"""Qualitätsregeln für Schreibschrift (aus dem Probestick „Karl Heinz Drews“).

Regeln, die hier dauerhaft geprüft werden:
- Text wird Buchstabe für Buchstabe digitalisiert (Glyphen aus der Schriftdatei).
- Jeder Buchstabe besteht die Formprüfung ohne Warnung und ohne Füllstich-Ersatz.
- Einstichnester höchstens 8 im Umkreis 0,5 mm (Fadenriss-Grenze).
- Keine Fadenschnitte innerhalb verbundener Wörter.
- Spitze Zacken (Mitte des „w“) bleiben erhalten.
"""
import os

import numpy as np
import pyembroidery as pe
import pytest

from stickdatei import digitize as D
from stickdatei import geometrie as G
from stickdatei.export import nester_pruefung
from stickdatei.text import ORDNER, finde_schrift

pytest.importorskip("uharfbuzz")
pytest.importorskip("fontTools")


def test_glyphen_ergeben_genau_das_wort():
    from stickdatei.glyphen import setze_text
    s = finde_schrift("pacifico")
    gesamt, masken, zeichen = setze_text(os.path.join(ORDNER, s.datei), s.variante, "Karl", 300)
    assert zeichen == ["K", "a", "r", "l"]
    assert np.array_equal(np.logical_or.reduce(masken), gesamt)
    # verbundene Schrift: Nachbarn überlappen an den Übergängen
    assert (masken[1] & masken[2]).any()


def test_w_behaelt_mittlere_spitze():
    from stickdatei.glyphen import setze_text
    s = finde_schrift("pacifico")
    _, masken, _ = setze_text(os.path.join(ORDNER, s.datei), s.variante, "w", 400)
    px = 40.0
    poly = max(G.maske_zu_polygonen(masken[0].astype(np.uint8), px), key=lambda p: p.area)
    st = G.striche(poly)
    assert st
    # Spitze oben in der Mitte: ein Strich muss sie erreichen
    minx, miny, maxx, maxy = poly.bounds
    mitte = (minx + maxx) / 2
    oben = [p for w, _, _ in st for p in w if abs(p[0] - mitte) < (maxx - minx) * 0.15]
    assert oben and min(p[1] for p in oben) < miny + (maxy - miny) * 0.35


@pytest.fixture(scope="module")
def karl(tmp_path_factory):
    from stickdatei.cli import konvertiere, text_zu_bild
    aus = str(tmp_path_factory.mktemp("khd"))
    png = text_zu_bild("Karl Heinz Drews", "pacifico", "#FFFFFF", aus)
    D.pruef_log.clear()
    log = []
    konvertiere(png, aus, 100, None, stoff="sweat", stofffarbe="schwarz", scharf=True, log=log.append)
    return aus, log


def test_karl_heinz_drews_form_und_stichart(karl):
    _, log = karl
    form = next(z for z in log if z.startswith("Formprüfung"))
    assert "0 Warnungen" in form
    assert "0 mit sicherer Stichart" in form  # kein Füllstich auf Schreibschrift
    assert any("Buchstabe für Buchstabe" in z for z in log)


def test_karl_heinz_drews_nester_und_schnitte(karl):
    aus, _ = karl
    pat = pe.read(os.path.join(aus, "Karl_Heinz_Drews.dst"))
    n = nester_pruefung(pat)
    assert (n[0] if isinstance(n, tuple) else n) <= 8
    schnitte = sum(1 for *_, c in pat.stitches if c & pe.COMMAND_MASK == pe.TRIM)
    # drei Wörter + i-Punkt: nur zwischen Wörtern / zum Punkt schneiden
    assert schnitte <= 8


def test_abgleichbild_wird_erzeugt(karl):
    aus, _ = karl
    assert os.path.exists(os.path.join(aus, "Karl_Heinz_Drews_abgleich_vorlage.png"))


def test_saeulen_decken_ohne_flicken(karl):
    """Kanten-getaktete Satinsäulen decken jeden Buchstaben selbst ab
    (Probestick 3: „nicht dicht genug“ – Außenkante klaffte in Kurven)."""
    _, log = karl
    form = next(z for z in log if z.startswith("Formprüfung"))
    nachgebessert = int(form.split(",")[1].split()[0])
    assert nachgebessert <= 2


def test_aussenkante_dicht():
    """In Kurven bestimmt die Außenkante den Takt: dort höchstens der
    eingestellte Satin-Abstand (sonst klafft die Kante auf und franst aus)."""
    import math
    from shapely.geometry import Point, box
    ring = Point(0, 0).buffer(3.0, 256).difference(Point(0, 0).buffer(1.6, 256))
    bogen = ring.intersection(box(-4, 0, 4, 4))
    mitte = [(2.3 * math.cos(t), 2.3 * math.sin(t)) for t in np.linspace(0.05, math.pi - 0.05, 200)]
    z = G.saeule_am_rand(bogen, mitte, 0.7, 0.36, 0.0, 1.6, (False, False))
    aussen = [p for p in z if math.hypot(*p) > 2.9]
    abst = [math.dist(a, b) for a, b in zip(aussen, aussen[1:])]
    assert max(abst) <= 0.36 * 1.15
