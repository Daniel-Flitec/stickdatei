"""Kommandozeile: Bild -> DST + Stickvorlage (PDF) + Vorschau (PNG) + Farbfolge (CSV)."""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import pyembroidery as pe
from PIL import Image

from . import colors as C
from . import digitize as D
from . import geometrie as G
from .export import GRENZE_EINSTICHE, GRENZE_NEST, baue_muster, dichte_pruefung, nester_pruefung, schreibe_dst
from .loader import als_array, ist_vektor, lade_bild, seitenverhaeltnis
from .vorlage import erstelle_vorlage
from .vorschau import rendere
from .vektor import schreibe_svg
from . import stoffe as S

PX_PRO_MM = 10.0  # 0,1 mm = DST-Auflösung


def inhalt_rahmen(img, hintergrund_sticken=False):
    """Begrenzungsrahmen des Motivs (ohne transparenten/einfarbigen Rand)."""
    a = np.asarray(img).astype(np.int32)
    rgb, al = a[:, :, :3], a[:, :, 3]
    motiv = al >= 128
    if not hintergrund_sticken:
        rand = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        rand_al = np.concatenate([al[0], al[-1], al[:, 0], al[:, -1]]) >= 128
        if rand_al.mean() > 0.5:
            farbe = np.median(rand[rand_al], axis=0)
            nahe = (np.abs(rand - farbe).sum(1) < 45)[rand_al].mean()
            if nahe >= 0.6:
                motiv &= np.abs(rgb - farbe).sum(2) >= 45
    ys, xs = np.nonzero(motiv)
    if len(xs) == 0:
        return 0, 0, img.width, img.height
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


STOFFFARBEN = {
    "schwarz": (25, 25, 25), "anthrazit": (55, 58, 62), "dunkelgrau": (70, 70, 72), "grau": (128, 128, 128),
    "hellgrau": (190, 190, 190), "weiss": (245, 245, 245), "weiß": (245, 245, 245), "navy": (25, 35, 70),
    "dunkelblau": (25, 35, 70), "blau": (30, 70, 160), "rot": (180, 30, 35), "grün": (40, 120, 50),
    "gruen": (40, 120, 50), "beige": (220, 205, 175), "braun": (95, 65, 45),
}


def farbe_aus_text(t):
    t = t.strip().lower()
    if t in STOFFFARBEN:
        return STOFFFARBEN[t]
    h = t.lstrip("#")
    if len(h) == 6:
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    raise ValueError(f"Stofffarbe '{t}' unbekannt. Hex (#202020) oder: {', '.join(STOFFFARBEN)}")


def text_zu_bild(text, schrift_name, textfarbe, ausgabe):
    """Rendert den Text sehr hoch aufgelöst als PNG und gibt den Pfad zurück."""
    from .text import finde_schrift, rendere_text
    schrift = finde_schrift(schrift_name)
    tf = textfarbe.strip()
    if tf.startswith("#"):
        rgb = farbe_aus_text(tf)
    else:
        pal = C.lade_palette("madeira")
        treffer = [g for g in pal if g.nummer == tf]
        if not treffer:
            raise ValueError(f"Madeira-Nummer {tf} nicht gefunden")
        rgb = treffer[0].rgb
    ziel = ausgabe or "."
    os.makedirs(ziel, exist_ok=True)
    name = "".join(ch if ch.isalnum() else "_" for ch in text.replace("\\n", " "))[:30].strip("_") or "text"
    pfad = os.path.join(ziel, f"{name}.png")
    from .text import rendere_glyphen
    r = rendere_glyphen(text.replace("\\n", "\n"), schrift, rgb, groesse_px=900)
    if r is not None:
        # Glyphmasken neben dem Bild ablegen: daraus wird Buchstabe für
        # Buchstabe digitalisiert (wie das saubere Einzel-„D“)
        img, masken, zeichen = r
        np.savez_compressed(os.path.splitext(pfad)[0] + "_glyphen.npz",
                            masken=np.packbits(np.stack(masken), axis=-1), form=np.array(masken[0].shape),
                            zeichen=np.array(zeichen))
    else:
        img = rendere_text(text.replace("\\n", "\n"), schrift, rgb, groesse_px=900)
    img.save(pfad)
    return pfad


def lade_glyphen(eingabe, w_px, h_px, box):
    """Glyphmasken zum Text-PNG laden und genau wie das Bild skalieren und
    beschneiden. Rückgabe: Liste bool-Masken im Raster des Motivs oder None."""
    pfad = os.path.splitext(eingabe)[0] + "_glyphen.npz"
    if not os.path.exists(pfad):
        return None
    from PIL import Image
    d = np.load(pfad)
    h, w = (int(v) for v in d["form"])
    masken = np.unpackbits(d["masken"], axis=-1)[:, :, :w].astype(bool)
    out = []
    for m in masken:
        im = Image.fromarray((m * 255).astype(np.uint8), "L").resize((w_px, h_px), Image.LANCZOS).crop(box)
        out.append(np.asarray(im) > 127)
    return out


def text_hinweise(text, schrift_name, breite, hoehe, png, stoff=None, log=None):
    """Prüft die Schriftgröße gegen Profi-Richtwerte und gibt Hinweise zurück.
    Richtwerte: Kleinbuchstaben mind. 6,2 mm (Twill/Polo), schwere
    Maschenware/Sweat 6,4–7,6 mm; Schreibschriften brauchen mehr (ASI:
    verzierte Schriften unter ca. 12 mm Gesamthöhe sticken selten sauber)."""
    from .text import finde_schrift, x_hoehe_anteil
    s = finde_schrift(schrift_name)
    zeilen = max(1, text.count("\\n") + 1)
    h = []
    with Image.open(png) as im:
        ratio = im.width / im.height
    ges_h = hoehe if hoehe else (breite / ratio if breite else None)
    if ges_h:
        zeilen_h = ges_h / zeilen
        if zeilen_h * 0.75 < s.min_hoehe_mm:
            h.append(f"Achtung: Großbuchstaben ca. {zeilen_h * 0.75:.1f} mm hoch, für {s.name} werden mindestens "
                     f"{s.min_hoehe_mm:.0f} mm empfohlen. Größer sticken oder kräftigere Schrift wählen.")
        if any(ch.islower() for ch in text):
            xh = zeilen_h * x_hoehe_anteil(text, s)
            ziel = (stoff.min_klein_mm if stoff is not None else 6.2)
            if "Schreib" in s.stil or "Pinsel" in s.stil:
                ziel += 0.6  # Schreibschrift: dünne Verbindungen brauchen etwas mehr Höhe
            if xh < ziel:
                faktor = ziel / xh
                vorschlag = (f"{breite * faktor:.0f} mm Breite" if breite else f"{ges_h * faktor:.0f} mm Höhe")
                text_w = (f"Achtung: Kleinbuchstaben nur ca. {xh:.1f} mm hoch. Richtwert"
                          f"{' für ' + stoff.name if stoff is not None else ''}: mind. {ziel:.1f} mm. "
                          f"Empfehlung: mind. {vorschlag}, sonst feines Garn (60er) mit Nadel 65/9–70/10 "
                          f"und langsam sticken (max. ca. 600–800 Stiche/min).")
                h.append(text_w)
                if log:
                    log(text_w)
    h.append(f"Schrift: {s.name} ({s.stil}).")
    return h


def motiv_masse(eingabe, hintergrund_sticken=False, seite=0):
    """Seitenverhältnis der Datei, Motivrahmen (Anteile 0..1) und
    Seitenverhältnis des Motivs ohne Hintergrundrand."""
    ratio = seitenverhaeltnis(eingabe)
    vw = 800
    vh = max(1, int(round(vw / ratio)))
    probe = lade_bild(eingabe, vw, vh, seite)
    x0, y0, x1, y1 = inhalt_rahmen(probe, hintergrund_sticken)
    rahmen = (x0 / vw, y0 / vh, x1 / vw, y1 / vh)
    motiv_ratio = ((rahmen[2] - rahmen[0]) * ratio) / (rahmen[3] - rahmen[1])
    return ratio, rahmen, motiv_ratio


def zielgroesse(motiv_ratio, breite_mm=None, hoehe_mm=None):
    """Endgröße immer proportional. Nur Breite oder nur Höhe: die andere Seite
    folgt. Beides angegeben: Motiv passt proportional in diesen Rahmen."""
    if not breite_mm and not hoehe_mm:
        raise ValueError("Bitte die Endgröße der Stickdatei angeben (Breite oder Höhe in mm).")
    if breite_mm and hoehe_mm:
        if breite_mm / hoehe_mm > motiv_ratio:
            breite_mm = None
        else:
            hoehe_mm = None
    if breite_mm:
        return float(breite_mm), breite_mm / motiv_ratio
    return hoehe_mm * motiv_ratio, float(hoehe_mm)


def frage_groesse(eingabe, motiv_ratio):
    """Fragt in der Konsole nach der Endgröße."""
    print(f"\n{os.path.basename(eingabe)}: Seitenverhältnis Breite:Höhe = {motiv_ratio:.3f} : 1")
    while True:
        a = input("Endgröße der Stickdatei? Breite in mm (z. B. 90) oder Höhe mit h (z. B. h60): ").strip().lower()
        a = a.replace(",", ".").replace("mm", "").strip()
        try:
            if a.startswith("h"):
                b, h = zielgroesse(motiv_ratio, None, float(a[1:]))
            else:
                b, h = zielgroesse(motiv_ratio, float(a.lstrip("b")), None)
        except ValueError:
            print("Bitte eine Zahl eingeben.")
            continue
        if b <= 0 or h <= 0:
            continue
        print(f"→ Motiv wird {b:.1f} × {h:.1f} mm.")
        return b, h


class QualitaetsFehler(Exception):
    """Datei verletzt Profi-Grenzen und wird nicht ausgegeben."""


FUELL_ABSTAND_DUNKEL = 0.32
SATIN_ABSTAND_DUNKEL = 0.38


def konvertiere(eingabe, ausgabe_dir=None, breite_mm=None, hoehe_mm=None, max_farben=12,
                garne=("madeira",), hintergrund_sticken=False, fuellwinkel=None,
                dichte=None, ohne_unterlage=False, farben_hex=None, seite=0, log=print, stoff=None,
                bernina_exp=True, stofffarbe=None, scharf=False, extra_hinweise=None, trotzdem=False):
    if stoff is None:
        raise ValueError("Bitte die Stoffart angeben (z. B. baumwolle, jersey, pique, sweat, fleece, twill, softshell, leder).")
    if isinstance(stoff, str):
        stoff = S.finde_stoff(stoff)
    name = os.path.splitext(os.path.basename(eingabe))[0]
    ausgabe_dir = ausgabe_dir or os.path.join(os.path.dirname(os.path.abspath(eingabe)), name + "_stick")
    os.makedirs(ausgabe_dir, exist_ok=True)

    # ---- Größe ----
    ratio, (fx0, fy0, fx1, fy1), motiv_ratio = motiv_masse(eingabe, hintergrund_sticken, seite)
    breite_mm, hoehe_mm = zielgroesse(motiv_ratio, breite_mm, hoehe_mm)
    ges_w = breite_mm / (fx1 - fx0)
    ges_h = hoehe_mm / (fy1 - fy0)
    # Feine Details brauchen Auflösung: bis 200 mm mit 0,05 mm je Pixel arbeiten
    PX = PX_PRO_MM * 2 if max(breite_mm, hoehe_mm) <= 200 else PX_PRO_MM
    w_px, h_px = int(round(ges_w * PX)), int(round(ges_h * PX))
    log(f"Lade {os.path.basename(eingabe)}, Motiv {breite_mm:.1f} x {hoehe_mm:.1f} mm ...")
    img = lade_bild(eingabe, w_px, h_px, seite)
    rand = int(1.5 * PX)
    box = (max(0, int(fx0 * w_px) - rand), max(0, int(fy0 * h_px) - rand),
           min(w_px, int(fx1 * w_px) + rand), min(h_px, int(fy1 * h_px) + rand))
    img = img.crop(box)
    glyphen = lade_glyphen(eingabe, w_px, h_px, box) if scharf else None
    rgb, alpha = als_array(img)
    vektor = ist_vektor(eingabe) or scharf

    # ---- Farben ----
    feste = [tuple(int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) for h in farben_hex] if farben_hex else None
    label, rgb_farben = C.reduziere_farben(rgb, alpha, max_farben=max_farben, glaetten=not vektor,
                                           feste_farben=feste, px_pro_mm=PX)
    n = len(rgb_farben)
    label = C.modusfilter(label, n, 1)
    label = D.kleine_inseln_entfernen(label, n, int(0.15 * PX ** 2))

    hinweise = list(extra_hinweise or [])
    bg = None if hintergrund_sticken else C.finde_hintergrund(label)
    if bg is not None:
        hinweise.append(f"Hintergrundfarbe {'#%02X%02X%02X' % rgb_farben[bg]} wird nicht gestickt, dort bleibt der Stoff sichtbar "
                        "(auch in Buchstaben-Innenräumen). "
                        "Mit --hintergrund-sticken lässt sie sich mitsticken.")
        # nur Hintergrund, der mit dem Bildrand verbunden ist; weiße Flächen
        # im Motiv (z. B. Glanzlichter, weiße Teile) werden gestickt
        import cv2
        anz, komp = cv2.connectedComponents((label == bg).astype(np.uint8), connectivity=8)
        rand_ids = set(np.unique(np.concatenate([komp[0], komp[-1], komp[:, 0], komp[:, -1]]))) - {0}
        label[np.isin(komp, list(rand_ids))] = -1
        # Innere Flächen in Hintergrundfarbe: nur sticken, wenn sie an mehrere
        # Motivfarben grenzen (z. B. weißes Teil im Bild). Grenzen sie nur an
        # eine Farbe (Innenraum von e, o, Felder zwischen Linien), bleibt dort Stoff.
        kern = np.ones((3, 3), np.uint8)
        for k in range(1, anz):
            if k in rand_ids:
                continue
            m = (komp == k)
            ys, xs = np.nonzero(m)
            y0, y1 = max(ys.min() - 3, 0), min(ys.max() + 4, label.shape[0])
            x0, x1 = max(xs.min() - 3, 0), min(xs.max() + 4, label.shape[1])
            mm = m[y0:y1, x0:x1].astype(np.uint8)
            ring = cv2.dilate(mm, kern, iterations=2).astype(bool) & ~mm.astype(bool)
            nb = label[y0:y1, x0:x1][ring]
            nb = nb[(nb >= 0) & (nb != bg)]
            if len(nb) == 0:
                label[m] = -1
                continue
            werte, anz_w = np.unique(nb, return_counts=True)
            if (anz_w / len(nb) >= 0.12).sum() < 2:
                label[m] = -1

    sichtbar = label >= 0
    gesamt = max(int(sichtbar.sum()), 1)
    anteile = {c: float((label == c).sum()) / gesamt for c in range(n)}
    ids = [c for c in range(n) if anteile[c] > 0]

    paletten = {k: C.lade_palette(k) for k in garne}
    farben = {}
    for c in ids:
        f = C.Farbe(c, rgb_farben[c], anteile[c])
        for k, pal in paletten.items():
            f.garne[k] = C.naechstes_garn(f.rgb, pal)
        farben[c] = f

    # Kontrastfarbe: Garn, das sich kaum vom Stoff abhebt (z. B. Schwarz auf
    # schwarzer Jacke), durch Weiß bzw. Schwarz ersetzen – so wie es Profis machen
    if stofffarbe:
        st_rgb = farbe_aus_text(stofffarbe)
        for c in ids:
            for k, pal in paletten.items():
                g, d = farben[c].garne[k]
                abstand = C.delta_e(g.rgb, st_rgb)
                if abstand < 20:
                    hell = sum(st_rgb) / 3 < 128
                    ziel = (240, 240, 240) if hell else (20, 20, 20)
                    neu = C.naechstes_garn(ziel, pal)
                    farben[c].garne[k] = neu
                    if k == garne[0]:
                        hinweise.append(f"Kontrast: Garn {g.nummer} {g.name} wäre auf dem Stoff ({stofffarbe}) kaum "
                                        f"sichtbar und wurde durch {neu[0].nummer} {neu[0].name} ersetzt.")
                        log(f"Kontrast: {g.nummer} -> {neu[0].nummer}")

    # Regel: jede Garnfarbe nur EINMAL komplett sticken. Bildfarben, die auf
    # dieselbe Garnnummer fallen, werden zu einer Farbe zusammengelegt.
    nach_garn = {}
    for c in list(ids):
        nr = farben[c].garne[garne[0]][0].nummer
        if nr in nach_garn:
            haupt = nach_garn[nr]
            label[label == c] = haupt
            anteile[haupt] += anteile[c]
            farben[haupt].anteil = anteile[haupt]
            ids.remove(c)
            del farben[c]
            log(f"Farbe {rgb_farben[c]} nutzt dasselbe Garn {nr} -> zusammengelegt")
        else:
            nach_garn[nr] = c

    reihenfolge = D.bestimme_reihenfolge(rgb_farben, anteile, ids)
    log(f"{len(ids)} Stickfarben: " + ", ".join(
        f"{farben[c].hex}->{farben[c].garne[garne[0]][0].nummer}" for c in reihenfolge))

    # ---- Digitalisieren ----
    P = S.wende_an(D.Parameter(), stoff)
    if scharf:
        # Text: auch verbundene Schreibschrift als Satin quer zum Strich
        P.text_satin = True
    log(f"Stoff: {stoff.name} → Fülldichte {P.fuell_abstand} mm, Zugausgleich {P.zugausgleich_fuell}/{P.zugausgleich_satin} mm")
    if stofffarbe and sum(farbe_aus_text(stofffarbe)) / 3 < 100:
        # Dunkler Stoff: der Stoff darf zwischen den Reihen nicht durchscheinen
        # (Weiß/Orange auf Schwarz). Füllreihen dichter, Satin dichter.
        P.fuell_abstand = min(P.fuell_abstand, FUELL_ABSTAND_DUNKEL)
        P.satin_abstand = min(P.satin_abstand, SATIN_ABSTAND_DUNKEL)
        hinweise.append(f"Dunkler Stoff ({stofffarbe}): Füllreihen {P.fuell_abstand:.2f} mm und Satin "
                        f"{P.satin_abstand:.2f} mm dichter, damit der Stoff nicht durchscheint.")
    if dichte:
        P.fuell_abstand = dichte
    P.unterlage = not ohne_unterlage
    # ---- Vektorisieren: saubere Konturen als SVG, daraus wird gestickt ----
    log("Vektorisiere ...")
    rein = {c: G.maske_zu_polygonen((label == c).astype(np.uint8), PX) for c in reihenfolge}
    svg_pfad = os.path.join(ausgabe_dir, name + "_vektor.svg")
    schreibe_svg(svg_pfad, rein, {c: farben[c].hex for c in reihenfolge}, reihenfolge, name)
    log(f"Vektordatei: {svg_pfad}")
    masken = D.masken_mit_ueberlappung(label, reihenfolge, PX, P.ueberlappung)
    polys = {c: G.maske_zu_polygonen(masken[c], PX) for c in reihenfolge}
    # ---- Qualität 1: Innenräume stickbar? (sonst laufen sie zu, Fadenriss) ----
    from . import qualitaet as Q
    if not glyphen and Q.ist_strichzeichnung(polys, D.strichbreite):
        # Linienbild (z. B. Tierportrait): feine Striche als Dreifachstich auf
        # der Mittellinie in Originalbreite statt auf Satin-Mindestbreite
        # verbreitert, kräftige Konturen als Satin, enge Lichter örtlich offen
        P.bohnen_bis = 0.75
        log("Strichzeichnung erkannt: feine Striche als Dreifachstich, Konturen als Satin")
        hinweise.append("Strichzeichnung erkannt: Linien unter 0,75 mm Breite als Dreifachstich (Bohnenstich, 1,8 mm) "
                        "auf der Mittellinie, wie in der Vorlage fein; kräftige Konturen als Satinsäule.")
        polys, q_hinw, q_fehler = Q.lichter_oeffnen(polys, log=log)
        q_faktor = 1.0
        if q_fehler:
            q_faktor = 1.5
    else:
        polys, q_hinw, q_fehler, q_faktor = Q.innenraeume_pruefen(polys, D.strichbreite, log=log)
    hinweise += q_hinw
    if q_fehler and not trotzdem:
        raise QualitaetsFehler(Q.freigabe(q_fehler, q_faktor, breite_mm, hoehe_mm))
    if glyphen:
        # Schreibschrift Buchstabe für Buchstabe: jedes Wort in seine Glyphen
        # teilen (Übergänge überlappen leicht), jede Glyphe eigenes Objekt
        gpolys = [G.maske_zu_polygonen(m.astype(np.uint8), PX) for m in glyphen]
        polys = {c: D.teile_nach_glyphen(polys[c], gpolys) for c in reihenfolge}
        log(f"Text Buchstabe für Buchstabe: {len(gpolys)} Glyphen")
    log("Digitalisiere ...")
    bloecke = D.digitalisiere(polys, reihenfolge, P, fuellwinkel)
    bloecke = [b for b in bloecke if b.objekte]
    # ---- Formprüfung: jedes Objekt (Buchstabe, Fläche) gegen die Vektorvorlage ----
    n_ok = sum(1 for e in D.pruef_log if e[0] == "ok")
    ersetzt = [e for e in D.pruef_log if e[0] == "ersetzt"]
    warn = [e for e in D.pruef_log if e[0] == "warnung"]
    geflickt = [e for e in D.pruef_log if e[0] in ("geflickt", "netz")]
    log(f"Formprüfung: {n_ok} ok, {len(geflickt)} nachgebessert (Flicken/Satin-Netz), "
        f"{len(ersetzt)} mit sicherer Stichart neu erzeugt, {len(warn)} Warnungen")
    hinweise.append(f"Formprüfung gegen die Vektorvorlage: {len(D.pruef_log)} Objekte geprüft, "
                    f"{len(geflickt)} an Spitzen/Haken nachgebessert (Satin-Flicken bzw. Satin entlang aller Äste), "
                    f"{len(ersetzt)} automatisch mit Füllstich neu erzeugt, {len(warn)} Warnungen.")
    for e in warn:
        hinweise.append(f"Warnung Form bei x={e[1][0]:.0f}–{e[1][2]:.0f} mm, y={e[1][1]:.0f}–{e[1][3]:.0f} mm: "
                        f"{e[3][0] * 100:.1f} % nicht gedeckt, größte Lücke {e[3][1]:.2f} mm². Bitte prüfen.")
    D.pruef_log.clear()
    if D.weggelassen:
        hinweise.append(f"{len(D.weggelassen)} Kleinstdetail(s) unter 4,5 mm mit Linien unter 0,45 mm "
                        "(z. B. ®-Zeichen) wurden weggelassen, weil sie nicht sauber stickbar sind.")
        D.weggelassen.clear()

    threads = {}
    for c in reihenfolge:
        g, _ = farben[c].garne[garne[0]]
        t = pe.EmbThread()
        t.set_color(*g.rgb)
        t.description = g.name
        t.catalog_number = g.nummer
        t.brand = g.hersteller
        threads[c] = t
    # Kontrolle der Farbregel: jede Farbe genau ein Block, kein Zurückwechseln
    folge = [b.farbe_index for b in bloecke]
    assert len(folge) == len(set(folge)), "Farbe kommt mehrfach vor"
    pat, st = baue_muster(bloecke, threads, P)
    from .export import nester_begrenzen
    entfernt = nester_begrenzen(pat, GRENZE_NEST, max_stich=min(P.satin_max, 4.0))
    if entfernt:
        st.stiche -= entfernt
        je, n_ = [], 0
        for _, _, c in pat.stitches:
            c &= pe.COMMAND_MASK
            if c == pe.COLOR_CHANGE:
                je.append(n_); n_ = 0
            elif c == pe.STITCH:
                n_ += 1
        je.append(n_)
        if len(je) == len(st.stiche_je_block):
            st.stiche_je_block = je
        log(f"Nest-Sicherung: {entfernt} Einstiche an Übergängen weggelassen (Grenze {GRENZE_NEST} je 1 mm Ø)")

    # ---- Qualität 2: Einstichnester nach der Sicherung ----
    from .export import nester_pruefung
    n_nest = nester_pruefung(pat)
    n_nest = n_nest[0] if isinstance(n_nest, tuple) else n_nest
    if n_nest > Q.GRENZE_NEST and not trotzdem:
        raise QualitaetsFehler(Q.freigabe([f"Einstichnest mit {n_nest} Einstichen auf 1 mm (höchstens {Q.GRENZE_NEST})."],
                                          1.0, breite_mm, hoehe_mm))

    dst_pfad = os.path.join(ausgabe_dir, name + ".dst")
    schreibe_dst(pat, dst_pfad, name.upper())
    log(f"DST geschrieben: {dst_pfad} ({st.stiche} Stiche, {st.farbwechsel} Farbwechsel, {st.fadenschnitte} Schnitte)")
    # Sichtkontrolle (Präzisionsvorgabe): Vorlage rot, Stiche schwarz
    from .export import abgleich_bild
    abgleich_bild(os.path.join(ausgabe_dir, name + "_abgleich_vorlage.png"), rein, pat, st.mitte)
    log("Abgleichbild: " + name + "_abgleich_vorlage.png (Vorlage rot, Stiche schwarz)")
    # Fadensimulation auf der Stofffarbe (Deckung prüfen, z. B. Weiß auf Schwarz)
    from .export import fadensimulation
    stoff_rgb = farbe_aus_text(stofffarbe) if stofffarbe else (245, 245, 245)
    sim_name = name + "_fadensimulation" + (f"_{stofffarbe}" if stofffarbe else "") + ".png"
    fadensimulation(os.path.join(ausgabe_dir, sim_name), pat, stoff_rgb)
    log("Fadensimulation: " + sim_name)

    if bernina_exp:
        # Zusätzlich EXP + INF: EXP ist das Maschinenformat von BERNINA,
        # die INF-Datei trägt die Garnfarben (DST kann das nicht)
        exp_pfad = os.path.join(ausgabe_dir, name + ".exp")
        pe.write_exp(pat, exp_pfad)
        pe.write(pat, os.path.join(ausgabe_dir, name + ".inf"))
        log(f"BERNINA-Export: {exp_pfad} + .inf (Farben)")

    # Kontrolle: DST wieder einlesen
    pruef = pe.read_dst(dst_pfad)
    n_st = sum(1 for s in pruef.stitches if (s[2] & pe.COMMAND_MASK) == pe.STITCH)
    log(f"Kontrolle: DST enthält {n_st} Stiche, {pruef.count_color_changes()} Farbwechsel.")

    # ---- Vorschau, Vorlage, Farbfolge ----
    bg_rgb = farbe_aus_text(stofffarbe) if stofffarbe else (255, 255, 255)
    vorschau = rendere(pat, px_pro_mm=8, hintergrund=bg_rgb)
    vorschau.save(os.path.join(ausgabe_dir, name + "_vorschau.png"))
    schritte = [rendere(pat, px_pro_mm=4, bis_block=i, hintergrund=bg_rgb) for i in range(len(bloecke))]
    original = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img).convert("RGB")

    bloecke_idx = [b.farbe_index for b in bloecke]
    with open(os.path.join(ausgabe_dir, name + "_farbfolge.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Nr", "Bildfarbe"] + [f"{C.PALETTEN_NAME[k]} Nr" for k in garne]
                   + [f"{C.PALETTEN_NAME[k]} Name" for k in garne] + ["Stiche"])
        for i, c in enumerate(bloecke_idx):
            fa = farben[c]
            w.writerow([i + 1, fa.hex] + [fa.garne[k][0].nummer for k in garne]
                       + [fa.garne[k][0].name for k in garne] + [st.stiche_je_block[i]])

    if not vektor:
        hinweise.append("Vorlage war ein Rasterbild: Feine Details und Farbverläufe werden zu Flächen. "
                        "Für beste Qualität eine Vektordatei (SVG/PDF/AI) verwenden.")
    max_d, anteil = dichte_pruefung(pat)
    st.max_einstiche = max_d
    log(f"Dichteprüfung: max. {max_d:.0f} Einstiche/mm², {anteil * 100:.1f} % der Fläche über {GRENZE_EINSTICHE}")
    nest = nester_pruefung(pat)
    st.max_nest = nest
    log(f"Einstichnester: max. {nest} Einstiche im Umkreis 0,5 mm (Ziel höchstens {GRENZE_NEST}), "
        f"{D.ausgeduennt[0]} Einstiche in Häufungen entfernt")
    if nest > GRENZE_NEST:
        hinweise.append(f"Achtung Einstichnest: bis {nest} Einstiche auf 1 mm Durchmesser (Ziel höchstens {GRENZE_NEST}). "
                        "Dort reißt der Faden am ehesten: langsam sticken, Probestick machen.")
    else:
        hinweise.append(f"Einstichnester geprüft: höchstens {nest} Einstiche auf 1 mm Durchmesser; "
                        f"{D.ausgeduennt[0]} Einstiche an Kreuzungen/Innenkurven ausgedünnt (Schutz gegen Fadenriss).")
    D.ausgeduennt[0] = 0
    if anteil > 0.01:
        hinweise.append(f"Dichte: An {anteil * 100:.1f} % der Fläche mehr als {GRENZE_EINSTICHE} Einstiche/mm² "
                        "(z. B. Kreuzungen, Überlappungen). Beim Probestick auf Fadenriss achten.")
    else:
        hinweise.append(f"Dichte geprüft: höchstens {max_d:.0f} Einstiche/mm², keine kritischen Stellen.")
    hinweise.append(f"Farbfolge: jede Garnfarbe wird nur einmal komplett gestickt ({len(bloecke)} Farben, "
                    f"{st.farbwechsel} Farbwechsel, kein Zurückwechseln).")
    if st.stiche > 60000:
        hinweise.append("Sehr hohe Stichzahl: Motiv verkleinern oder Farben reduzieren prüfen.")
    hinweise.append(f"Stoff: {stoff.name}. Vlies: {stoff.vlies}. Abdeckfolie oben: {stoff.topping}. Nadel: {stoff.nadel}.")
    hinweise.append("Vor der Serie einen Probestick auf dem Originalstoff machen.")

    erstelle_vorlage(os.path.join(ausgabe_dir, name + "_stickvorlage.pdf"), name, os.path.basename(dst_pfad),
                     st, farben, bloecke_idx, vorschau, original, schritte,
                     list(garne),
                     P, hinweise, stoff)
    log(f"Fertig: {ausgabe_dir}")
    return ausgabe_dir, st


def main(argv=None):
    ap = argparse.ArgumentParser(prog="stickdatei",
                                 description="Bild (JPG/PNG/PDF/SVG/AI/EPS) in DST-Stickdatei mit Stickvorlage umwandeln.")
    ap.add_argument("eingabe", nargs="*", help="Bilddatei(en)")
    ap.add_argument("--text", help="Text sticken statt Bild (Zeilenumbruch mit \\n)")
    ap.add_argument("--schrift", default=None, help="Schrift für --text (Name oder Nummer aus dem Schriftmuster)")
    ap.add_argument("--textfarbe", default="1800", help="Textfarbe: Madeira-Nummer (z. B. 1901) oder #RRGGBB")
    ap.add_argument("--schriften", nargs="?", const="", default=None,
                    help="Schriftmuster mit diesem Text erzeugen (PNG + PDF) und beenden")
    ap.add_argument("-b", "--breite", type=float, help="Endbreite des Motivs in mm (Höhe folgt proportional)")
    ap.add_argument("--hoehe", type=float, help="Endhöhe in mm (Breite folgt proportional). "
                    "Mit --breite zusammen: Motiv passt proportional in diesen Rahmen. "
                    "Ohne Angabe fragt das Programm für jede Datei nach.")
    ap.add_argument("-f", "--farben", type=int, default=12, help="maximale Anzahl Farben (Standard 12)")
    ap.add_argument("--feste-farben", help="Farben vorgeben, z. B. '#FF0000,#000000'")
    ap.add_argument("-o", "--ausgabe", help="Ausgabeordner")
    ap.add_argument("--stoff", help="Stoffart: " + ", ".join(S.STOFFE) + ". Ohne Angabe wird gefragt.")
    ap.add_argument("--garn", default="madeira", help="Garnsysteme: madeira (Standard), zusätzlich isacord möglich: madeira,isacord")
    ap.add_argument("--hintergrund-sticken", action="store_true", help="Hintergrundfarbe mitsticken")
    ap.add_argument("--fuellwinkel", type=float, help="fester Winkel für Füllstich in Grad")
    ap.add_argument("--dichte", type=float, help="Reihenabstand Füllstich in mm (Standard 0.42)")
    ap.add_argument("--ohne-unterlage", action="store_true")
    ap.add_argument("--stofffarbe", help="Farbe des Stoffs (z. B. schwarz, anthrazit, weiss oder #303030). "
                    "Zu ähnliche Garne werden durch eine Kontrastfarbe ersetzt.")
    ap.add_argument("--trotzdem", action="store_true",
                    help="Datei auch ausgeben, wenn die Qualitätsprüfung nicht bestanden ist (nicht empfohlen)")
    ap.add_argument("--bernina-exp", action="store_true", default=True, help="EXP + INF für BERNINA-Maschinen schreiben (Standard)")
    ap.add_argument("--ohne-exp", dest="bernina_exp", action="store_false", help="keine EXP/INF-Dateien schreiben")
    ap.add_argument("--seite", type=int, default=1, help="PDF-Seite (ab 1)")
    a = ap.parse_args(argv)
    if not a.eingabe and not a.text and a.schriften is None:
        ap.error("Bitte eine Bilddatei, --text oder --schriften angeben.")
    if a.text and not a.schrift:
        ap.error("Bitte mit --schrift eine Schrift wählen (Übersicht: stickdatei --schriften \"Ihr Text\").")
    garne = tuple(g.strip().lower() for g in a.garn.split(",") if g.strip())
    if a.schriften is not None:
        from .text import schriftmuster
        ziel = a.ausgabe or "."
        os.makedirs(ziel, exist_ok=True)
        png = schriftmuster(a.schriften or "Beispieltext", os.path.join(ziel, "schriftmuster.png"),
                            os.path.join(ziel, "schriftmuster.pdf"))
        print(f"Schriftmuster: {png}")
        return
    stoff = None
    if a.stoff:
        stoff = S.finde_stoff(a.stoff)
    elif sys.stdin and sys.stdin.isatty():
        print("Auf welchem Stoff wird gestickt?\n" + S.stoff_liste_text())
        while stoff is None:
            try:
                stoff = S.finde_stoff(input("Nummer oder Name: "))
            except ValueError as ex:
                print(ex)
        print(f"→ {stoff.name}")
    if a.text:
        e = text_zu_bild(a.text, a.schrift, a.textfarbe, a.ausgabe)
        a.eingabe = [e]
        a._text_hinweise = text_hinweise(a.text, a.schrift, a.breite, a.hoehe, e, stoff, print)
    for e in a.eingabe:
        try:
            breite, hoehe = a.breite, a.hoehe
            if not breite and not hoehe:
                if not sys.stdin or not sys.stdin.isatty():
                    raise ValueError("Endgröße fehlt: bitte --breite oder --hoehe angeben.")
                _, _, mr = motiv_masse(e, a.hintergrund_sticken, a.seite - 1)
                breite, hoehe = frage_groesse(e, mr)
                hoehe = None
            konvertiere(e, a.ausgabe if len(a.eingabe) == 1 else None, breite, hoehe, a.farben, garne,
                        a.hintergrund_sticken, a.fuellwinkel, a.dichte, a.ohne_unterlage,
                        a.feste_farben.split(",") if a.feste_farben else None, a.seite - 1, stoff=stoff, bernina_exp=a.bernina_exp,
                        stofffarbe=a.stofffarbe, scharf=bool(a.text),
                        extra_hinweise=getattr(a, "_text_hinweise", None), trotzdem=a.trotzdem)
        except Exception as ex:  # noqa: BLE001
            print(f"FEHLER bei {e}: {ex}", file=sys.stderr)
            if len(a.eingabe) == 1:
                sys.exit(1)


if __name__ == "__main__":
    main()
