"""Farbreduktion, Hintergrunderkennung und Garnzuordnung."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, lab2rgb, rgb2lab

PALETTEN_DIR = os.path.join(os.path.dirname(__file__), "palettes")
PALETTEN = {
    "madeira": "InkStitch_Madeira_Polyneon.gpl",
    "isacord": "InkStitch_Isacord_Polyester.gpl",
}
PALETTEN_NAME = {"madeira": "Madeira Polyneon", "isacord": "Isacord Polyester"}


@dataclass
class Garn:
    hersteller: str
    nummer: str
    name: str
    rgb: tuple[int, int, int]

    @property
    def hex(self) -> str:
        return "#%02X%02X%02X" % self.rgb


@dataclass
class Farbe:
    index: int
    rgb: tuple[int, int, int]
    anteil: float  # Flächenanteil am Motiv (0..1)
    garne: dict[str, tuple[Garn, float]] = field(default_factory=dict)  # palette -> (garn, deltaE)

    @property
    def hex(self) -> str:
        return "#%02X%02X%02X" % self.rgb


def lade_palette(key: str) -> list[Garn]:
    pfad = os.path.join(PALETTEN_DIR, PALETTEN[key])
    garne = []
    with open(pfad, encoding="utf-8") as f:
        for zeile in f:
            z = zeile.strip()
            if not z or z.startswith("#") or z.startswith("GIMP") or ":" in z.split()[0]:
                continue
            teile = z.split()
            try:
                r, g, b = int(teile[0]), int(teile[1]), int(teile[2])
            except (ValueError, IndexError):
                continue
            nummer = teile[-1]
            name = " ".join(teile[3:-1])
            garne.append(Garn(PALETTEN_NAME[key], nummer, name, (r, g, b)))
    return garne


def _lab(rgb_arr: np.ndarray) -> np.ndarray:
    return rgb2lab(rgb_arr.reshape(-1, 1, 3).astype(np.float64) / 255.0).reshape(-1, 3)


def naechstes_garn(rgb: tuple[int, int, int], palette: list[Garn]) -> tuple[Garn, float]:
    pal_lab = _lab(np.array([g.rgb for g in palette]))
    ziel = _lab(np.array([rgb]))
    d = deltaE_ciede2000(np.repeat(ziel, len(palette), axis=0), pal_lab)
    i = int(np.argmin(d))
    return palette[i], float(d[i])


def reduziere_farben(
    rgb: np.ndarray,
    alpha: np.ndarray,
    max_farben: int = 12,
    min_anteil: float = 0.002,
    merge_delta: float = 9.0,
    glaetten: bool = True,
    feste_farben: list[tuple[int, int, int]] | None = None,
    px_pro_mm: float = 10.0,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Reduziert das Bild auf wenige Flächenfarben.

    Rückgabe: Label-Bild (H x W, -1 = transparent) und Liste der RGB-Farben.
    """
    h, w = alpha.shape
    sichtbar = alpha >= 128
    arbeit = rgb.copy()
    if glaetten:
        # Kantenerhaltend glätten: entfernt JPEG-Artefakte und Rauschen,
        # Konturen bleiben scharf.
        # Radius in Pixeln klein halten (~0,15 mm), damit feine Linien bleiben
        r = max(2, int(round(0.15 * px_pro_mm)))
        arbeit = cv2.bilateralFilter(arbeit, 2 * r + 1, 40, r)
        arbeit = cv2.pyrMeanShiftFiltering(arbeit, r, 18)

    lab = _lab(arbeit.reshape(-1, 3)).reshape(h, w, 3).astype(np.float32)
    pix = lab[sichtbar]
    if len(pix) == 0:
        raise ValueError("Bild ist komplett transparent.")

    if feste_farben:
        zentren = _lab(np.array(feste_farben)).astype(np.float32)
    else:
        rng = np.random.default_rng(0)
        stichprobe = pix if len(pix) <= 250_000 else pix[rng.choice(len(pix), 250_000, replace=False)]
        k = min(max(max_farben + 6, 8), 24)
        k = min(k, len(np.unique(stichprobe.round(0), axis=0)))
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.2)
        cv2.setRNGSeed(0)
        _, _, zentren = cv2.kmeans(stichprobe, max(k, 1), None, crit, 4, cv2.KMEANS_PP_CENTERS)

    rng = np.random.default_rng(1)
    probe = pix if len(pix) <= 300_000 else pix[rng.choice(len(pix), 300_000, replace=False)]

    def zuordnen(z, werte=None):
        # Nächstes Zentrum in Lab (euklidisch reicht), blockweise wegen Speicher
        werte = probe if werte is None else werte
        out = np.empty(len(werte), np.int32)
        for i in range(0, len(werte), 200_000):
            blk = werte[i:i + 200_000]
            out[i:i + 200_000] = ((blk[:, None, :] - z[None, :, :]) ** 2).sum(-1).argmin(1)
        return out

    lab_z = zentren.copy()
    if not feste_farben:
        while True:
            lbl = zuordnen(lab_z)
            anteile = np.bincount(lbl, minlength=len(lab_z)) / len(probe)
            # Kleine Cluster (meist Kantenpixel / Antialiasing) entfernen
            klein = np.where(anteile < min_anteil)[0]
            if len(lab_z) > 1 and len(klein):
                lab_z = np.delete(lab_z, klein[np.argmin(anteile[klein])], axis=0)
                continue
            # Sehr ähnliche Farben zusammenlegen
            if len(lab_z) > 1:
                n = len(lab_z)
                a = np.repeat(lab_z, n, axis=0).astype(np.float64)
                b = np.tile(lab_z, (n, 1)).astype(np.float64)
                d = deltaE_ciede2000(a, b).reshape(n, n)
                np.fill_diagonal(d, 1e9)
                i, j = np.unravel_index(d.argmin(), d.shape)
                if d[i, j] < merge_delta or n > max_farben:
                    wi, wj = anteile[i], anteile[j]
                    lab_z[i] = (lab_z[i] * wi + lab_z[j] * wj) / max(wi + wj, 1e-9)
                    lab_z = np.delete(lab_z, j, axis=0)
                    continue
            break
        # Zentren auf echte Pixelmittel nachziehen (Farbtreue)
        lbl = zuordnen(lab_z)
        for c in range(len(lab_z)):
            m = lbl == c
            if m.any():
                lab_z[c] = np.median(probe[m], axis=0)

    lbl = zuordnen(lab_z, pix)
    label_bild = np.full((h, w), -1, np.int32)
    label_bild[sichtbar] = lbl
    if not feste_farben:
        label_bild = _zwischenfarben_entfernen(label_bild, lab, lab_z, px_pro_mm)

    # Farbwerte aus dem Originalbild (nicht dem geglätteten) als Median
    farben = []
    for c in range(len(lab_z)):
        m = label_bild == c
        if m.any():
            farben.append(tuple(int(v) for v in np.median(rgb[m], axis=0)))
        else:
            farben.append(tuple(int(v) for v in (lab2rgb(lab_z[c].reshape(1, 1, 3).astype(np.float64)).reshape(3) * 255)))
    return label_bild, farben


def modusfilter(label_bild: np.ndarray, n_farben: int, radius_px: int) -> np.ndarray:
    """Entfernt Pixelrauschen an Farbgrenzen (Mehrheitsentscheid im Fenster)."""
    if radius_px < 1:
        return label_bild
    k = 2 * radius_px + 1
    stapel = []
    for c in range(-1, n_farben):
        m = (label_bild == c).astype(np.float32)
        stapel.append(cv2.boxFilter(m, -1, (k, k), normalize=False))
    stapel = np.stack(stapel, 0)
    return (stapel.argmax(0) - 1).astype(np.int32)


def finde_hintergrund(label_bild: np.ndarray) -> int | None:
    """Label der Hintergrundfarbe (dominiert den Rand), sonst None."""
    rand = np.concatenate([label_bild[0], label_bild[-1], label_bild[:, 0], label_bild[:, -1]])
    sichtbar = rand >= 0
    if sichtbar.mean() < 0.5:
        return None  # Rand überwiegend transparent: es gibt keinen Farbhintergrund
    rand = rand[sichtbar]
    werte, anz = np.unique(rand, return_counts=True)
    i = anz.argmax()
    if anz[i] / len(rand) >= 0.6:
        return int(werte[i])
    return None


def _zwischenfarben_entfernen(label_bild, lab, lab_z, px_pro_mm):
    """Kantenfarben (Antialiasing, z. B. Grau zwischen Schwarz und Weiß)
    erkennen und den Pixel der näheren Nachbarfarbe zuschlagen.
    Merkmal: Farbe liegt zwischen zwei anderen und bildet nur schmale Säume."""
    n = len(lab_z)
    if n < 3:
        return label_bild
    z = lab_z.astype(np.float64)
    dist = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1))
    k = max(1, int(round(0.12 * px_pro_mm)))
    kern = np.ones((3, 3), np.uint8)
    out = label_bild.copy()
    for c in range(n):
        m = (label_bild == c).astype(np.uint8)
        anz = int(m.sum())
        if anz == 0:
            continue
        kern_rest = cv2.erode(m, kern, iterations=k).sum() / anz
        if kern_rest > 0.25:
            continue  # echte Fläche, kein Saum
        # liegt c zwischen zwei anderen Farben?
        bestes = None
        for a in range(n):
            for b in range(a + 1, n):
                if c in (a, b):
                    continue
                umweg = dist[a, c] + dist[c, b]
                if umweg <= dist[a, b] * 1.15 and (bestes is None or umweg / dist[a, b] < bestes[0]):
                    bestes = (umweg / dist[a, b], a, b)
        if bestes is None:
            continue
        _, a, b = bestes
        pix = m.astype(bool)
        da = ((lab[pix] - z[a]) ** 2).sum(-1)
        db = ((lab[pix] - z[b]) ** 2).sum(-1)
        out[pix] = np.where(da <= db, a, b)
    return out


def delta_e(rgb1, rgb2) -> float:
    a = _lab(np.array([rgb1])); b = _lab(np.array([rgb2]))
    return float(deltaE_ciede2000(a, b)[0])
