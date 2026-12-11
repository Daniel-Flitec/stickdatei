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
        arbeit = cv2.bilateralFilter(arbeit, 9, 40, 9)
        arbeit = cv2.pyrMeanShiftFiltering(arbeit, 6, 18)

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

    def zuordnen(z):
        # Nächstes Zentrum in Lab (euklidisch reicht für die Zuordnung)
        d = ((pix[:, None, :] - z[None, :, :]) ** 2).sum(-1)
        return d.argmin(1)

    lab_z = zentren.copy()
    if not feste_farben:
        while True:
            lbl = zuordnen(lab_z)
            anteile = np.bincount(lbl, minlength=len(lab_z)) / len(pix)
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
                lab_z[c] = np.median(pix[m], axis=0)

    lbl = zuordnen(lab_z)
    label_bild = np.full((h, w), -1, np.int32)
    label_bild[sichtbar] = lbl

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
    rand = rand[rand >= 0]
    if len(rand) == 0:
        return None
    werte, anz = np.unique(rand, return_counts=True)
    i = anz.argmax()
    if anz[i] / len(rand) >= 0.6:
        return int(werte[i])
    return None
