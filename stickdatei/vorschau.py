"""Realistische Stichvorschau (PNG) aus den fertigen Stichen."""
from __future__ import annotations

import cv2
import numpy as np
import pyembroidery as pe
from PIL import Image


def _stichzuege(pat):
    """Liefert je Farbblock die Liste der Stichpunkte (0,1 mm), getrennt an Sprüngen."""
    bloecke = []
    aktuell = []
    zug = []
    for x, y, cmd in pat.stitches:
        c = cmd & pe.COMMAND_MASK
        if c == pe.STITCH:
            zug.append((x, y))
        elif c in (pe.JUMP, pe.TRIM):
            if len(zug) > 1:
                aktuell.append(zug)
            zug = [(x, y)] if c == pe.JUMP else []
        elif c in (pe.COLOR_CHANGE, pe.END, pe.STOP):
            if len(zug) > 1:
                aktuell.append(zug)
            zug = []
            if c == pe.COLOR_CHANGE or aktuell:
                bloecke.append(aktuell)
                aktuell = []
    if len(zug) > 1:
        aktuell.append(zug)
    if aktuell:
        bloecke.append(aktuell)
    return bloecke


def rendere(pat, px_pro_mm=8.0, bis_block=None, hintergrund=(255, 255, 255), rand_mm=4,
            nur_block=None):
    xs = [s[0] for s in pat.stitches]; ys = [s[1] for s in pat.stitches]
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    s = px_pro_mm / 10.0
    rand = rand_mm * px_pro_mm
    w = int((maxx - minx) * s + 2 * rand); h = int((maxy - miny) * s + 2 * rand)
    ss = 3  # Supersampling
    img = np.full((h * ss, w * ss, 3), hintergrund, np.uint8)
    faden = max(1, int(round(0.38 * px_pro_mm * ss)))
    kern = max(1, int(round(faden * 0.45)))
    bloecke = _stichzuege(pat)
    for bi, zuege in enumerate(bloecke):
        if bis_block is not None and bi > bis_block:
            break
        if nur_block is not None and bi != nur_block:
            continue
        t = pat.threadlist[bi] if bi < len(pat.threadlist) else pat.threadlist[-1]
        r, g, b = (t.color >> 16) & 255, (t.color >> 8) & 255, t.color & 255
        dunkel = (int(r * 0.62), int(g * 0.62), int(b * 0.62))
        hell = tuple(min(255, int(v * 1.0 + (255 - v) * 0.28)) for v in (r, g, b))
        for zug in zuege:
            pts = np.array([((x - minx) * s * ss + rand * ss, (y - miny) * s * ss + rand * ss)
                            for x, y in zug], np.int32)
            for p, q in zip(pts, pts[1:]):
                cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), dunkel, faden, cv2.LINE_AA)
                cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), (r, g, b), max(1, faden - 2), cv2.LINE_AA)
                cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), hell, kern, cv2.LINE_AA)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return Image.fromarray(img)
