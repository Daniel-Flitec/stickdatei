"""Saubere Vektordatei (SVG) aus den erkannten Farbflächen schreiben."""
from __future__ import annotations

from shapely.geometry import Polygon


def _ring_pfad(coords) -> str:
    pts = list(coords)
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    return "M" + " L".join(f"{x:.3f},{y:.3f}" for x, y in pts) + " Z"


def schreibe_svg(pfad: str, polys_je_farbe: dict, farben_hex: dict, reihenfolge: list,
                 titel: str = "Motiv") -> tuple[float, float]:
    """Schreibt eine SVG in Millimetern. Jede Garnfarbe ist eine eigene Ebene
    (Gruppe) in Stickreihenfolge. Rückgabe: Breite, Höhe in mm."""
    alle = [p for c in reihenfolge for p in polys_je_farbe.get(c, [])]
    if not alle:
        raise ValueError("Keine Flächen zum Vektorisieren.")
    minx = min(p.bounds[0] for p in alle); miny = min(p.bounds[1] for p in alle)
    maxx = max(p.bounds[2] for p in alle); maxy = max(p.bounds[3] for p in alle)
    w, h = maxx - minx, maxy - miny
    teile = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.2f}mm" height="{h:.2f}mm" '
        f'viewBox="{minx:.3f} {miny:.3f} {w:.3f} {h:.3f}">',
        f"  <title>{titel}</title>",
    ]
    for n, c in enumerate(reihenfolge):
        polys = polys_je_farbe.get(c, [])
        if not polys:
            continue
        teile.append(f'  <g id="farbe_{n + 1}" fill="{farben_hex[c]}" fill-rule="evenodd">')
        for p in polys:
            if not isinstance(p, Polygon) or p.is_empty:
                continue
            d = _ring_pfad(p.exterior.coords) + " " + " ".join(_ring_pfad(r.coords) for r in p.interiors)
            teile.append(f'    <path d="{d.strip()}"/>')
        teile.append("  </g>")
    teile.append("</svg>")
    with open(pfad, "w", encoding="utf-8") as f:
        f.write("\n".join(teile))
    return w, h
