"""Stoffprofile: Dichte, Zugausgleich, Unterlage, Stichlänge und Vlies je Stoffart.

Richtwerte aus der Praxis. Vor der Serie immer einen Probestick machen.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Stoff:
    key: str
    name: str
    beispiele: str
    fuell_abstand: float
    satin_abstand: float
    zug_fuell: float
    zug_satin: float
    stichlaenge: float
    unterlage_abstand: float   # Gitterunterlage bei Flächen
    gitter: bool               # Gitterunterlage verwenden
    vlies: str
    topping: str
    nadel: str
    min_satin: float = 1.0     # Mindestbreite für schmale Satinsäulen (kleine Schrift, Linien)
    min_klein_mm: float = 6.2  # Mindesthöhe Kleinbuchstaben (x-Höhe) bei Groß-/Kleinschrift
    # Richtwerte (Ignition Drawing, Small Lettering Guide): Twill/Polo 6,2 mm,
    # schwere Maschenware/Fleece 6,4 mm mit Folie, sonst 7,6 mm


STOFFE = {s.key: s for s in [
    Stoff("baumwolle", "Baumwolle, gewebt", "Hemd, Bluse, Kissenbezug, Schürze, Baumwolltasche",
          0.42, 0.40, 0.18, 0.20, 3.5, 2.0, True,
          "Reißvlies (Tearaway), mittel", "nicht nötig", "75/11, Rundspitze"),
    Stoff("jersey", "Baumwoll-Jersey (Maschenware)", "T-Shirt, Body, dünne Shirts",
          0.45, 0.42, 0.25, 0.30, 3.0, 1.8, True,
          "Schneidvlies (Cutaway) 2,5 oz, ggf. aufbügelbar", "wasserlösliche Folie bei feiner Schrift",
          "75/11, Kugelspitze", 1.1),
    Stoff("pique", "Piqué", "Poloshirt",
          0.42, 0.40, 0.25, 0.30, 3.0, 1.8, True,
          "Schneidvlies (Cutaway) 2,5 oz", "wasserlösliche Folie empfohlen", "75/11, Kugelspitze", 1.1),
    Stoff("sweat", "Sweat / Hoodie", "Sweatshirt, Kapuzenpulli",
          0.42, 0.40, 0.25, 0.30, 3.0, 1.6, True,
          "Schneidvlies (Cutaway) 2,5–3 oz", "wasserlösliche Folie empfohlen", "75/11, Kugelspitze", 1.1, 6.4),
    Stoff("strick", "Strick / Strickfleece", "Strickjacke, Strickfleece-Jacke, Pullover",
          0.42, 0.40, 0.28, 0.32, 3.0, 1.5, True,
          "Schneidvlies (Cutaway) 2,5–3 oz", "wasserlösliche Folie unbedingt, sonst sinkt kleine Schrift in die Maschen",
          "75/11, Kugelspitze", 1.2, 7.6),
    Stoff("fleece", "Fleece / Frottee (Flor)", "Fleecejacke, Handtuch, Bademantel",
          0.40, 0.38, 0.25, 0.30, 3.0, 1.5, True,
          "Schneidvlies (Fleece), Reißvlies (Frottee)", "wasserlösliche Folie unbedingt", "75/11 oder 80/12", 1.2, 7.6),
    Stoff("twill", "Twill / Canvas / Denim", "Caps, Arbeitskleidung, Jeans, Taschen",
          0.40, 0.38, 0.15, 0.20, 3.5, 2.2, True,
          "Reißvlies (Tearaway), fest", "nicht nötig", "80/12, Rundspitze"),
    Stoff("softshell", "Softshell / Funktionsstoff", "Softshelljacke, Sportbekleidung, Nylon",
          0.46, 0.42, 0.20, 0.25, 3.0, 2.2, True,
          "dünnes Schneidvlies (No-Show-Mesh)", "nicht nötig", "70/10, Kugelspitze"),
    Stoff("leder", "Leder / Kunstleder", "Lederpatch, Tasche, Kunstleder",
          0.50, 0.45, 0.15, 0.15, 4.0, 3.0, False,
          "Reißvlies (Tearaway)", "nicht nötig", "75/11, Lederspitze; Rahmen nicht zu stramm"),
]}


def stoff_liste_text() -> str:
    return "\n".join(f"  {i + 1}. {s.name} ({s.beispiele})" for i, s in enumerate(STOFFE.values()))


def finde_stoff(eingabe: str) -> Stoff:
    e = eingabe.strip().lower()
    keys = list(STOFFE)
    if e.isdigit() and 1 <= int(e) <= len(keys):
        return STOFFE[keys[int(e) - 1]]
    for s in STOFFE.values():
        if e == s.key or e in s.name.lower() or e in s.beispiele.lower():
            return s
    raise ValueError(f"Unbekannte Stoffart '{eingabe}'. Möglich: {', '.join(keys)}")


def wende_an(P, stoff: Stoff):
    P.fuell_abstand = stoff.fuell_abstand
    P.satin_abstand = stoff.satin_abstand
    P.zugausgleich_fuell = stoff.zug_fuell
    P.zugausgleich_satin = stoff.zug_satin
    P.fuell_stichlaenge = stoff.stichlaenge
    P.unterlage_abstand = stoff.unterlage_abstand
    P.gitter_unterlage = stoff.gitter
    P.min_satin = stoff.min_satin
    # Maschenware (Flor, gibt nach): Schrift-Satin dichter und mit mehr
    # Zugausgleich, sonst sinkt sie ein und die Kanten wirken ausgefranst
    # (Probestick 3 auf Sweat: „nicht dicht genug“)
    P.maschenware = stoff.key in MASCHENWARE
    if P.maschenware:
        # Lange Satinstiche liegen auf Maschenware lose auf, ziehen Fäden und
        # bleiben hängen (T-Shirt beim Tragen/Waschen): Satin nur bis 4 mm,
        # breitere Flächen als Füllstich (Tatami)
        P.satin_max = min(P.satin_max, SATIN_MAX_MASCHE)
        P.satin_kurve_max = min(P.satin_kurve_max, SATIN_MAX_MASCHE)
    return P


SATIN_MAX_MASCHE = 4.0


MASCHENWARE = {"jersey", "pique", "sweat", "strick", "fleece"}
