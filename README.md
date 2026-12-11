# Stickdatei – Bild zu DST

Wandelt **JPG, PNG, BMP, TIFF, PDF, SVG, AI** (PDF-kompatibel) und **EPS** (mit Ghostscript) in eine fertige
**DST-Stickdatei (Tajima)** um. Zu jeder Datei entsteht zusätzlich:

| Datei | Inhalt |
|---|---|
| `NAME.dst` | Stickdatei für die Maschine, Nullpunkt in der Motivmitte |
| `NAME_stickvorlage.pdf` | Produktionsblatt: Stichvorschau, Maße, Stichzahl, Farbwechsel, Fadenschnitte, Laufzeit, Farbfolge mit Madeira- und Isacord-Nummern, Ablauf Schritt für Schritt, Vergleich Vorlage/Ergebnis |
| `NAME_vorschau.png` | Realistische Stichvorschau |
| `NAME_farbfolge.csv` | Farbfolge zum Einlesen in Excel |

## Installation (Windows)

1. Python 3.11 oder neuer von python.org installieren (Haken bei „Add Python to PATH“ setzen).
2. `installieren.bat` doppelklicken.
3. `stickdatei.bat` doppelklicken öffnet die Oberfläche. Bilder auf `stickdatei.bat` ziehen wandelt sie direkt um.

## Kommandozeile

```
stickdatei logo.svg -b 90                 # Motiv 90 mm breit
stickdatei logo.png --hoehe 50 -f 6       # 50 mm hoch, höchstens 6 Farben
stickdatei *.png -b 80                    # viele Dateien auf einmal
stickdatei foto.jpg --feste-farben "#C8102E,#FFFFFF,#111111"
stickdatei logo.pdf --hintergrund-sticken --dichte 0.40 --fuellwinkel 45
```

## Was das Programm automatisch macht

- **Farben** aus dem Bild übernehmen (Farbreduktion im Lab-Farbraum), ähnliche Töne zusammenfassen, Kantenpixel entfernen.
  Jede Farbe wird dem nächsten Garn aus **Madeira Polyneon** und **Isacord** zugeordnet (CIEDE2000). Deutliche Abweichungen sind auf dem Produktionsblatt mit (!) markiert.
- **Hintergrund** (einfarbiger Rand oder Transparenz) wird erkannt und nicht gestickt.
- **Stichart je Fläche:**
  - schmale Linien unter 1 mm → Geradstich
  - Striche bis 7 mm Breite → Satinstich, bei gebogenen Formen entlang der Mittellinie (Schrift, Bögen, Ringe)
  - breitere Flächen → Füllstich (Tatami, Ziegelmuster, 0,42 mm)
- **Unterlage** (Konturlauf + Gitter bei Flächen, Mittellauf bei Satin), **Zugausgleich** (0,20/0,25 mm),
  **Überlappung** 0,3 mm zwischen Farben gegen Blitzer.
- **Reihenfolge:** große/helle Flächen zuerst, dunkle Details (Konturen, Schrift) zuletzt; Objekte nach kürzestem Weg.
  Verbindungen laufen, wo möglich, verdeckt unter noch nicht gestickten Flächen, sonst Vernähen + Fadenschnitt.
- **Kontrolle:** Die DST wird nach dem Schreiben wieder eingelesen und geprüft.

## Ehrliche Grenzen

- **Vektordateien (SVG/PDF/AI) liefern die besten Ergebnisse.** Rasterbilder (JPG/PNG) funktionieren gut bei Logos mit
  klaren Flächen. Fotos und Farbverläufe werden zu Farbstufen; das ist bei Stickerei normal, ersetzt aber keine
  Handdigitalisierung.
- Details unter ca. 1 mm lassen sich nicht sauber sticken (Garnstärke). Kleine Schrift unter ca. 5 mm Höhe vorher prüfen.
- DST speichert **keine Garnfarben**, nur Farbwechsel. Die Farben stehen auf dem Produktionsblatt; an der Maschine den Nadeln zuweisen.
- Verzweigte schmale Formen (z. B. Kontur, die an eine Linie stößt) bekommen Füllstich statt Satin.
- **Vor jeder Serie einen Probestick auf dem Originalstoff machen.** Dichte und Zugausgleich hängen vom Stoff ab
  (`--dichte`, Werte in `stickdatei/digitize.py` → `Parameter`).

## Aufbau

```
stickdatei/
  loader.py     Laden/Rendern aller Formate
  colors.py     Farbreduktion, Hintergrund, Garnzuordnung
  geometrie.py  Polygone, Füllstich, Satin, Mittellinie, Geradstich
  digitize.py   Stichart-Wahl, Unterlage, Reihenfolge, Verbindungen
  export.py     DST mit Vernähen, Schnitten, Farbwechseln
  vorschau.py   Stichvorschau
  vorlage.py    Produktionsblatt (PDF)
  cli.py / gui.py
  palettes/     Garnfarben (aus Ink/Stitch, GPL-3.0)
```
