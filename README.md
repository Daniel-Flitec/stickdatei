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
3. `stickdatei.bat` doppelklicken öffnet die Oberfläche. Bilder auf `stickdatei.bat` ziehen wandelt sie direkt um; die Endgröße wird dabei im Konsolenfenster abgefragt.

## Text sticken

```
stickdatei --schriften "Ihr Text"                       # Schriftmuster mit Ihrem Text (PNG + PDF), 17 Schriften
stickdatei --text "Ihr Text" --schrift 1 --textfarbe 1901 -b 80 --stoff baumwolle
stickdatei --text "Zeile 1\nZeile 2" --schrift pacifico --hoehe 30 --stoff jersey
```

Es gelten dieselben Regeln wie bei Bildern (Größe, Stoff, Stichart je Schriftgröße, Madeira, Farbblöcke, Fadenschnitte).
Die Schriften sind frei lizenziert (Google Fonts, OFL/Apache) und liegen im Programm. Zu jeder Schrift steht im Muster die
empfohlene Mindesthöhe; wird sie unterschritten, warnt die Stickvorlage. In der Oberfläche gibt es dafür den Bereich „Text sticken“.

## Endgröße

Vor jeder Umwandlung wird die **Endgröße der fertigen Stickdatei** abgefragt, es gibt keinen Standardwert.
Das Motiv wird immer **proportional** skaliert: Sie geben Breite oder Höhe in mm an, die andere Seite ergibt sich.
Die Größe gilt für das Motiv selbst, ein einfarbiger oder transparenter Rand im Bild zählt nicht mit.

- Oberfläche: Für jedes Bild öffnet sich ein Fenster (Breite oder Höhe wählen, die andere Seite wird sofort angezeigt).
- Kommandozeile ohne Größenangabe: Das Programm fragt für jede Datei nach (`90` = 90 mm breit, `h60` = 60 mm hoch).
- Breite und Höhe zusammen: Das Motiv wird proportional so groß, dass es in diesen Rahmen passt.

## Kommandozeile

```
stickdatei logo.svg                       # fragt nach der Endgröße
stickdatei logo.svg -b 90                 # Motiv 90 mm breit, Höhe proportional
stickdatei logo.png --hoehe 50 -f 6       # 50 mm hoch, höchstens 6 Farben
stickdatei logo.png -b 100 --hoehe 80     # passt proportional in 100 × 80 mm
stickdatei foto.jpg -b 80 --feste-farben "#C8102E,#FFFFFF,#111111"
stickdatei logo.jpg -b 100 --stoff strick --stofffarbe anthrazit
stickdatei logo.pdf -b 70 --hintergrund-sticken --dichte 0.40 --fuellwinkel 45
```

## Was das Programm automatisch macht

- **Vektorisieren:** Jedes Bild wird zuerst in saubere Vektorformen umgewandelt (`NAME_vektor.svg`, eine Ebene je Garnfarbe).
  Gestickt wird aus diesen Formen. Rasterbilder werden dazu mit 0,05 mm je Pixel ausgewertet, Kantenfarben (Antialiasing) werden entfernt.
- **Stoffart** wird abgefragt (`--stoff`): Dichte, Zugausgleich, Stichlänge, Unterlage, Vlies, Folie und Nadel richten sich danach.
- **Dichte je Element:** schmale Satinsäulen lockerer, breite dichter, kleine Flächen lockerer. Danach Prüfung der Einstiche je mm².

- **Farben** aus dem Bild übernehmen (Farbreduktion im Lab-Farbraum), ähnliche Töne zusammenfassen, Kantenpixel entfernen.
  Jede Farbe wird dem nächsten Garn aus **Madeira Polyneon** und **Isacord** zugeordnet (CIEDE2000). Deutliche Abweichungen sind auf dem Produktionsblatt mit (!) markiert.
- **Hintergrund** (einfarbiger Rand oder Transparenz) wird erkannt und nicht gestickt.
- **Stichart je Fläche:**
  - feine Linien und kleine Schrift → schmale Satinsäule mit mindestens 1,0 mm Breite (wie in professionell digitalisierten Dateien)
  - Kleinstdetails unter 4,5 mm mit Linien unter 0,45 mm (z. B. ®) werden weggelassen und im Produktionsblatt vermerkt
  - Striche bis 7 mm Breite → Satinstich, bei gebogenen Formen entlang der Mittellinie (Schrift, Bögen, Ringe)
  - breitere Flächen → Füllstich (Tatami, Ziegelmuster, 0,42 mm)
- **Unterlage** (Konturlauf + Gitter bei Flächen, Mittellauf bei Satin), **Zugausgleich** (0,20/0,25 mm),
  **Überlappung** 0,3 mm zwischen Farben gegen Blitzer.
- **Kontrastfarbe:** Mit `--stofffarbe` (z. B. `anthrazit`) werden Garne, die sich kaum vom Stoff abheben, durch Weiß bzw. Schwarz ersetzt; die Vorschau zeigt dann die Stofffarbe.
- **Farbregel:** Jede Garnfarbe wird nur einmal komplett gestickt (erst alles Blau, dann Rot, …). Kein Zurückwechseln. Bildfarben mit derselben Garnnummer werden zusammengelegt.
- **Reihenfolge:** große/helle Flächen zuerst, dunkle Details (Konturen, Schrift) zuletzt; Objekte nach kürzestem Weg.
  Verbindungen laufen, wo möglich, verdeckt unter noch nicht gestickten Flächen, sonst Vernähen + Fadenschnitt.
- **Kontrolle:** Die DST wird nach dem Schreiben wieder eingelesen und geprüft.
- **Ausgaben immer:** DST, EXP + INF (BERNINA, abschaltbar mit `--ohne-exp`), Produktionsblatt-PDF, Vektor-SVG, Vorschau, Farbfolge-CSV, Abgleichbild und Fadensimulation auf der Stofffarbe.

## Formprüfung (jeder Buchstabe gegen die Vorlage)
Nach dem Digitalisieren wird jedes Objekt (Buchstabe, Fläche, Linie) gegen die
Vektorvorlage gerechnet: Mindestens 97 % der Form müssen von Stichen gedeckt sein,
keine Lücke über 0,5 mm², höchstens 5 % der Stiche außerhalb (absichtliche
Verbreiterung feiner Linien und Zugausgleich ausgenommen), Dichtegrenze 16
Einstiche/mm². Fällt ein Objekt durch, wird nacheinander versucht:
1. Satin entlang aller Äste der Mittellinie (folgt jeder Spitze und jedem Haken),
2. dasselbe mit kurzen Satin-Flicken an den restlichen Fehlstellen
   (Verbindung als Laufstich innerhalb der Form, ohne Fadenschnitt),
3. Flicken auf der ursprünglichen Stichart,
4. Füllstich als sichere Stichart.
Was danach noch abweicht, steht als Warnung mit Position auf dem Produktionsblatt.
Anlass: Im „D“ von „Karl Heinz Drews“ fehlte der Haken oben links.

## Kleine Blockschrift in Bildern (Logo-Unterzeilen)

Kleine, fette Schrift in Logos (z. B. 6 mm hohe Unterzeile in Arial-Black-Art)
wird automatisch Strich für Strich als Satin gestickt, wie bei der Schreibschrift
(`striche_auto`, Striche bis 2,6 mm). Regeln:

1. Kurze echte Striche bleiben erhalten: Ein Skelett-Ast gilt nur dann als
   Artefakt, wenn er kaum über den Inkreis am Knoten hinausragt (Eck-Sporn).
   Die Schenkel eines fetten „H“ ragen weiter hinaus und bleiben.
2. Kanten als Schienen: Auf jeder Seite laufen die Einstiche entlang des
   Rands nur vorwärts; in engen Innenbögen („u“, „n“, „e“) werden sie
   gleichmäßig über den Innenbogen verteilt statt in einem Punkt zu enden.
3. Innenräume offen halten: Der Zugausgleich wird dort begrenzt, wo hinter
   der Kante nur ein schmaler Spalt liegt; mindestens 0,6 mm Stoff bleibt
   sichtbar (`INNENRAUM_MIN`).
4. Satinsäulen mit Unterlage beginnen die Decklage dort, wo die Unterlage
   endet – kein langer Verbindungsstich quer über den Stoff.

5. Maschenware (T-Shirt, Sweat, Strick): Satinstiche über 4 mm werden geteilt
   (lange Satinstiche ziehen Fäden).
6. Dunkler Stoff (`--stofffarbe`): Füllreihen 0,36 mm, Satin 0,38 mm, damit der
   Stoff nicht durchscheint (Weiß/Orange auf Schwarz).
7. Schmale Lücken zwischen Flächen derselben Farbe (Fensterkreuz) bleiben offen:
   der Zugausgleich der Füllung wird dort begrenzt.

8. Große, fette Buchstaben (Striche bis 4,8 mm, Form bis 25 mm Diagonale) werden
   wie in der Profi-Datei als Satin je Strich gestickt, nicht als Füllstich –
   aber nur, wenn die Säulen die Vorlage ohne Nachbesserung decken (sonst
   Füllstich, z. B. „e“ mit kleinem Innenraum). Gedrungene Flächen
   (Fensterfelder) bekommen Satin mit festem Winkel. Breite Säulen mit Fächer
   (über 2 % sich kreuzende Nachbarstiche, `KREUZUNG_MAX`) werden verworfen.
   Schmale Lücken zwischen Flächen bleiben auch bei Satin offen.
9. Auto-Split: Satinstiche über 7 mm (Maschenware: 4 mm) werden geteilt, die
   Teilungspunkte auf drei versetzten Linien (keine Lochreihe, kein Nest).
10. Nest-Ausdünnung zählt nur fremde Einstiche (Kreuzung, Überlappung), nicht
   die eigene Säule – sonst bekamen schmale Säulen Lücken.
11. Dunkler Stoff: Füllreihen 0,36 mm.
Richtwert Profi-Datei Flitec_90.PES: ~7,5 mm Faden je mm², Satin-Abstand je
Seite 0,36–0,40 mm.

Tests: `tests/test_blockschrift.py`.

## Qualitätssperre (keine schlechte Datei mehr)
Seit dem Probestick Müller-Logo (12.12.2026: kleine Fettschrift lief zu, Orange riss,
Weiß deckte nicht auf Schwarz) gibt das Programm eine Datei nur frei, wenn sie
Profi-Grenzen einhält. Sonst bricht es ab, nennt den Grund und schlägt eine Lösung vor
(meist eine größere Endbreite). Mit `--trotzdem` entsteht die Datei dennoch (nicht empfohlen).

1. **Innenräume** (Loch in „a“, „e“, „o“, „g“): mindestens 0,55 mm und bei fetten Strichen
   75 % der Strichbreite (höchstens 1,0 mm gefordert). Fehlen bis 0,2 mm, werden die Striche
   dieser Zeile automatisch verschlankt (Profi-Technik „Counter öffnen“, Strich bleibt ≥ 0,8 mm)
   und die Abweichung auf dem Produktionsblatt genannt. Fehlt mehr: Abbruch mit Mindestbreite.
   Löcher, in denen eine andere Garnfarbe liegt (Wappen, Bilder), zählen nicht.
2. **Einstichnester:** höchstens 8 Einstiche im Umkreis 0,5 mm je Farbe. Teilungspunkte von
   Split-Satin werden versetzt und im Nest entlang des Stichs verschoben statt weggelassen.
3. **Dunkler Stoff:** Füllreihen 0,32 mm, Satin 0,38 mm, damit nichts durchscheint
   (Profi-Richtwert ~7,5 mm Faden je mm²; die gerissene Datei hatte nur 3,7).

## Schreibschrift wie von Hand digitalisiert
Anlass: Im zweiten Probestick war das einzeln stehende „D“ sauber, die
verbundenen Buchstaben wirkten ausgefranst. Das „D“ ist eine einzige
Satinsäule ohne Abzweigungen. Deshalb gilt jetzt für jeden Text:
1. Der Text wird mit HarfBuzz gesetzt, jede Glyphe kommt einzeln aus der
   Schriftdatei. Jeder Buchstabe ist ein eigenes Objekt; an den Übergängen
   überlappen sich die Buchstaben leicht (Vereinigung = exakt das Wort).
2. Jeder Buchstabe wird in Striche zerlegt (an Kreuzungen geradeaus weiter).
   Spitze Zacken (z. B. Mitte des „w“) bleiben erhalten.
3. Jeder Strich ist eine Satinsäule, deren Einstiche exakt auf der
   Vektorkante liegen (Strahl quer zum Strich bis zur Kante, örtliche
   Strichbreite statt Mittelwert). Freie Enden laufen bis in die Spitze.
4. T-Stöße: der abzweigende Strich endet 0,3 mm im durchlaufenden.
   Ecken und Schultern (r, n, z, Fuß des w): Gehrung, beide Säulen
   stoßen an der Winkelhalbierenden aneinander statt zu fächern.
5. Stickfolge je Buchstabe als Tiefensuche: Mittellauf als Unterlage
   voraus, abzweigende Striche zuerst, Satin auf dem Rückweg. Verbindungen
   liegen so immer unter späterem Satin, nie oben auf einer fertigen Säule.
   Jeder Buchstabe endet am Übergang zum nächsten: kein Sprung, kein Schnitt.
6. Restlücken (Kugelenden) werden mit Satin-Flicken zuerst gestickt, in
   Stichrichtung der Nachbarsäule, und von den Säulen überdeckt.
7. Dichte an der Kante (Probestick 3: „nicht dicht genug“): Einstiche werden
   nach der Außenkante getaktet, nicht nach der Mittellinie. In Kurven bleibt
   die Außenkante geschlossen, innen entlasten kurze Stiche. Auf Maschenware
   (Jersey, Piqué, Sweat, Strick, Fleece) Schrift-Satin 0,36 mm und
   Zugausgleich 0,2 mm je Seite.
8. Nest-Sicherung zum Schluss: kein Punkt mit mehr als 8 Einstichen auf 1 mm Ø,
   auch an Buchstaben-Übergängen.
Tests: `python -m pytest tests` prüft diese Regeln an „Karl Heinz Drews“.

## Schutz gegen Fadenriss (Einstichnester)
Nach einem Fadenriss im Probestick (Übergang „e“/„w“ in kleiner Schreibschrift)
prüft das Programm zusätzlich, wie viele Einstiche auf 1 mm Durchmesser liegen.
Häufungen an Kreuzungen, Innenkurven und Säulenenden werden ausgedünnt
(Zickzack-Punkte auf derselben Seite zusammengefasst, Rückwege als längere
Laufstiche innerhalb der Form); danach wird die Deckung erneut geprüft.
Ziel: höchstens 8 Einstiche je 1 mm Durchmesser. Vernähen mit 2 statt 4 Stichen.
Richtwerte aus der Praxis: Kleinbuchstaben mind. 6,2 mm (Twill/Polo),
6,4–7,6 mm auf Sweat/Strick/Fleece; Schreibschrift etwas mehr. Darunter warnt
das Programm und empfiehlt eine Breite sowie 60er Garn mit Nadel 65/9–70/10
und reduzierte Geschwindigkeit.

## Übernommen aus BERNINA/Wilcom-Prinzipien und einer Profi-Datei

- Unterlage nach Säulenbreite: bis 3 mm Mittellauf, darüber zusätzlich Konturlauf, ab 4 mm Zickzack; Flächen Konturlauf + Gitter
- Satin-Dichte automatisch nach Säulenbreite (schmal lockerer, breit dichter)
- Kurze Stiche an Innenkurven (keine Fadenhäufung)
- Auto-Split langer Satinstiche mit versetzten Einstichen
- Fadenschnitt erst ab 3 mm Abstand (Wilcom/BERNINA: kürzere Verbindungen sind meist unsichtbar); darunter kurzer Sprung ohne Schnitt und ohne Vernähknoten, Buchstaben beginnen am nächstgelegenen Punkt
- Stoffprofile wie die Stoffauswahl in BERNINA
- Optional `--bernina-exp`: zusätzlich EXP + INF (BERNINA-Maschinenformat mit Garnfarben)

## Ehrliche Grenzen

- **Vektordateien (SVG/PDF/AI) liefern die besten Ergebnisse.** Rasterbilder (JPG/PNG) funktionieren gut bei Logos mit
  klaren Flächen. Fotos und Farbverläufe werden zu Farbstufen; das ist bei Stickerei normal, ersetzt aber keine
  Handdigitalisierung.
- Details unter ca. 1 mm lassen sich nicht sauber sticken (Garnstärke). Kleine Schrift unter ca. 5 mm Höhe vorher prüfen.
- DST speichert **keine Garnfarben**, nur Farbwechsel. Die Farben stehen auf dem Produktionsblatt; an der Maschine den Nadeln zuweisen.
- Verzweigte schmale Formen (z. B. Kontur, die an eine Linie stößt) bekommen Füllstich statt Satin.
- **Vor jeder Serie einen Probestick auf dem Originalstoff machen.** Dichte und Zugausgleich hängen vom Stoff ab
  (`--dichte`, Werte in `stickdatei/digitize.py` → `Parameter`).

## Design
Eigenes Erscheinungsbild (`stickdatei/design.py`): Nachtblau #22325A, Kupfer #C8742B
(Fadenakzent), Leinen #F3EFE8, Text #1E2230; Zeichen: Satin-Zickzack auf einer Naht.
Gilt für Produktionsblatt, Schriftmuster und Oberfläche.

## Aufbau

```
stickdatei/
  loader.py     Laden/Rendern aller Formate
  colors.py     Farbreduktion, Hintergrund, Garnzuordnung
  geometrie.py  Polygone, Füllstich, Satin, Mittellinie, Steppstich
  digitize.py   Stichart-Wahl, Unterlage, Reihenfolge, Verbindungen
  export.py     DST mit Vernähen, Schnitten, Farbwechseln
  vorschau.py   Stichvorschau
  vorlage.py    Produktionsblatt (PDF)
  cli.py / gui.py
  palettes/     Garnfarben (aus Ink/Stitch, GPL-3.0)
```
