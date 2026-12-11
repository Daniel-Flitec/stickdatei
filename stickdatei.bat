@echo off
REM Doppelklick startet die Oberflaeche. Bilder auf diese Datei ziehen wandelt sie direkt um (100 mm breit).
if "%~1"=="" (
  start "" pythonw -m stickdatei.gui
) else (
  python -m stickdatei %*
  pause
)
