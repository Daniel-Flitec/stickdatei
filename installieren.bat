@echo off
REM Einmalig ausfuehren: installiert alle benoetigten Pakete
python -m pip install --upgrade pip
python -m pip install -e "%~dp0"
pause
