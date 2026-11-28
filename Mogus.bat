@echo off
rem One click: launch the 4 LDPlayer instances, tile them, create + join the lobby, apply settings.
rem Edit profiles\default.yaml to change the lobby and settings.
title Mogus automation
cd /d "%~dp0"
".venv\Scripts\python.exe" mogus.py run %*
echo.
pause
