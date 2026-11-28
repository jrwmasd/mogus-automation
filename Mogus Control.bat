@echo off
rem The Mogus control window: every action as a button, the accounts and the log in one place.
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" control.py
