@echo off
cd /d "%~dp0"
"%LOCALAPPDATA%\Programs\Thonny\python.exe" -m streamlit run stage3_app.py
pause