@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=venv\Scripts\python.exe
if not exist "%PY%" set PY=python
echo Dang khoi dong LabSafe... mo trinh duyet tai http://localhost:8501
"%PY%" -m streamlit run app\main.py
pause