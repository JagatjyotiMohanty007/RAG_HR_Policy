@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv || goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
".venv\Scripts\python.exe" -m streamlit run streamlit_app.py --server.address 127.0.0.1
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check Python installation and internet access.
pause
exit /b 1
