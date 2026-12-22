@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv
  if errorlevel 1 goto offline
)
".venv\Scripts\python.exe" -c "import streamlit; assert streamlit.__version__=='1.50.0'" >nul 2>&1
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto offline
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.serverAddress 127.0.0.1 --browser.gatherUsageStats false
if errorlevel 1 goto offline
exit /b
:offline
echo Streamlit unavailable. Opening the standalone dashboard.
start "" "%~dp0index.html"
