@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -c "from importlib.metadata import version; expected=dict(streamlit='1.68.0',altair='6.4.0',catboost='1.2.8',pandas='2.3.3',numpy='2.2.6',joblib='1.5.2'); assert all(version(k)==v for k,v in expected.items()); assert version('scikit-learn')=='1.7.2'" >nul 2>nul
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
)
echo Open http://127.0.0.1:8501 in your browser.
".venv\Scripts\python.exe" -X utf8 -m streamlit run demo/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
if errorlevel 1 goto failed
exit /b 0
:failed
echo Demo failed to start. Check Python 3.12, dependencies, and port 8501.
pause
exit /b 1
