@echo off
setlocal
cd /d "%~dp0.."

if not exist ".env" if exist ".env.example" copy ".env.example" ".env" >nul

set "PY_CMD=python"
if exist "backend\.venv\Scripts\python.exe" set "PY_CMD=backend\.venv\Scripts\python.exe"

if not exist "storage\tmp" mkdir "storage\tmp"
echo Starting Jallikattu AI Backend (http://127.0.0.1:8000)...
start "Jallikattu AI Backend" cmd /k "cd /d "%~dp0..\backend" && set PYTHONPATH=%~dp0..\backend && set TMP=%~dp0..\storage\tmp && set TEMP=%~dp0..\storage\tmp && "..\%PY_CMD%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

echo Starting Jallikattu AI Frontend (http://localhost:5173)...
start "Jallikattu AI Frontend" cmd /k "cd /d "%~dp0..\frontend" && npm run dev"

echo.
echo Frontend: http://localhost:5173
echo Backend:  http://localhost:8000
echo API Docs: http://localhost:8000/docs
