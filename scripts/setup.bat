@echo off
setlocal enabledelayedexpansion

echo ========================================================
echo Jallikattu AI - Windows Environment Setup
echo ========================================================

cd /d "%~dp0.."

REM 1. Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not on PATH. Install Python 3.11+ and retry.
    exit /b 1
)
for /f "tokens=*" %%i in ('python --version') do echo [OK] %%i

REM 2. Create virtual environment
if not exist "backend\.venv" (
    echo Creating Python virtual environment in backend\.venv...
    python -m venv backend\.venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        exit /b 1
    )
) else (
    echo [OK] Virtual environment already exists.
)

REM 3. Install backend dependencies
echo Installing backend Python dependencies...
call backend\.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install backend dependencies.
    exit /b 1
)

REM 4. Check Node.js
node --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js is not installed or not on PATH.
    exit /b 1
)
for /f "tokens=*" %%i in ('node --version') do echo [OK] Node.js %%i

REM 5. Install frontend dependencies
echo Installing frontend npm dependencies...
pushd frontend
call npm install
if errorlevel 1 (
    popd
    echo [ERROR] npm install failed.
    exit /b 1
)
popd

REM 6. Check FFmpeg (system PATH or imageio-ffmpeg fallback)
ffmpeg -version >nul 2>&1
if errorlevel 1 (
    python -c "import imageio_ffmpeg; print('[OK] Bundled FFmpeg available at:', imageio_ffmpeg.get_ffmpeg_exe())" 2>nul
    if errorlevel 1 (
        echo [WARNING] FFmpeg not found on PATH. Video annotation will use OpenCV fallback.
    )
) else (
    echo [OK] System FFmpeg detected.
)

REM 7. Create required storage directories
for %%d in (storage\uploads storage\processed storage\thumbnails storage\sessions storage\reports storage\logs models models\custom) do (
    if not exist "%%d" mkdir "%%d"
)
echo [OK] Storage directories verified.

REM 8. Check model availability
if exist "models\yolov8n.pt" (
    echo [OK] Found models\yolov8n.pt
) else (
    echo [INFO] Downloading models\yolov8n.pt...
    python -c "from ultralytics import YOLO; import shutil; YOLO('yolov8n.pt'); shutil.move('yolov8n.pt', 'models/yolov8n.pt')"
)

if exist "models\yolov8n-pose.pt" (
    echo [OK] Found models\yolov8n-pose.pt
) else (
    echo [INFO] Downloading models\yolov8n-pose.pt...
    python -c "from ultralytics import YOLO; import shutil; YOLO('yolov8n-pose.pt'); shutil.move('yolov8n-pose.pt', 'models/yolov8n-pose.pt')"
)

if exist "models\best.pt" (
    echo [OK] Found custom bull anatomy model models\best.pt
) else (
    echo [WARNING] models\best.pt not found. Anatomical analysis will be unavailable until custom model is added.
)

echo.
echo Setup complete! Run scripts\start.bat to launch Jallikattu AI.
pause
