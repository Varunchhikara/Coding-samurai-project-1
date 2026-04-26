@echo off
cd /d %~dp0

echo ============================
echo STARTING IMAGE CAPTIONING
echo ============================

echo.
echo Checking virtual environment...
IF NOT EXIST "venv\Scripts\python.exe" (
    echo ERROR: Virtual environment not found!
    pause
    exit /b
)

echo.
echo Running predict.py...
venv\Scripts\python.exe predict.py

echo.
echo ============================
echo FINISHED
echo ============================

pause