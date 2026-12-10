@echo off
REM Build a standalone VesselFilter.exe with PyInstaller.
REM Run from this directory (code\scripts) in a Python env that has:
REM   numpy, pillow, scikit-image, pyinstaller

setlocal
cd /d "%~dp0"

where pyinstaller >nul 2>&1
if errorlevel 1 (
    echo PyInstaller not found. Install it with:
    echo    pip install pyinstaller numpy pillow scikit-image
    exit /b 1
)

REM Clean previous build artefacts so the output is reproducible.
if exist build      rmdir /s /q build
if exist dist       rmdir /s /q dist
if exist VesselFilter.spec del /q VesselFilter.spec

pyinstaller ^
    --noconfirm ^
    --onefile ^
    --windowed ^
    --name VesselFilter ^
    --collect-submodules skimage ^
    --hidden-import="PIL._tkinter_finder" ^
    filter_vessels.py

if errorlevel 1 (
    echo Build failed.
    exit /b 1
)

echo.
echo Build complete: dist\VesselFilter.exe
endlocal
