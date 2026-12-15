@echo off
title EXOAI HUNTER v4.0.0 Build
echo ==================================================================
echo   EXOAI HUNTER v4.0.0 - BUILD EXE
echo ==================================================================
echo.
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found in PATH!
    pause
    exit /b 1
)
echo [1/3] Checking PyInstaller...
python -m pip install --upgrade pyinstaller
echo.
echo [2/3] Cleaning old build/dist folders...
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
if exist EXOAI_HUNTER_v4.0.0.spec del /f /q EXOAI_HUNTER_v4.0.0.spec
echo.
echo [3/3] Compiling EXOAI_HUNTER_v4.0.0.exe...
python -m PyInstaller --noconfirm --clean --onefile --windowed --name EXOAI_HUNTER_v4.0.0 --add-data "tic_blind_search.py;." --add-data "recheck_all.py;." --add-data "deep_check.py;." --add-data "centroid_check.py;." --add-data "make_html.py;." --add-data "transit_model_v4.pth;." --hidden-import lightkurve --hidden-import astropy --hidden-import astroquery --hidden-import astroquery.mast --hidden-import astroquery.vizier --hidden-import torch --hidden-import scipy --hidden-import pandas --hidden-import matplotlib --hidden-import matplotlib.backends.backend_agg --collect-all lightkurve --collect-all astroquery --collect-all astropy planet_hunter_gui.pyw
if errorlevel 1 (
    echo.
    echo [ERROR] PyInstaller build failed!
    pause
    exit /b 1
)
echo.
echo ==================================================================
echo   SUCCESS! File ready: dist\EXOAI_HUNTER_v4.0.0.exe
echo ==================================================================
pause
