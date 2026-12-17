@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
title EXOAI HUNTER v4.0.2 (РОМА-402 / CLARET-41) — Автоустановка и запуск

echo ====================================================================
echo   EXOAI HUNTER v4.0.2 (TransitNet v4 + 17 Archives + GPU-BLS)
echo ====================================================================
echo.

set "PY_CMD="

:: 1. Проверяем системный Python 3.10+
python --version >nul 2>&1
if %errorlevel% equ 0 (
    set "PY_CMD=python"
    echo [OK] Найден системный Python.
)

:: 2. Если системного Python нет — проверяем локальный портативный Python в python_embed
if not defined PY_CMD (
    if exist "python_embed\python.exe" (
        set "PY_CMD=python_embed\python.exe"
        echo [OK] Найден локальный портативный Python ^(python_embed^).
    )
)

:: 3. Если Python вообще не установлен — скачиваем официальный Python Embeddable (11 МБ) и настраиваем pip
if not defined PY_CMD (
    echo [INFO] Python не найден на этом ПК. Скачиваю автономный Python 3.11 Embeddable...
    mkdir python_embed 2>nul
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip' -OutFile 'python_embed\py311.zip'"
    if not exist "python_embed\py311.zip" (
        echo [ОШИБКА] Не удалось скачать Python. Проверьте подключение к интернету.
        pause
        exit /b 1
    )
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -Path 'python_embed\py311.zip' -DestinationPath 'python_embed' -Force"
    del /q "python_embed\py311.zip" >nul 2>&1

    :: Включаем site-packages в python311._pth
    powershell -NoProfile -ExecutionPolicy Bypass -Command "(Get-Content 'python_embed\python311._pth') -replace '#import site', 'import site' | Set-Content 'python_embed\python311._pth'"
    echo ..>> python_embed\python311._pth

    echo [INFO] Установка менеджера пакетов pip...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile 'python_embed\get-pip.py'"
    python_embed\python.exe python_embed\get-pip.py --no-warn-script-location
    set "PY_CMD=python_embed\python.exe"
)

:: 4. Создаём venv если используется системный Python, или ставим прямо в python_embed
if "%PY_CMD%"=="python" (
    if not exist "venv" (
        echo [1/3] Создание виртуального окружения venv...
        python -m venv venv
    )
    call venv\Scripts\activate
    set "RUN_PY=python"
    set "RUN_PYW=pythonw"
) else (
    set "RUN_PY=python_embed\python.exe"
    set "RUN_PYW=python_embed\pythonw.exe"
)

echo [2/3] Проверка оборудования ^(NVIDIA GPU или CPU^) и установка библиотек...
%RUN_PY% -m pip install --upgrade pip >nul 2>&1

nvidia-smi >nul 2>&1
if %errorlevel% equ 0 (
    echo [GPU] Обнаружена видеокарта NVIDIA — ставлю PyTorch с поддержкой CUDA...
    %RUN_PY% -m pip install torch --index-url https://download.pytorch.org/whl/cu121
) else (
    echo [CPU] Видеокарта NVIDIA не найдена — ставлю лёгкий PyTorch для процессора...
    %RUN_PY% -m pip install torch --index-url https://download.pytorch.org/whl/cpu
)

%RUN_PY% -m pip install numpy pandas scipy matplotlib requests urllib3 astropy astroquery lightkurve batman-package

echo.
echo [3/3] Запуск EXOAI HUNTER v4.0.2 GUI...
if exist "%RUN_PYW%" (
    start "" "%RUN_PYW%" planet_hunter_gui.pyw
) else (
    start "" "%RUN_PY%" planet_hunter_gui.pyw
)
exit /b 0
