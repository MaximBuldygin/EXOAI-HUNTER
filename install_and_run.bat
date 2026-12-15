@echo off
chcp 65001 >nul
title EXOAI HUNTER v4.0 — Установка и запуск

echo ========================================================
echo   EXOAI HUNTER v4.0 (TransitNet v4 + 13 Catalogs)
echo ========================================================
echo.

python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ОШИБКА] Python не найден в системе! Установите Python 3.10+ с галочкой "Add to PATH".
    pause
    exit /b
)

if not exist "venv" (
    echo [1/3] Создание виртуального окружения venv...
    python -m venv venv
)

echo [2/3] Установка и проверка зависимостей...
call venv\Scripts\activate
python -m pip install --upgrade pip >nul
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

echo.
echo [3/3] Запуск EXOAI HUNTER GUI...
start "" pythonw planet_hunter_gui.pyw
exit
