@echo off
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

echo ==================================================
echo   Запуск OCR-сервиса (Kansallisarkisto + Построчная сегментация)
echo   Папка: %~dp0
echo ==================================================

set "PYTHON_EXE=python"
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"

if exist "%~dp0venv\Scripts\python.exe" goto :venv_ok
echo [1/5] Создаём виртуальное окружение venv...
"%PYTHON_EXE%" -m venv "%~dp0venv"
if errorlevel 1 goto :err_python
:venv_ok
echo [1/5] Виртуальное окружение найдено.

set "VIRTUAL_ENV=%~dp0venv"
set "PATH=%~dp0venv\Scripts;%PATH%"
set "VENV_PY=%~dp0venv\Scripts\python.exe"
set "VENV_PIP=%~dp0venv\Scripts\pip.exe"

echo [2/5] Проверяем зависимости...
"%VENV_PY%" -c "import torch, flask, ultralytics, transformers, easyocr" >nul 2>&1
if not errorlevel 1 goto :deps_ok

echo Доустанавливаем недостающие библиотеки...
"%VENV_PIP%" show torch >nul 2>&1
if errorlevel 1 "%VENV_PIP%" install torch torchvision --index-url https://download.pytorch.org/whl/cu126
"%VENV_PIP%" install ultralytics numpy opencv-python transformers pillow flask flask-cors jiwer pandas openpyxl requests safetensors accelerate matplotlib
"%VENV_PIP%" install easyocr --no-deps
"%VENV_PIP%" install scipy scikit-image python-bidi pyclipper shapely ninja pyyaml
:deps_ok

if not exist "%~dp0text_recognition_model\model_kansallisarkisto\config.json" if not exist "%~dp0text_recognition_model\model\config.json" goto :err_model

:start_servers
if "%~1"=="--check-only" echo Проверка пройдена.
if "%~1"=="--check-only" exit /b 0

echo [3/5] Запускаем сервер нейросети (http://localhost:5000)...
start "OCR Server (port 5000)" /D "%~dp0" cmd /k "chcp 65001 >nul & python app_v2.py"

echo [4/5] Запускаем веб-интерфейс (http://localhost:3000)...
start "OCR Web UI (port 3000)" /D "%~dp0dist" cmd /k "chcp 65001 >nul & python -m http.server 3000"

echo [5/5] Открываем браузер...
timeout /t 4 /nobreak >nul
start "" "http://localhost:3000"

echo.
echo Готово! Веб-интерфейс открыт по адресу: http://localhost:3000
echo Не закрывайте окна "OCR Server" и "OCR Web UI" во время работы.
pause
exit /b 0

:err_python
echo [ОШИБКА] Python 3.11 не найден! Установите Python 3.11 и повторите попытку.
pause
exit /b 1

:err_model
echo [ОШИБКА] Модель TrOCR не найдена в text_recognition_model\model\config.json
pause
exit /b 1
