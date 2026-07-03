@echo off
:: Установка кодировки UTF-8 для корректного отображения текста
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ==================================================
echo   HandFonted: Мастер запуска и настройки
echo ==================================================

:: 1. Проверка наличия venv
if not exist "venv\Scripts\activate.bat" (
    echo [!] Ошибка: Папка venv не найдена в %cd%
    echo [!] Пожалуйста, убедитесь, что папка venv скопирована целиком.
    pause
    exit /b
)

:: 2. Определение пути к Python в venv
set "PY=venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [!] Ошибка: %PY% не найден.
    pause
    exit /b
)

:: 3. Проверка и установка зависимостей
if exist "requirements.txt" (
    echo [*] Проверка библиотек внутри окружения...
    echo [*] Это может занять некоторое время при первом запуске...
    "%PY%" -m pip install -r requirements.txt --quiet --no-warn-script-location
    if %errorlevel% neq 0 (
        echo [!] Предупреждение: Некоторые библиотеки не удалось обновить автоматически.
    ) else (
        echo [OK] Все библиотеки проверены и готовы к работе.
    )
)

echo.
echo --------------------------------------------------
echo   ГОТОВ К РАБОТЕ
echo --------------------------------------------------
echo.

:: 4. IMAGE (Обязательно)
:step1
set "I="
set /p "I=1. Перетащите сюда КАРТИНКУ и нажмите Enter: "
if not defined I (
    echo [!] Ошибка: Путь не может быть пустым.
    goto step1
)
set "I=%I:"=%"

:: 5. OUTPUT DIR (Обязательно)
:step2
set "O="
set /p "O=2. Перетащите сюда ПАПКУ для сохранения: "
if not defined O (
    echo [!] Ошибка: Путь не может быть пустым.
    goto step2
)
set "O=%O:"=%"

:: 6. FONT NAME (Обязательно)
:step3
set "N="
set /p "N=3. Введите НАЗВАНИЕ шрифта (без пробелов): "
if not defined N (
    echo [!] Название не может быть пустым.
    goto step3
)
set "N=%N:"=%"

:: Формируем полный путь
set "FULL_PATH=%O%\%N%.ttf"

:: 7. CHARSET
echo.
echo 4. Набор символов: [1] cyrillic, [2] latin
set /p "C_VAR=Выберите (1/2) [Enter = cyrillic]: "
set "CS=cyrillic"
if "%C_VAR%"=="2" set "CS=latin"

:: 8. MODE
echo.
echo 5. Режим: [1] handwritten, [2] printed
set /p "M_VAR=Выберите (1/2) [Enter = handwritten]: "
set "MD=handwritten"
if "%M_VAR%"=="2" set "MD=printed"

:: 9. SEG METHOD
echo.
echo 6. Метод: [1] simple, [2] detect
set /p "S_VAR=Выберите (1/2) [Enter = simple]: "
set "SG=simple"
if "%S_VAR%"=="2" set "SG=detect"

:: 10. INTER DIR
echo.
set "D_VAR="
set /p "D_VAR=7. Папка отладки [Enter = debug_output]: "
if not defined D_VAR (set "D_VAR=debug_output")
set "D_VAR=%D_VAR:"=%"

:: 11. SMOOTHING
echo.
set "SM_VAR="
set /p "SM_VAR=8. Сглаживание контура (например, 0.5, 1.0, 1.5) [Enter = 1.0]: "
if not defined SM_VAR (set "SM_VAR=1.0")
set "SM_VAR=%SM_VAR:"=%"

echo.
echo --------------------------------------------------
echo ПРОФИЛЬ ЗАПУСКА:
echo Картинка:    %I%
echo Итог:        %FULL_PATH%
echo Режим:       %MD%
echo Сглаживание: %SM_VAR%
echo --------------------------------------------------
echo.

:: ЗАПУСК
"%PY%" main.py --input-image "%I%" --output-path "%FULL_PATH%" --charset %CS% --mode %MD% --seg-method %SG% --intermediate-dir "%D_VAR%" --font-name "%N%" --smoothing %SM_VAR%

echo.
echo ==================================================
echo   Работа завершена.
echo ==================================================
pause
