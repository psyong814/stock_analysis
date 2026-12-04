@echo off
chcp 65001 >nul
title StockPattern
cd /d "%~dp0"

rem 이미 켜져 있으면 브라우저만 연다
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if %errorlevel%==0 (
  start "" http://127.0.0.1:5000
  exit /b
)

echo StockPattern 서버를 시작합니다. 잠시 후 브라우저가 열립니다.
echo 이 창을 닫으면 앱이 종료됩니다.
echo.
".venv\Scripts\python.exe" app.py
pause
