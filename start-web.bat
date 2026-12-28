@echo off
setlocal
title BAMBOO Web
cd /d "%~dp0"

set "PORT=8787"
if not "%~1"=="" set "PORT=%~1"
set "EXE=%~dp0target\release\bamboo.exe"
set "URL=http://127.0.0.1:%PORT%/"

rem --- Tu dong bat BAMBOO-Local neu da co model cuc bo trong %LOCALAPPDATA%\BAMBOO\models ---
if not defined BAMBOO_LOCAL_MODEL if exist "%LOCALAPPDATA%\BAMBOO\models\qwen2.5-0.5b-instruct\config.json" set "BAMBOO_LOCAL_MODEL=%LOCALAPPDATA%\BAMBOO\models\qwen2.5-0.5b-instruct"
if not defined BAMBOO_LOCAL_MODEL if exist "%LOCALAPPDATA%\BAMBOO\models\bamboo-local.bin" set "BAMBOO_LOCAL_MODEL=%LOCALAPPDATA%\BAMBOO\models\bamboo-local.bin"

rem --- Neu web da chay san tren cong nay thi chi mo trinh duyet ---
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri '%URL%' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if not errorlevel 1 (
  echo [BAMBOO] Web dang chay san tai %URL% - mo trinh duyet...
  start "" "%URL%"
  exit /b 0
)

rem --- Chua co ban release thi tu build ---
if not exist "%EXE%" (
  echo [BAMBOO] Chua co ban release, dang build...
  set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
  call cargo build --release
  if errorlevel 1 (
    echo [BAMBOO] Build that bai. Can cai Rust tai https://rustup.rs
    pause
    exit /b 1
  )
)

echo ============================================================
echo   BAMBOO Web  ^|  %URL%
echo   - Trinh duyet se tu mo khi may chu san sang.
echo   - Giu cua so nay mo de web chay; nhan Ctrl+C de dung.
echo ============================================================

rem --- Cho may chu san sang roi tu mo trinh duyet mac dinh ---
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 80; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri '%URL%' -TimeoutSec 1; if ($r.StatusCode -eq 200) { break } } catch {}; Start-Sleep -Milliseconds 250 }; Start-Process '%URL%'"

"%EXE%" --web %PORT%
