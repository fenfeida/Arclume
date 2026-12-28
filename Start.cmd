@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=python"
where.exe py.exe >nul 2>nul && set "PY=py -3"
%PY% -c "import sys;raise SystemExit(sys.version_info<(3,11))" 2>nul
if errorlevel 1 (
 echo Install Python 3.11 or newer for Windows x64 and enable PATH.
 goto error
)
if not exist "windows\tools\oneapi\Library\bin\icx.exe" goto setup
if not exist "windows\tools\oneapi\Library\lib\dnnl.lib" goto setup
if not exist "windows\vendor\include\igcl_api.h" goto setup
goto engine
:setup
echo Downloading the pinned Intel compiler packages and sensor header...
%PY% -B arclume.py setup || goto error
:engine
if not exist "windows\runtime\arclume.exe" (
 echo Building Arclume. First build may take over an hour.
 %PY% -B arclume.py build || goto error
)
if not exist "windows\runtime\arclume-count.exe" (
 call windows\count.cmd || goto error
)
%PY% -B arclume.py web --open %*
if errorlevel 1 goto error
exit /b 0
:error
echo See README.md for prerequisites and recovery.
pause
exit /b 1
