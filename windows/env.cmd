@echo off
if not defined ARCLUME_ONEAPI set "ARCLUME_ONEAPI=%~dp0tools\oneapi"
set "ONE=%ARCLUME_ONEAPI%\Library"
if not exist "%ONE%\bin\icx.exe" (
 echo Intel toolkit missing. Run python arclume.py setup from the repository root.
 exit /b 1
)
if defined VSCMD_VER goto ready
set "WHEREVS=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%WHEREVS%" goto novs
for /f "usebackq tokens=*" %%i in (`"%WHEREVS%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "ARC_VS=%%i"
if not defined ARC_VS goto novs
call "%ARC_VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
:ready
set "PATH=%ONE%\bin;%ONE%\bin\compiler;%ARCLUME_ONEAPI%\bin;%PATH%"
set "LIB=%~dp0vendor\lib;%ONE%\lib;%LIB%"
set "INCLUDE=%~dp0vendor\include;%ONE%\include;%ONE%\include\sycl;%INCLUDE%"
set "PYTHONUTF8=1"
if not defined ARCLUME_PYTHON set "ARCLUME_PYTHON=python"
cd /d "%~dp0"
exit /b 0
:novs
echo Install VS 2022 Build Tools with Desktop development with C++ and the Windows SDK.
exit /b 1
