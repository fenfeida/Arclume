@echo off
setlocal
cd /d "%~dp0"
call env.cmd
if errorlevel 1 exit /b 1
if "%ARCLUME_PANEL%"=="1" if not exist count.cmd exit /b 1
if not defined ARCLUME_JOBS set "ARCLUME_JOBS=2"
for %%i in (logs build runtime) do if not exist %%i mkdir %%i
lib.exe /nologo /def:vendor\lib\ze_loader.def /machine:x64 /out:vendor\lib\ze_loader.lib || exit /b 1
icx.exe /nologo /std:c++20 /EHsc /MD /O2 -fsycl app\devices.cpp /Feruntime\devices.exe /link ze_loader.lib || exit /b 1
cl.exe /nologo /std:c++20 /EHsc /O2 /utf-8 /MD /DNOMINMAX /DWIN32_LEAN_AND_MEAN tools\sensor.cpp app\pair.cpp /Fo:build\ /Fe:runtime\sensor.exe /link dxgi.lib || exit /b 1
if /i "%~1"=="probe" exit /b 0
"%ARCLUME_PYTHON%" -B -u tools\build.py compile --target spir64_gen -j %ARCLUME_JOBS% || exit /b 1
if not "%ARCLUME_PANEL%"=="0" if exist count.cmd (
  call count.cmd || exit /b 1
)
if "%ARCLUME_DRIVER_IGC%"=="1" if exist build\igc-driver\ocloc.exe goto withdriver
"%ARCLUME_PYTHON%" -B -u tools\bundle.py all --binary arclume -j %ARCLUME_JOBS% --jobs %ARCLUME_JOBS%
exit /b %errorlevel%
:withdriver
"%ARCLUME_PYTHON%" -B -u tools\bundle.py all --binary arclume -j %ARCLUME_JOBS% --jobs %ARCLUME_JOBS% --local-igc "panel367|comm_wire"
exit /b %errorlevel%
