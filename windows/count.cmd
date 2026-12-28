@echo off
setlocal
cd /d "%~dp0"
call env.cmd
if errorlevel 1 exit /b 1
if not exist build mkdir build
if not exist runtime mkdir runtime
set "PRE=build\obj-spir64_gen\src_b-line_src"
cl.exe /nologo /std:c++20 /EHsc /MD /DNDEBUG /O2 /utf-8 /Isrc\src\b-line\include /Isrc\src\b-line\src\text\chat /Fo:build\count.obj /Fe:runtime\arclume-count.exe ..\arc\count.cpp %PRE%_text_tokenizer.obj %PRE%_text_unicode.obj %PRE%_util_json.obj %PRE%_text_chat_request.obj %PRE%_text_chat_template_qwen4.obj /link /OPT:REF
exit /b %errorlevel%
