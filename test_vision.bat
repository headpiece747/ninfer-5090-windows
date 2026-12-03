@echo off
setlocal
call "%~dp0launcher_env.bat" verify_cli || exit /b 1
cd /d "%ROOT%"

if not exist "%ROOT%test_image.png" (
    call :create_image || exit /b 1
)

echo =======================================================
echo Testing Qwen 3.8 27B QUASAR QAT Vision Input (RTX 5090)
echo Mode: Multimodal Vision + FP8 KV Cache (262k) + MTP-4
echo =======================================================
echo Executable: %BIN%
echo Model:      %MODEL%
echo Image:      %ROOT%test_image.png
echo Messages:   %ROOT%test_vision_messages.json
echo.

"%BIN%" "%MODEL%" ^
  --messages "%ROOT%test_vision_messages.json" ^
  --max-tokens 128 ^
  %QUASAR_ARGS%

echo.
pause
exit /b 0

:create_image
if not defined PYTHON_EXE (
    echo [ERROR] Python 3.11+ not found to generate sample test image.
    exit /b 1
)
echo Generating sample test image using %PYTHON_EXE%...
"%PYTHON_EXE%" -c "import pathlib, struct, zlib; w=h=256; row=b'\x00'+bytes([20,40,160]*w); ihdr=struct.pack('>IIBBBBB',w,h,8,2,0,0,0); idat=zlib.compress(row*h); chunk=lambda t,d: struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d)&0xffffffff); pathlib.Path(r'%ROOT%test_image.png').write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',ihdr)+chunk(b'IDAT',idat)+chunk(b'IEND',b''))"
if errorlevel 1 exit /b 1
exit /b 0
