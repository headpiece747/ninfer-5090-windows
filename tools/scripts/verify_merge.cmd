@echo off
REM Full post-merge / pre-fingerprint verification chain across build/, build-test/, build-asan/,
REM compute-sanitizer, and fast gates. Run AFTER resolving conflicts and review findings so the
REM slow 8-lane GPU fingerprint + doc fold only needs to run ONCE after all C++ edits stabilize.
REM
REM Precondition: set NINFER_TEST_ARTIFACT to an explicit shipping .ninfer path, and stop any
REM running ninfer*.exe before invoking.
setlocal
set "REPO=%~dp0..\.."
for %%I in ("%REPO%") do set "REPO=%%~fI"
cd /d "%REPO%" || exit /b 1

if "%NINFER_TEST_ARTIFACT%"=="" (
    echo [ERROR] NINFER_TEST_ARTIFACT must be set to an explicit .ninfer path ^(e.g. path\to\qwen3_8_27b_nvfp4nvidia.v3.ninfer^)
    exit /b 1
)
if not exist "%NINFER_TEST_ARTIFACT%" (
    echo [ERROR] NINFER_TEST_ARTIFACT does not exist: %NINFER_TEST_ARTIFACT%
    exit /b 1
)

tasklist /FI "IMAGENAME eq ninfer-serve.exe" 2>nul | find /I "ninfer-serve.exe" >nul
if not errorlevel 1 (
    echo [ERROR] ninfer-serve.exe is still running; stop it before rebuilding or testing.
    exit /b 1
)

set "PY=%NINFER_PYTHON%"
if "%PY%"=="" set "PY=C:/vllm-env/Scripts/python.exe"

set "VCVARS="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
  for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VCVARS=%%I\VC\Auxiliary\Build\vcvars64.bat"
)
if not defined VCVARS set "VCVARS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"

echo === 1. BUILD RELEASE APPS ^(build/^) ===
call "%VCVARS%" >nul 2>&1 || exit /b 1
if not exist "%REPO%\build\CMakeCache.txt" (
    cmake -B build -S . -G Ninja ^
      -DCMAKE_CUDA_ARCHITECTURES=120a ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DPython3_EXECUTABLE="%PY%" || exit /b 1
)
cmake --build build --config Release -j || exit /b 1

echo === 2. BUILD AND RUN TEST SUITE ^(test_v3.cmd^) ===
set "TEST_LOG=%TEMP%\verify_merge_test_v3.log"
call "%REPO%\tools\scripts\test_v3.cmd" > "%TEST_LOG%" 2>&1
set "TEST_RC=%ERRORLEVEL%"
type "%TEST_LOG%"
if not "%TEST_RC%"=="0" exit /b %TEST_RC%

echo === 3. BASELINE GATE ^(check_test_baseline.py^) ===
"%PY%" tools\release\check_test_baseline.py --from-log "%TEST_LOG%" || exit /b 1

echo === 4. HOST ASAN SUBSET ^(test_v3_asan.cmd^) ===
call "%REPO%\tools\scripts\test_v3_asan.cmd" || exit /b 1

echo === 5. DEVICE COMPUTE-SANITIZER SUBSET ^(test_v3_compute_sanitizer.cmd^) ===
call "%REPO%\tools\scripts\test_v3_compute_sanitizer.cmd" || exit /b 1

echo === 6. RELEASE BINARY PROVENANCE CHECK ===
"%PY%" tools\release\check_lane_figures.py --serve build\apps\ninfer-serve.exe
set "LANE_RC=%ERRORLEVEL%"
if %LANE_RC% GEQ 2 (
    echo [FAIL] check_lane_figures.py failed with exit code %LANE_RC%.
    exit /b %LANE_RC%
)
if "%LANE_RC%"=="1" (
    echo [NEXT] ninfer-serve.exe hash changed; run ONCE now that C++ changes are complete:
    echo   "%PY%" tools\bench\lane_fingerprint.py
    echo   "%PY%" tools\release\fold_lane_figures.py --apply
    echo   "%PY%" tools\release\fold_doc_figures.py --apply
    echo   "%PY%" tools\release\make_launchers_v3.py
    echo   "%PY%" tools\release\check_profile_consistency.py
    echo   "%PY%" tools\release\check_lane_figures.py --serve build\apps\ninfer-serve.exe
    exit /b 0
)
echo [PASS] all verification suites and binary provenance checks passed.
