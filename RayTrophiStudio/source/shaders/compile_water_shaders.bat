@echo off
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
set "WATER_DIR=%SCRIPT_DIR%water"
set "OUT_SRC=%SCRIPT_DIR%"
set "OUT_REL=%SCRIPT_DIR%..\..\..\x64\Release\shaders\"

if not exist "%OUT_REL%" mkdir "%OUT_REL%"

set "GLSLANG=E:\RayTrophi_projesi\external_dependencies\1.3.275.0\Bin\glslangValidator.exe"
set "SPIRV_VAL=E:\RayTrophi_projesi\external_dependencies\1.3.275.0\Bin\spirv-val.exe"

if not exist "%GLSLANG%" (
    where glslangValidator >nul 2>&1 && set "GLSLANG=glslangValidator"
)
if not exist "%SPIRV_VAL%" (
    where spirv-val >nul 2>&1 && set "SPIRV_VAL=spirv-val"
)

rem --- Phase 2: Compute FFT & Jacobian foam shaders ---
for %%S in (water_fft_spectrum.comp water_fft_ifft.comp water_fft_combine.comp) do (
    call :build_shader "%%S" "%%~nS.spv" ""
    if errorlevel 1 exit /b 1
)

rem --- Phase 3: Unified Clipmap Vertex + Single-Layer Water (PC & Mobile) ---
call :build_shader "water_clipmap.vert" "water_clipmap_vert.spv" ""
if errorlevel 1 exit /b 1

call :build_shader "water_raster_slw.frag" "water_raster_slw_frag.spv" ""
if errorlevel 1 exit /b 1

call :build_shader "water_raster_slw.frag" "water_raster_slw_mobile_frag.spv" "-DWATER_MOBILE_TIER"
if errorlevel 1 exit /b 1

rem --- Phase 4: Active-Pixel 2D Shallow Water & Foam Advection ---
call :build_shader "water_swe_step.comp" "water_swe_step.spv" ""
if errorlevel 1 exit /b 1

call :build_shader "water_foam_update.comp" "water_foam_update.spv" ""
if errorlevel 1 exit /b 1

rem --- Phase 6: Underwater Meniscus, Fog, God Rays & Caustics ---
call :build_shader "water_underwater.comp" "water_underwater.spv" ""
if errorlevel 1 exit /b 1

rem --- Paket 4: River Ribbon & Waterfall (PC & Mobile) ---
call :build_shader "water_river.vert" "water_river_vert.spv" ""
if errorlevel 1 exit /b 1

call :build_shader "water_river.frag" "water_river_frag.spv" ""
if errorlevel 1 exit /b 1

call :build_shader "water_river.frag" "water_river_mobile_frag.spv" "-DWATER_MOBILE_TIER"
if errorlevel 1 exit /b 1

rem --- W3a: RT surface grid displacement (buffer device addresses: Vulkan 1.2) ---
call :build_shader "water_rt_displace.comp" "water_rt_displace.spv" "--target-env vulkan1.2"
if errorlevel 1 exit /b 1

echo [Water V4] All shaders compiled, validated, and deployed.
exit /b 0

:build_shader
set "SRC=%WATER_DIR%\%~1"
set "OUTNAME=%~2"
set "DEFINES=%~3"
set "SPV_SRC=%OUT_SRC%%OUTNAME%"
set "SPV_REL=%OUT_REL%%OUTNAME%"

echo [Water V4] Compiling %~1 -^> %OUTNAME% ...
"%GLSLANG%" -V %DEFINES% -I"%WATER_DIR%" "%SRC%" -o "%SPV_SRC%"
if errorlevel 1 (
    echo [ERROR] Failed to compile %~1 ^(%OUTNAME%^)
    exit /b 1
)

echo [Water V4] Validating %OUTNAME% ...
rem --scalar-block-layout: the RT displace shader writes a scalar vec3 BLAS vertex buffer
"%SPIRV_VAL%" --scalar-block-layout "%SPV_SRC%"
if errorlevel 1 (
    echo [ERROR] SPIR-V validation failed for %OUTNAME%
    exit /b 1
)

copy /Y "%SPV_SRC%" "%SPV_REL%" >nul
echo [Water V4] Deployed %OUTNAME%
exit /b 0
