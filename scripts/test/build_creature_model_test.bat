@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "ROOT=%~dp0..\.."
set "SRC=%ROOT%\RayTrophiStudio\source"
set "OUT=%TEMP%\rt_creature_model"
if not exist "%OUT%" mkdir "%OUT%"
python -B "%~dp0creature_model_fixtures.py" "%OUT%" || exit /b 1
cl /nologo /std:c++20 /utf-8 /O2 /EHsc /MD /DNOMINMAX /DRT_GLTF_RIG_ONLY /MP3 ^
  /I"%SRC%\include" /I"%SRC%\..\external\cgltf" /Fo"%OUT%\\" /Fe"%OUT%\creature_model.exe" ^
  "%ROOT%\tests\creature_model.cpp" ^
  "%SRC%\src\Import\GltfDirectReader.cpp" ^
  "%SRC%\src\Fauna\Models\CreatureModel.cpp" ^
  "%SRC%\src\Fauna\Models\CreatureTexture.cpp" ^
  "%ROOT%\tests\creature_model_image.cpp" ^
  "%SRC%\src\Fauna\Models\CreatureLod.cpp" ^
  "%SRC%\src\Fauna\Models\CreaturePose.cpp" ^
  "%SRC%\src\Animation\NodeHierarchy.cpp" ^
  "%SRC%\src\Math\Matrix4x4.cpp" "%SRC%\src\Math\Vec3.cpp" || exit /b 1
"%OUT%\creature_model.exe" "%OUT%" || exit /b 1
