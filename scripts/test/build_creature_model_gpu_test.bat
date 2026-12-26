@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "ROOT=%~dp0..\.."
set "SRC=%ROOT%\RayTrophiStudio\source"
cd /d "%ROOT%" || exit /b 1
set "OUT=%TEMP%\rt_creature_model_gpu"
set "RAYTROPHI_FAUNA_CACHE=%OUT%\cache"
if not exist "%OUT%" mkdir "%OUT%"
python -B "%~dp0creature_model_fixtures.py" "%OUT%" || exit /b 1
python -B "%~dp0creature_model_texture_fixture.py" "%OUT%" || exit /b 1
if not defined MODEL_SRC set "MODEL_SRC=%SRC%\src\Fauna\Models"
if not defined MODEL_INC set "MODEL_INC=%SRC%\include"
cl /nologo /std:c++20 /utf-8 /O2 /EHsc /MD /DNOMINMAX /DRT_GLTF_RIG_ONLY /MP3 ^
  /I"%MODEL_INC%" /I"%SRC%\include" /I"%SRC%\src" /I"%SRC%\..\external\cgltf" /I"%VULKAN_SDK%\Include" ^
  /Fo"%OUT%\\" /Fe"%OUT%\creature_model_gpu.exe" ^
  "%ROOT%\tests\creature_model_gpu.cpp" "%SRC%\src\Import\GltfDirectReader.cpp" ^
  "%MODEL_SRC%\CreatureModel.cpp" "%SRC%\src\Fauna\Models\CreatureTexture.cpp" ^
  "%SRC%\src\Fauna\Models\CreatureLod.cpp" "%MODEL_SRC%\CreaturePose.cpp" ^
  "%SRC%\src\Fauna\Render\CreatureBakeCache.cpp" ^
  "%SRC%\src\Fauna\Authoring\CreatureRecipe.cpp" ^
  "%SRC%\src\Fauna\Authoring\CreatureGlb.cpp" ^
  "%SRC%\src\Fauna\Authoring\RecipeBake.cpp" ^
  "%SRC%\src\Fauna\Authoring\CreatureEditLayer.cpp" ^
  "%SRC%\src\Fauna\Authoring\CreatureManeCards.cpp" ^
  "%SRC%\src\Hair\HairCards.cpp" ^
  "%SRC%\src\Fauna\Authoring\SourceChecks.cpp" ^
  "%SRC%\src\Fauna\Authoring\BodySurface.cpp" ^
  "%SRC%\src\Fauna\Authoring\CreatureSkin.cpp" ^
  "%SRC%\src\Fauna\Authoring\QuadrupedFamily.cpp" ^
  "%SRC%\src\Fauna\Authoring\ArthropodFamily.cpp" ^
  "%SRC%\src\Fauna\Authoring\BirdFamily.cpp" ^
  "%SRC%\src\Fauna\Authoring\FishFamily.cpp" ^
  "%SRC%\src\Fauna\Authoring\AmphibianFamily.cpp" ^
  "%SRC%\src\Fauna\Authoring\ReptileFamily.cpp" ^
  "%SRC%\src\Fauna\Render\CreatureModelBake.cpp" "%SRC%\src\Fauna\Render\CreatureModelGpu.cpp" ^
  "%SRC%\src\Animation\NodeHierarchy.cpp" "%SRC%\src\Math\Matrix4x4.cpp" ^
  "%SRC%\src\Math\Vec3.cpp" "%VULKAN_SDK%\Lib\vulkan-1.lib" || exit /b 1
"%OUT%\creature_model_gpu.exe" "%OUT%" || exit /b 1
python -B -c "import sys,json; sys.path.insert(0,'scripts/test'); from rt_creature_models import validate; assert len(validate(json.load(open(sys.argv[1])))) == 3" "%OUT%\report.json" || exit /b 1
