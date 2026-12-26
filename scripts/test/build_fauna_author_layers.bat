@echo off
setlocal
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0..\.." || exit /b 1
set "SRC=RayTrophiStudio\source"
set "A=%SRC%\src\Fauna\Authoring"
set "OUT=%TEMP%\rt_codex_fauna_author_layers"
set "RAYTROPHI_FAUNA_CACHE=%OUT%\cache"
if not exist "%OUT%" mkdir "%OUT%"
set "FLAGS=/nologo /std:c++20 /utf-8 /O2 /EHsc /MD /DNOMINMAX /MP3 /I%SRC%\include /I%SRC%\src /I%SRC%\..\external\cgltf"
cl %FLAGS% /Fo"%OUT%\\" /Fe"%OUT%\mane.exe" tests\fauna_mane_cards_test.cpp ^
  %A%\CreatureRecipe.cpp %A%\SourceChecks.cpp %A%\BodySurface.cpp %A%\CreatureSkin.cpp ^
  %A%\QuadrupedFamily.cpp %A%\ArthropodFamily.cpp %A%\BirdFamily.cpp %A%\FishFamily.cpp ^
  %A%\AmphibianFamily.cpp %A%\ReptileFamily.cpp %A%\CreatureManeCards.cpp ^
  %SRC%\src\Hair\HairCards.cpp %SRC%\src\Math\Vec2.cpp %SRC%\src\Math\Vec3.cpp || exit /b 1
"%OUT%\mane.exe" || exit /b 1
cl %FLAGS% /DRT_GLTF_RIG_ONLY /DRT_FAUNA_STANDALONE_IMAGES /Fo"%OUT%\\" /Fe"%OUT%\bake.exe" ^
  tests\fauna_recipe_bake_test.cpp %A%\RecipeBake.cpp %A%\CreatureEditLayer.cpp %A%\CreatureGlb.cpp ^
  %SRC%\src\Import\GltfDirectReader.cpp %SRC%\src\Animation\NodeHierarchy.cpp ^
  %SRC%\src\Math\Matrix4x4.cpp %SRC%\src\Fauna\Models\CreatureModel.cpp ^
  %SRC%\src\Fauna\Models\CreatureTexture.cpp %SRC%\src\Fauna\Models\CreatureLod.cpp ^
  %SRC%\src\Fauna\Models\CreaturePose.cpp %SRC%\src\Fauna\Render\CreatureBakeCache.cpp ^
  %SRC%\src\Fauna\Render\CreatureModelBake.cpp "%OUT%\CreatureRecipe.obj" "%OUT%\SourceChecks.obj" ^
  "%OUT%\BodySurface.obj" "%OUT%\CreatureSkin.obj" "%OUT%\QuadrupedFamily.obj" ^
  "%OUT%\ArthropodFamily.obj" "%OUT%\BirdFamily.obj" "%OUT%\FishFamily.obj" ^
  "%OUT%\AmphibianFamily.obj" "%OUT%\ReptileFamily.obj" "%OUT%\CreatureManeCards.obj" ^
  "%OUT%\HairCards.obj" "%OUT%\Vec2.obj" "%OUT%\Vec3.obj" || exit /b 1
"%OUT%\bake.exe" || exit /b 1
