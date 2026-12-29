@echo off
rem Dumps the C++ birds and compares them with the approved Python: names, weights, meshes and poses.
setlocal
cd /d "%~dp0..\.."
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set SRC=RayTrophiStudio\source
set OUT=%TEMP%\rt_bird_port
if not exist "%OUT%" mkdir "%OUT%"
set FLAGS=/nologo /std:c++20 /W3 /O2 /MP4 /EHsc /MD /DNOMINMAX /DRT_PCH_SKIP /I"%SRC%\include" /I"%SRC%\external"

cl %FLAGS% /Fo"%OUT%\\" /Fe"%OUT%\bird_dump.exe" ^
  "tests\bird_port_dump.cpp" ^
  "%SRC%\src\Animation\BirdBody.cpp" ^
  "%SRC%\src\Animation\BirdPose.cpp" ^
  "%SRC%\src\Animation\BodyCage.cpp" ^
  "%SRC%\src\Animation\RigMotionSolver.cpp" ^
  "%SRC%\src\Animation\RigTemplates.cpp" ^
  "%SRC%\src\Animation\RigBodyMotion.cpp" ^
  "%SRC%\src\Animation\RigAnatomy.cpp" ^
  "%SRC%\src\Animation\RigDrivenControls.cpp" ^
  "%SRC%\src\Animation\RigIK.cpp" ^
  "%SRC%\src\Animation\RigAimIK.cpp" ^
  "%SRC%\src\Animation\RigBindMath.cpp" ^
  "%SRC%\src\Animation\RigChainIK.cpp" ^
  "%SRC%\src\Animation\RigSplineIK.cpp" ^
  "%SRC%\src\Animation\RigJointRules.cpp" ^
  "%SRC%\src\Animation\RigPosePreview.cpp" ^
  "%SRC%\src\Animation\NodeHierarchy.cpp" ^
  "%SRC%\src\Math\Vec3.cpp" ^
  "%SRC%\src\Math\Matrix4x4.cpp" || exit /b 1

set BAD=0
for %%S in (crow hawk owl gull duck) do (
  echo == %%S
  "%OUT%\bird_dump.exe" %%S "%OUT%\%%S.json" && python scripts\character\check_bird_port.py "%OUT%\%%S.json" --species %%S || set BAD=1
)
exit /b %BAD%
