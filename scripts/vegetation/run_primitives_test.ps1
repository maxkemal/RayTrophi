# Compiles and runs tests/vegetation_primitives_test.cpp. Does not build or start Studio.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$source = Join-Path $root 'RayTrophiStudio\source'

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio with x64 C++ tools not found' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
}
$env:VSLANG = '1033'

$out = Join-Path ([IO.Path]::GetTempPath()) ('raytrophi_vegetation_' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out | Out-Null
$exe = Join-Path $out 'vegetation_primitives_test.exe'
# Same floating-point options as the Studio project.
cl.exe /nologo /std:c++20 /O2 /arch:AVX2 /fp:precise /EHsc /W4 /MD /MP "/I$source\include" `
    (Join-Path $root 'tests\vegetation_primitives_test.cpp') `
    "$source\src\Vegetation\PttCurve.cpp" "$source\src\Vegetation\PttNoise.cpp" "$source\src\Vegetation\Recipe.cpp" `
    "/Fo$out\\" "/Fe$exe"
if ($LASTEXITCODE -ne 0) { throw "Compilation failed. Outputs: $out" }
& $exe (Join-Path $root 'tests\vegetation_fixtures')
$code = $LASTEXITCODE
Remove-Item -LiteralPath $out -Recurse -Force
exit $code
