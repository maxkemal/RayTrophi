# Compiles and runs tests/vegetation_wood_test.cpp. Does not build or start Studio.
# Creates missing upstream dumps first; -Refresh recreates them all.
[CmdletBinding()]
param(
    [switch]$Refresh,
    [switch]$Candidates,
    [ValidateSet('Scots Pine', 'Weeping Willow')]
    [string[]]$Species = @('Scots Pine', 'Weeping Willow')
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$source = Join-Path $root 'RayTrophiStudio\source'
$local = Join-Path $root 'tests\vegetation_fixtures\local'

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio with x64 C++ tools not found' }
$node = Join-Path $vs 'MSBuild\Microsoft\VisualStudio\NodeJs\node.exe'
if (-not (Test-Path (Join-Path $local 'upstream\ptt'))) { throw 'Run: python scripts/vegetation/fetch_upstream.py' }

# Together the cases reach every ported branch of the wood code; the plain oak has no cut tips,
# root forks, extra shoots or partly smoothed trunk.
$cases = [ordered]@{
    oak_seed1        = @()
    oak_wood_seed99  = @('--seed', '99')
    oak_wood_tall    = @('--seed', '7', '--set', 'height=17', '--set', 'surfaceRoots=0.6', '--set', 'tipRadius=0.2',
                         '--set', 'trunkNoise=0.8', '--set', 'trunkSmooth=0.5', '--set', 'curveRes=1.4', '--set', 'ringRes=0.7',
                         '--set', 'barkTransition=0.3', '--set', 'lean=0.2')
    oak_wood_closeup = @('--seed', '12345', '--set', 'detail=closeup', '--set', 'height=4', '--set', 'trunkSmooth=0',
                         '--set', 'curveRes=0.5', '--set', 'surfaceRoots=1', '--set', 'scars=0', '--set', 'spread=0.15',
                         '--set', 'grainLean=0.3', '--set', 'grooveScale=0.6', '--set', 'forks=5', '--set', 'barkScale=1.7')
    oak_wood_sparse  = @('--seed', '500000', '--set', 'branches=4', '--set', 'forks=1', '--set', 'height=60',
                         '--set', 'radius=1.6', '--set', 'lean=-0.6', '--set', 'tipRadius=0.5', '--set', 'trunkNoise=2',
                         '--set', 'heightMode=natural', '--set', 'scars=1', '--set', 'flare=2')
}

# All oak cases run even when a single new species is selected.
if ($Species -contains 'Scots Pine') { $cases['pine_seed1'] = @('--species', 'Scots Pine', '--seed', '1') }
if ($Species -contains 'Weeping Willow') { $cases['willow_seed1'] = @('--species', 'Weeping Willow', '--seed', '1') }
if ($Candidates) {
    foreach ($seed in 1, 7, 42) {
        $cases["aleppo_seed$seed"] = @('--species', 'Aleppo Pine', '--seed', "$seed")
    }
}
$dumps = foreach ($name in $cases.Keys) {
    $dump = Join-Path $local $name
    if ($Refresh -or -not (Test-Path (Join-Path $dump 'limbs.bin'))) {
        # The default oak also serves the leaf and texture tests.
        $wood = if ($name -like 'aleppo_seed*' -or $name -in 'oak_seed1', 'pine_seed1', 'willow_seed1') { @() } else { @('--wood') }
        $options = $cases[$name]
        & $node (Join-Path $PSScriptRoot 'fixture.mjs') --name $name @wood @options | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Reference run failed: $name" }
    }
    $dump
}

$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
}
$env:VSLANG = '1033'

$out = Join-Path ([IO.Path]::GetTempPath()) ('raytrophi_vegetation_' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out | Out-Null
$exe = Join-Path $out 'vegetation_wood_test.exe'
$units = 'PttBark', 'PttCurve', 'PttGrow', 'PttNoise', 'PttLeaves', 'PttMaps', 'PttWood', 'Recipe', 'VegetationBuild' |
    ForEach-Object { "$source\src\Vegetation\$_.cpp" }
# Same floating-point options as the Studio project.
$profileFlags = @()
if ($Candidates) { $profileFlags += '/DRT_VEG_CANDIDATES' }
cl.exe @profileFlags /nologo /std:c++20 /O2 /arch:AVX2 /fp:precise /EHsc /W4 /MD /MP "/I$source\include" `
    (Join-Path $root 'tests\vegetation_wood_test.cpp') @units "/Fo$out\\" "/Fe$exe"
if ($LASTEXITCODE -ne 0) { throw "Compilation failed. Outputs: $out" }
& $exe @dumps
$code = $LASTEXITCODE
Remove-Item -LiteralPath $out -Recurse -Force
exit $code
