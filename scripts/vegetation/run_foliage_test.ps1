# Compiles and runs tests/vegetation_foliage_test.cpp. Does not build or start Studio.
# Creates missing upstream dumps first; -Refresh recreates them all.
[CmdletBinding()]
param([switch]$Candidates, [switch]$Refresh)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$source = Join-Path $root 'RayTrophiStudio\source'
$local = Join-Path $root 'tests\vegetation_fixtures\local'

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio with x64 C++ tools not found' }
$node = Join-Path $vs 'MSBuild\Microsoft\VisualStudio\NodeJs\node.exe'
if (-not (Test-Path (Join-Path $local 'upstream\ptt'))) { throw 'Run: python scripts/vegetation/fetch_upstream.py' }

# The plain oak; a young opposite-leaved oak in autumn; a tall tree whose extra shoots have their own
# leaf streams; a small tree with every blade shape control.
$cases = [ordered]@{
    pine_seed1       = @('--species', 'Scots Pine', '--seed', '1')
    willow_seed1     = @('--species', 'Weeping Willow', '--seed', '1')
    oak_seed1        = @()
    oak_leaf_autumn  = @('--seed', '99', '--set', 'autumn=0.55', '--set', 'arrangement=opposite', '--set', 'margin=double',
                         '--set', 'venation=marginal', '--set', 'leafAge=0.6', '--set', 'leafTwist=0.4', '--set', 'leafCup=0.2',
                         '--set', 'resolution=256', '--set', 'barkResolution=1024', '--set', 'organ=none')
    oak_leaf_tall    = @('--seed', '7', '--set', 'height=17', '--set', 'tipRadius=0.2', '--set', 'arrangement=whorled',
                         '--set', 'whorlSize=5', '--set', 'venation=forked', '--set', 'margin=spiny', '--set', 'apex=0.2',
                         '--set', 'splitTip=0.2', '--set', 'basalNotch=0.1', '--set', 'taper=0.3', '--set', 'asymmetry=0.1',
                         '--set', 'scars=0', '--set', 'lichen=0.9', '--set', 'autumn=0.2', '--set', 'lean=0.2')
    oak_leaf_shapes  = @('--seed', '12345', '--set', 'height=4', '--set', 'arrangement=alternate', '--set', 'margin=scalloped',
                         '--set', 'venation=palmate', '--set', 'veinWidth=1.8', '--set', 'leafWidth=0.5', '--set', 'leafBend=0.2',
                         '--set', 'leafRibs=9', '--set', 'leafLobes=6', '--set', 'lobeDepth=0.3', '--set', 'leafTeeth=20',
                         '--set', 'resolution=256', '--set', 'variation=1', '--set', 'forks=3')
}
if ($Candidates) {
    foreach ($seed in 1, 7, 42) {
        $cases["aleppo_seed$seed"] = @('--species', 'Aleppo Pine', '--seed', "$seed")
    }
}
$dumps = foreach ($name in $cases.Keys) {
    $dump = Join-Path $local $name
    if ($Refresh -or -not (Test-Path (Join-Path $dump 'leaf.map.orm.bin'))) {
        $options = $cases[$name]
        & $node (Join-Path $PSScriptRoot 'fixture.mjs') --name $name @options | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Reference run failed: $name" }
    }
    $dump
}

$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
}
$env:VSLANG = '1033'

$out = Join-Path ([IO.Path]::GetTempPath()) ('raytrophi_foliage_' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out | Out-Null
$exe = Join-Path $out 'vegetation_foliage_test.exe'
$units = 'PttBark', 'PttCurve', 'PttGrow', 'PttNoise', 'PttLeaves', 'PttMaps', 'PttWood', 'Recipe', 'VegetationBuild' |
    ForEach-Object { "$source\src\Vegetation\$_.cpp" }
# Same floating-point options as the Studio project.
$profileFlags = @()
if ($Candidates) { $profileFlags += '/DRT_VEG_CANDIDATES' }
cl.exe @profileFlags /nologo /std:c++20 /O2 /arch:AVX2 /fp:precise /EHsc /W4 /MD /MP "/I$source\include" `
    (Join-Path $root 'tests\vegetation_foliage_test.cpp') @units "/Fo$out\\" "/Fe$exe"
if ($LASTEXITCODE -ne 0) { throw "Compilation failed. Outputs: $out" }
& $exe @dumps
$code = $LASTEXITCODE
Remove-Item -LiteralPath $out -Recurse -Force
exit $code
