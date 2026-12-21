# Compiles and runs tests/vegetation_asset_test.cpp. Does not build or start Studio.
# Then reads the written asset back with check_asset.py. -Keep <folder> keeps the asset there.
[CmdletBinding()]
param([switch]$Candidates, [switch]$Refresh, [string]$Keep)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$source = Join-Path $root 'RayTrophiStudio\source'
$local = Join-Path $root 'tests\vegetation_fixtures\local'

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio with x64 C++ tools not found' }
$node = Join-Path $vs 'MSBuild\Microsoft\VisualStudio\NodeJs\node.exe'
if (-not (Test-Path (Join-Path $local 'upstream\ptt'))) { throw 'Run: python scripts/vegetation/fetch_upstream.py' }

$trees = [ordered]@{ Oak = 'English Oak'; Pine = 'Scots Pine'; Willow = 'Weeping Willow' }
$seeds = @{}
if ($Candidates) {
    foreach ($pine in 'Aleppo', 'Chinese', 'Slash', 'Japanese Red', 'Japanese White', 'Limber', 'Virginia') {
        foreach ($seed in 1, 7, 42) {
            $key = $pine.Replace(' ', '') + $seed
            $trees[$key] = "$pine Pine"
            $seeds[$key] = $seed
        }
    }
}
$folders = @{}
foreach ($tree in $trees.Keys) {
    $seed = 1
    $name = $tree.ToLowerInvariant() + '_seed1'
    if ($seeds.ContainsKey($tree)) {
        $seed = $seeds[$tree]
        $name = ($tree -replace '\d+$', '').ToLowerInvariant() + "_seed$seed"
    }
    $folders[$tree] = $name
    $dump = Join-Path $local $name
    if ($Refresh -or -not (Test-Path (Join-Path $dump 'leaf.map.orm.bin'))) {
        & $node (Join-Path $PSScriptRoot 'fixture.mjs') --name $name --species $trees[$tree] --seed $seed | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Reference run failed: $name" }
    }
}

$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
}
$env:VSLANG = '1033'

$out = Join-Path ([IO.Path]::GetTempPath()) ('raytrophi_asset_' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out | Out-Null
$exe = Join-Path $out 'vegetation_asset_test.exe'
$units = 'PttBark', 'PttCurve', 'PttGrow', 'PttNoise', 'PttLeaves', 'PttMaps', 'PttWood', 'Recipe', 'VegetationAsset', 'VegetationBuild' |
    ForEach-Object { "$source\src\Vegetation\$_.cpp" }
# Same floating-point options as the Studio project.
$profileFlags = @()
if ($Candidates) { $profileFlags += '/DRT_VEG_CANDIDATES' }
cl.exe @profileFlags /nologo /std:c++20 /O2 /arch:AVX2 /fp:precise /EHsc /W4 /MD /MP "/I$source\include" `
    (Join-Path $root 'tests\vegetation_asset_test.cpp') @units "/Fo$out\\" "/Fe$exe"
if ($LASTEXITCODE -ne 0) { throw "Compilation failed. Outputs: $out" }
$asset = Join-Path $out 'asset'
New-Item -ItemType Directory -Path $asset | Out-Null
& $exe $asset
$code = $LASTEXITCODE
foreach ($tree in $trees.Keys) {
    $dump = Join-Path $local $folders[$tree]
    Write-Host $trees[$tree]
    python (Join-Path $PSScriptRoot 'check_asset.py') $asset "Test_$tree" $dump
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
}
if ($Keep) { Copy-Item -Path (Join-Path $asset 'Test_*.*') -Destination $Keep }
Remove-Item -LiteralPath $out -Recurse -Force
exit $code
