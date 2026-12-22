# Compiles and runs tests/vegetation_asset_test.cpp. Does not build or start Studio.
# Then reads the written asset back with check_asset.py. -Keep <folder> keeps the asset there.
[CmdletBinding()]
param([Alias('Candidates')][switch]$PineParity, [switch]$BroadleafParity, [switch]$OvalParity, [switch]$CompoundParity, [switch]$SpruceParity, [switch]$Refresh, [string]$Keep)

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
if ($PineParity) {
    foreach ($pine in 'Aleppo', 'Chinese', 'Slash', 'Japanese Red', 'Japanese White', 'Limber', 'Virginia') {
        foreach ($seed in 1, 7, 42) {
            $key = $pine.Replace(' ', '') + $seed
            $trees[$key] = "$pine Pine"
            $seeds[$key] = $seed
        }
    }
}
if ($BroadleafParity) {
    foreach ($species in 'Black Oak','Mongolian Oak','Southern Red Oak','Turkey Oak',
            'Humboldt Willow','Sweet Chestnut','White Willow','Pin Oak') {
        foreach ($seed in 1, 7, 42) {
            $key = $species.Replace(' ', '') + $seed
            $trees[$key] = $species
            $seeds[$key] = $seed
        }
    }
}
$ovalNames = @(
    'Gray Pine', 'Two-needle Pinyon', 'American Basswood', 'Siberian Elm',
    'Chestnut Oak', 'Kermes Oak', 'Portuguese Oak', 'Southern Live Oak',
    'Japanese Beech', 'American Beech', 'Sawtooth Oak', 'Fiddle-leaf Fig',
    'Balsam Poplar', 'Wych Elm', 'English Holly', 'Red Alder',
    'American Hornbeam', 'Sacred Fig',
    'Breadfruit', 'Grey Alder', 'Japanese Blue Oak', 'Japanese Hornbeam',
    'Karaka', 'Oriental Hackberry', 'South American Sapote', 'White Alder',
    'White Beam', 'White Stinkwood',
    'Camphor Tree', 'Chinese Tallow Tree', 'Fremont Cottonwood', 'Grey Willow',
    'Japanese Elm', 'Japanese Linden', 'Large-leaved Lime', 'Lombardy', 'Sal',
    'Silver Lime', 'Water Tupelo'
)
$ermanBirch = "Erman$([char]0x2019)s Birch"
$birchNames = @(
    'Silver Birch', 'Paper Birch', 'Downy Birch', 'River Birch', 'Gray Birch',
    $ermanBirch, 'Heart-leaved Paper Birch'
)
$selectedNames = @()
if ($SpruceParity) {
    $selectedNames += @(
        'Sitka Spruce', 'White Spruce', 'West Himalayan Spruce', 'Red Spruce',
        'Engelmann Spruce', 'Serbian Spruce', 'Oriental Spruce'
    )
}
if ($OvalParity) { $selectedNames += $ovalNames; $selectedNames += $birchNames }
if ($CompoundParity) {
    $selectedNames += @(
        'Carob', 'Neem', 'African Blackwood', 'Chinese Pistache',
        'Mopane', 'Sweet Thorn', 'Indian Rosewood', 'Wild Plum',
        'Honey Locust', 'Magonia pubescens', 'Crabwood', 'Tamarind',
        'Schinopsis brasiliensis', 'Mockernut Hickory',
        'Myracrodruon urundeuva', 'Tonka Bean Tree', 'African Mahogany',
        'Bigleaf Mahogany', 'Andean Cedar', 'Longan', 'Spanish Cedar',
        'South American Cedar', 'Loxopterygium huasango'
    )
}
if ($selectedNames.Count) {
    foreach ($species in $selectedNames) {
        foreach ($seed in 1, 7, 42) {
            $key = $species.Replace([string][char]0x2019, '').Replace(' ', '').Replace('-', '') + $seed
            $trees[$key] = $species
            $seeds[$key] = $seed
        }
    }
}
$edits = @{}
if ($CompoundParity) {
    $edits = [ordered]@{
        CedarEdit = @{ species = 'South American Cedar'; flare = 1.35; leafPairs = 6 }
        HuasangoEdit = @{ species = 'Loxopterygium huasango'; terminalLeaf = 'absent'; leafPairs = 4 }
        CrabwoodEdit = @{ species = 'Crabwood'; flare = 1.35; leafPairs = 6 }
        HickoryEdit = @{ species = 'Mockernut Hickory'; margin = 'entire'; terminalLeaf = 'absent' }
        CarobEdit = @{ species = 'Carob'; leafPairs = 1; terminalLeaf = 'present'; pinnae = 6 }
        NeemEdit = @{ species = 'Neem'; margin = 'entire'; terminalLeaf = 'absent'; needleRise = 0.3 }
        ThornEdit = @{ species = 'Sweet Thorn'; leafPairs = 3; pinnae = 12; terminalLeaf = 'present' }
        RosewoodEdit = @{ species = 'Indian Rosewood'; pinnae = 5; terminalLeaf = 'absent' }
    }
}
if ($SpruceParity) {
    $edits['HimalayanEdit'] = @{
        species = 'West Himalayan Spruce'; needleBundle = 2; needleRise = 0.45
    }
    $edits['OrientalEdit'] = @{
        species = 'Oriental Spruce'; leafPairs = 18; grooveScale = 1.4
    }
    $edits['SitkaEdit'] = @{
        species = 'Sitka Spruce'; leafPairs = 18; needleBundle = 2; needleRise = 0.45
    }
    $edits['WhiteEdit'] = @{
        species = 'White Spruce'; grooveScale = 1.4; leafWidth = 0.41; branches = 35
    }
}
if ($OvalParity) {
    $edits['SilverBirchEdit'] = @{
        species = 'Silver Birch'; margin = 'native'; droop = 0.72; peelAmount = 0
    }
    $edits['RiverBirchEdit'] = @{
        species = 'River Birch'; peelLift = 1.2; peelAmount = 0.75; branches = 25
    }
}
foreach ($key in $edits.Keys) {
    $trees[$key] = $edits[$key].species
}
$folders = @{}
function Get-SpeciesSlug([string]$species) {
    return $species.Replace([char]0x2019, '_').Replace(' ', '_').Replace('-', '_').ToLowerInvariant()
}
foreach ($tree in $trees.Keys) {
    $seed = 1
    $name = $tree.ToLowerInvariant() + '_seed1'
    if ($seeds.ContainsKey($tree)) {
        $seed = $seeds[$tree]
        $name = ($tree -replace '\d+$', '').ToLowerInvariant() + "_seed$seed"
        if ($ovalNames -contains $trees[$tree] -or $birchNames -contains $trees[$tree] -or !$trees[$tree].EndsWith(' Pine')) {
            $name = "$(Get-SpeciesSlug $trees[$tree])_seed$seed"
        }
    }
    $folders[$tree] = $name
    $dump = Join-Path $local $name
    $extra = @()
    if ($edits.Contains($tree)) {
        foreach ($field in $edits[$tree].Keys) {
            if ($field -ne 'species') {
                $extra += '--set', "$field=$($edits[$tree][$field])"
            }
        }
    }
    if ($extra.Count -or $Refresh -or -not (Test-Path (Join-Path $dump 'leaf.map.orm.bin'))) {
        & $node (Join-Path $PSScriptRoot 'fixture.mjs') --name $name --species $trees[$tree] --seed $seed @extra | Out-Null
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
$units += 'ScatterLodBuilder', 'ScatterLodSimplifier', 'ScatterLodCache' |
    ForEach-Object { "$source\src\Viewport\$_.cpp" }
# Same floating-point options as the Studio project.
cl.exe /nologo /std:c++20 /O2 /arch:AVX2 /fp:precise /EHsc /W4 /MD /MP "/I$source\include" `
    (Join-Path $root 'tests\vegetation_asset_test.cpp') @units "/Fo$out\\" "/Fe$exe"
if ($LASTEXITCODE -ne 0) { throw "Compilation failed. Outputs: $out" }
$asset = Join-Path $out 'asset'
New-Item -ItemType Directory -Path $asset | Out-Null
$testArgs = @($asset)
if ($SpruceParity) { $testArgs += '--spruce-parity' }
if ($CompoundParity) { $testArgs += '--compound-parity' }
if ($edits.Count) {
    $edits | ConvertTo-Json | Set-Content (Join-Path $asset 'tree_edits.json') -Encoding ascii
}
if ($OvalParity) { $testArgs += '--oval-parity' }
if ($PineParity) { $testArgs += '--pine-parity' }
if ($BroadleafParity) { $testArgs += '--broadleaf-parity' }
$previousLocal = $env:LOCALAPPDATA
try {
    $env:LOCALAPPDATA = $out
    & $exe @testArgs
    $code = $LASTEXITCODE
} finally {
    $env:LOCALAPPDATA = $previousLocal
}
$failed = @()
foreach ($tree in $trees.Keys) {
    $dump = Join-Path $local $folders[$tree]
    Write-Host "$($trees[$tree]) ($($folders[$tree]))"
    python (Join-Path $PSScriptRoot 'check_asset.py') $asset "Test_$tree" $dump
    if ($LASTEXITCODE -ne 0) {
        $failed += $folders[$tree]
        $code = $LASTEXITCODE
    }
}
Write-Host "Asset comparisons passed: $($trees.Count - $failed.Count)/$($trees.Count)"
if ($failed.Count) {
    Write-Host "Failed comparisons: $($failed -join ', ')"
}
if ($Keep) { Copy-Item -Path (Join-Path $asset 'Test_*.*') -Destination $Keep }
Remove-Item -LiteralPath $out -Recurse -Force
exit $code
