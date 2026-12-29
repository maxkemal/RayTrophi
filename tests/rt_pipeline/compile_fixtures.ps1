param(
    [Parameter(Mandatory = $true)] [string] $OutputDirectory
)

$ErrorActionPreference = 'Stop'
$fixtureDirectory = Join-Path $PSScriptRoot 'fixtures'
$glslc = Get-Command glslc -ErrorAction SilentlyContinue
if ($null -eq $glslc) { throw 'glslc was not found on PATH.' }
$spirvVal = Get-Command spirv-val -ErrorAction SilentlyContinue
if ($null -eq $spirvVal) { throw 'spirv-val was not found on PATH.' }
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null

Get-ChildItem -LiteralPath $fixtureDirectory -File |
    Where-Object { $_.Extension -in @('.rgen', '.rmiss', '.rchit', '.rahit', '.rint', '.rcall') } |
    Sort-Object Name | ForEach-Object {
        $output = Join-Path $OutputDirectory ($_.Name + '.spv')
        & $glslc.Source $_.FullName -O --target-env=vulkan1.2 --target-spv=spv1.4 -o $output
        if ($LASTEXITCODE -ne 0) { throw "glslc failed for $($_.Name)" }
        & $spirvVal.Source --target-env vulkan1.2 $output
        if ($LASTEXITCODE -ne 0) { throw "spirv-val failed for $($_.Name)" }
        Write-Host "validated $($_.Name) -> $output"
    }
