# Run from a developer terminal. No running Studio or project asset directory is needed.
[CmdletBinding()]
param([switch]$Refresh)

$ErrorActionPreference = 'Stop'
foreach ($stage in 'wood', 'foliage', 'asset') {
    Write-Host "VEG1g $stage"
    & (Join-Path $PSScriptRoot "run_${stage}_test.ps1") -Refresh:$Refresh
    if ($LASTEXITCODE -ne 0) { throw "VEG1g $stage failed ($LASTEXITCODE)" }
}
Write-Host 'VEG1g ALL PASSED'
