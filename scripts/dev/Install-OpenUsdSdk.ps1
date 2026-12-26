# Provision the development SDK only. The Studio reader is native C++.
param(
    [string]$Destination = "$env:LOCALAPPDATA\RayTrophi\SDK\openusd-26.08",
    [string]$Archive
)
$ErrorActionPreference = 'Stop'
$package = 'openusd-26.08-py311h3326abd_3'
$sha = '8b24b37522e57b3cd03e34877d0ba0fc77dafb35de3001fb1ca887ffc76b71c0'
$work = Join-Path $env:TEMP ("RayUsd-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
if (!$Archive) {
    $Archive = Join-Path $work "$package.conda"
    Invoke-WebRequest "https://conda.anaconda.org/conda-forge/win-64/$package.conda" -OutFile $Archive
}
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $Archive).Hash -ne $sha) {
    throw 'OpenUSD SDK checksum mismatch'
}
New-Item -ItemType Directory -Path $Destination -Force | Out-Null
tar.exe -xf $Archive -C $work
if ($LASTEXITCODE) { throw 'Cannot unpack the SDK archive' }
foreach ($part in 'pkg','info') {
    $entry = if ($part -eq 'pkg') { 'Library' } else { 'info/licenses' }
    tar.exe -xf (Join-Path $work "$part-$package.tar.zst") -C $Destination $entry
    if ($LASTEXITCODE) { throw 'Use bsdtar with zstd support to extract the SDK' }
}
Write-Output "Studio OpenUSD SDK installed in $Destination"
