# Exercise only the dependency walker, without producing a Player distribution.
$ErrorActionPreference = 'Stop'
$source = Join-Path $PSScriptRoot '../package_player.ps1'
$errors = $null
$tokens = $null
$tree = [System.Management.Automation.Language.Parser]::ParseFile(
    (Resolve-Path $source).Path, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw $errors[0] }
foreach ($name in 'Get-ScenePackageReference', 'Get-ReferencedVfxAssets') {
    $function = $tree.Find({
        param($node)
        $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
            $node.Name -eq $name
    }, $true)
    . ([scriptblock]::Create($function.Extent.Text))
}

$root = Join-Path ([IO.Path]::GetTempPath()) ('plasma-' + [guid]::NewGuid().ToString('N'))
$dir = Join-Path $root 'fx/plasma'
$gas = Join-Path $dir 'gas.rtvfx'
$dem = Join-Path $dir 'dem.rtvfx'
$shot = [pscustomobject]@{type='vfx.spawn'; kind='plasma'}
$design = [pscustomobject]@{rules_v2=@([pscustomobject]@{actions=@($shot, $shot)})}
$AndroidAssetsOnly = $false
try {
    New-Item -ItemType Directory -Path $dir | Out-Null
    if (@(Get-ReferencedVfxAssets $design $root test).Count) { throw 'Missing clip fallback' }
    New-Item -ItemType File -Path $gas | Out-Null
    if ((Get-ReferencedVfxAssets $shot $root test).Source -ne $gas) { throw 'Gas only' }
    New-Item -ItemType File -Path $dem | Out-Null
    $items = @(Get-ReferencedVfxAssets $design $root test | Sort-Object -Property Path -Unique)
    if ($items.Count -ne 2 -or $dem -notin $items.Source -or $gas -notin $items.Source) {
        throw 'Incorrect dependencies'
    }
    $shot.kind = 'portal'
    if (@(Get-ReferencedVfxAssets $design $root test).Count) { throw 'Unexpected portal clips' }
    $shot.kind = 'plasma'
    $AndroidAssetsOnly = $true
    if (@(Get-ReferencedVfxAssets $design $root test).Count) { throw 'Unexpected Android clips' }
    'PASS plasma desktop references, optional fallback, deduplication and Android exclusion'
} finally {
    foreach ($path in $gas, $dem, $dir, (Join-Path $root 'fx'), $root) {
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path }
    }
}
