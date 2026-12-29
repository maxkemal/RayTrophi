# Experimental output only. Production shaders stay untouched.
param([string]$ShaderDir = (Join-Path $PSScriptRoot '../../RayTrophiStudio/source/shaders'))
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $ShaderDir).Path
$work = Join-Path $env:TEMP ('rt_codex_vol1_' + [guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory -Path $work
$raw = Join-Path $work 'reference.spv'
$candidate = Join-Path $work 'candidate.spv'
$target = Join-Path $root 'volume_closesthit_vol1.spv'
try {
    $source = Join-Path $root 'volume_closesthit.rchit'
    & glslc --target-env=vulkan1.3 --target-spv=spv1.4 -O0 -I $root $source -o $raw
    if ($LASTEXITCODE) { throw 'Volume shader compilation failed' }
    $reference = Join-Path $root 'volume_closesthit.spv'
    if ((Get-FileHash $raw).Hash -ne (Get-FileHash $reference).Hash) {
        throw 'Source and production SPIR-V differ. Use the same source revision and SDK for A/B.'
    }
    # Avoid exhaustive inlining and preserve all descriptor slots, including
    # declarations unused by this entry point. No floating-point reassociation.
    $passes = @(
        '--target-env=vulkan1.3', '--scalar-block-layout', '--preserve-bindings',
        '--eliminate-dead-branches', '--eliminate-dead-functions',
        '--eliminate-local-single-block', '--eliminate-local-single-store',
        '--eliminate-dead-code-aggressive', '--eliminate-dead-inserts',
        '--eliminate-dead-variables', '--eliminate-dead-const', '--strip-debug', '--compact-ids'
    )
    & spirv-opt @passes $raw -o $candidate
    if ($LASTEXITCODE) { throw 'Volume candidate optimization failed' }
    $check = Join-Path $PSScriptRoot '../../tests/rt_pipeline/verify_volume_candidate.py'
    & python -B $check --reference $reference --candidate $candidate --intersection (Join-Path $root 'volume_intersection.spv')
    if ($LASTEXITCODE) { throw 'Volume candidate structural check failed' }
    Copy-Item -LiteralPath $candidate -Destination $target -Force
    if ((Get-FileHash $candidate).Hash -ne (Get-FileHash $target).Hash) { throw 'Copy failed' }
    Write-Output "VOL-1 ready: $target"
} finally {
    foreach ($file in @($raw, $candidate)) {
        if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file }
    }
    Remove-Item -LiteralPath $work
}
