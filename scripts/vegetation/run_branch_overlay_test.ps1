# Compiles and runs the branch-handle reduction test. Does not build or start Studio.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$source = Join-Path $root 'RayTrophiStudio\source'
$out = Join-Path ([IO.Path]::GetTempPath()) ('raytrophi_branch_overlay_' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out | Out-Null
try {
    $exe = Join-Path $out 'vegetation_branch_overlay_test.exe'
    cl.exe /nologo /std:c++20 /O2 /EHsc /W4 /MD "/I$source\src\UI" `
        (Join-Path $root 'tests\vegetation_branch_overlay_test.cpp') "/Fo$out\overlay.obj" "/Fe$exe"
    if ($LASTEXITCODE -ne 0) { throw "Compilation failed. Outputs: $out" }
    & $exe
    exit $LASTEXITCODE
} finally {
    $target = (Resolve-Path -LiteralPath $out).Path
    $temp = (Resolve-Path -LiteralPath ([IO.Path]::GetTempPath())).Path
    if ((Split-Path $target -Parent).TrimEnd('\') -eq $temp.TrimEnd('\') -and
        (Split-Path $target -Leaf) -match '^raytrophi_branch_overlay_[a-f0-9]{32}$') {
        Remove-Item -LiteralPath $target -Recurse -Force
    }
}
