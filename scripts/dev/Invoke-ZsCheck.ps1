<#
Invoke-ZsCheck.ps1 - syntax/semantic check (cl.exe /Zs, no obj output) of source files
using the real Release|x64 compile flags read from the vcxproj files.

Usage:
  powershell -NoProfile -File scripts\dev\Invoke-ZsCheck.ps1 -Files src\Api\RtApiGame.cpp,src\Core\AppFrame.cpp -Config Both
  -Files   : .cpp paths, absolute or relative to RayTrophiStudio\source
  -Config  : Studio | Player | Both (default Both). A file not listed in the Player vcxproj is skipped for Player.
  Exit code 1 if any check FAILs. Temp .rsp files go to $env:TEMP. Uses the x64 toolchain via vcvars64.bat.
  Flags are derived from ClCompile (PreprocessorDefinitions, AdditionalIncludeDirectories,
  LanguageStandard, ExceptionHandling, ConformanceMode, OpenMP, AVX2, AdditionalOptions) and IncludePath.
#>
param(
    [Parameter(Mandatory = $true)][string[]]$Files,
    [ValidateSet('Studio', 'Player', 'Both')][string]$Config = 'Both',
    [int]$TimeoutSec = 600,
    [int]$MaxErrors = 3
)
$ErrorActionPreference = 'Stop'
$Files = @($Files | ForEach-Object { $_ -split ',' } | Where-Object { $_ })  # -File passes 'a,b' as one string
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$projDir = Join-Path $root 'RayTrophiStudio'
$srcDir = Join-Path $projDir 'source'

# ---- toolchain environment (x64) ----
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { throw 'Visual Studio with x64 C++ tools not found' }
$vcvars = Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat'
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
}
$env:VSLANG = '1033'  # English compiler messages (avoids OEM codepage mojibake)
$cl = (Get-Command cl.exe).Source

function Resolve-Macros([string]$s, [hashtable]$props) {
    for ($i = 0; $i -lt 8; $i++) {
        $n = [regex]::Replace($s, '\$\(([A-Za-z0-9_]+)\)', {
            param($m)
            $k = $m.Groups[1].Value
            if ($props.ContainsKey($k)) { $props[$k] }
            elseif (Test-Path "env:$k") { (Get-Item "env:$k").Value }
            else { '' }
        })
        if ($n -eq $s) { break }
        $s = $n
    }
    $s
}

function Test-Cond([string]$cond, [hashtable]$props) {
    if (-not $cond) { return $true }
    if ($cond -match "Platform\)'=='([^']+)'") { return $Matches[1] -eq 'Release|x64' }
    $c = Resolve-Macros $cond $props
    $c = $c -replace "Exists\('([^']*)'\)", '(Test-Path -LiteralPath ''$1'')'
    $c = $c -replace "'([^']*)'\s*==\s*'([^']*)'", '(''$1'' -eq ''$2'')'
    $c = $c -replace "'([^']*)'\s*!=\s*'([^']*)'", '(''$1'' -ne ''$2'')'
    $c = $c -replace '\band\b', '-and' -replace '\bor\b', '-or'
    try { [bool](Invoke-Expression $c) } catch { $false }
}

function Get-Flags([string]$vcxproj) {
    [xml]$x = Get-Content -LiteralPath $vcxproj -Raw
    $ns = New-Object Xml.XmlNamespaceManager($x.NameTable)
    $ns.AddNamespace('m', 'http://schemas.microsoft.com/developer/msbuild/2003')
    $props = @{ ProjectDir = $projDir.TrimEnd('\') + '\'; SolutionDir = $root.TrimEnd('\') + '\'; Configuration = 'Release'; Platform = 'x64' }
    foreach ($pg in $x.SelectNodes('//m:PropertyGroup', $ns)) {
        if ($pg.Label -eq 'Configuration') { continue }
        if (-not (Test-Cond $pg.GetAttribute('Condition') $props)) { continue }
        foreach ($p in $pg.ChildNodes) {
            if ($p.NodeType -ne 'Element') { continue }
            if (-not (Test-Cond $p.GetAttribute('Condition') $props)) { continue }
            $v = $p.InnerText
            if ($p.LocalName -eq 'IncludePath') { $props['IncludePath'] = (Resolve-Macros $v $props); continue }
            $props[$p.LocalName] = $v
        }
    }
    $cc = $null
    foreach ($g in $x.SelectNodes('//m:ItemDefinitionGroup', $ns)) {
        if ($g.GetAttribute('Condition') -match 'Release\|x64') { $cc = $g.ClCompile }
    }
    if (-not $cc) { throw "No Release|x64 ClCompile in $vcxproj" }
    $f = New-Object System.Collections.Generic.List[string]
    $f.Add('/nologo'); $f.Add('/Zs'); $f.Add('/utf-8')
    switch ($cc.LanguageStandard) { 'stdcpp20' { $f.Add('/std:c++20') } 'stdcpp17' { $f.Add('/std:c++17') } 'stdcpplatest' { $f.Add('/std:c++latest') } }
    if ($cc.ExceptionHandling -eq 'Sync' -or $cc.ExceptionHandling -eq 'true') { $f.Add('/EHsc') }
    if ($cc.ConformanceMode -eq 'true') { $f.Add('/permissive-') }
    if ($cc.OpenMPSupport -eq 'true') { $f.Add('/openmp') }
    if ($cc.EnableEnhancedInstructionSet -eq 'AdvancedVectorExtensions2') { $f.Add('/arch:AVX2') }
    foreach ($o in (Resolve-Macros $cc.AdditionalOptions $props) -split '\s+') { if ($o -and $o -ne '/FS' -and $o -notmatch '%\(') { $f.Add($o) } }
    foreach ($d in (Resolve-Macros $cc.PreprocessorDefinitions $props) -split ';') { if ($d -and $d -notmatch '%\(') { $f.Add("/D$d") } }
    $incs = @()
    $all = @((Resolve-Macros $cc.AdditionalIncludeDirectories $props) -split ';') + @($props['IncludePath'] -split ';')
    foreach ($i in $all) {
        if (-not $i -or $i -match '%\(') { continue }
        if (-not [IO.Path]::IsPathRooted($i)) { $i = Join-Path $projDir $i }
        try { $i = [IO.Path]::GetFullPath($i) } catch { continue }
        if ($incs -notcontains $i) { $incs += $i }
    }
    foreach ($i in $incs) { $f.Add("/I`"$i`"") }
    # compiled-file list (to skip files the project does not build)
    $items = @($x.SelectNodes('//m:ClCompile[@Include]', $ns) | ForEach-Object { [IO.Path]::GetFullPath((Join-Path $projDir $_.Include)).ToLowerInvariant() })
    [pscustomobject]@{ Flags = $f; Items = $items }
}

$cfgs = @()
if ($Config -in 'Studio', 'Both') { $cfgs += 'Studio' }
if ($Config -in 'Player', 'Both') { $cfgs += 'Player' }
$data = @{}
foreach ($c in $cfgs) { $data[$c] = Get-Flags (Join-Path $projDir "RayTrophi$c.vcxproj") }

$fail = 0; $rows = @()
foreach ($file in $Files) {
    $abs = if ([IO.Path]::IsPathRooted($file)) { $file } elseif (Test-Path (Join-Path $srcDir $file)) { Join-Path $srcDir $file } else { Join-Path $root $file }
    $abs = [IO.Path]::GetFullPath($abs)
    foreach ($c in $cfgs) {
        $d = $data[$c]
        if ($d.Items -notcontains $abs.ToLowerInvariant()) { $rows += "SKIP  $c  $file (not in $c vcxproj)"; continue }
        $rsp = Join-Path $env:TEMP ("zs_{0}_{1}.rsp" -f $c, [IO.Path]::GetFileNameWithoutExtension($abs))
        Set-Content -LiteralPath $rsp -Value (($d.Flags + "`"$abs`"") -join "`n") -Encoding utf8
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $job = Start-Job { param($cl, $rsp) & $cl "@$rsp" 2>&1 | Out-String } -ArgumentList $cl, $rsp
        if (-not (Wait-Job $job -Timeout $TimeoutSec)) { Stop-Job $job; Remove-Job $job -Force; $rows += "TIMEOUT $c $file (>${TimeoutSec}s)"; continue }
        $out = Receive-Job $job; Remove-Job $job
        $errs = @($out -split "`r?`n" | Where-Object { $_ -match ': (fatal )?error [A-Z]+\d+' })
        $status = if ($errs.Count -eq 0) { 'PASS' } else { $fail++; 'FAIL' }
        $rows += ("{0}  {1}  {2}  ({3:n0}s)" -f $status, $c, $file, $sw.Elapsed.TotalSeconds)
        $errs | Select-Object -First $MaxErrors | ForEach-Object { $rows += "      $($_.Trim())" }
    }
}
$rows | ForEach-Object { Write-Host $_ }
if ($fail) { exit 1 } else { exit 0 }
