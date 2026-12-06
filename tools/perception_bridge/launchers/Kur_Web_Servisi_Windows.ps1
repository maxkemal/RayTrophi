[CmdletBinding()]
param(
    [switch]$LanAccess,
    [int]$WebPort = 9710,
    [switch]$StartNow,
    [switch]$Uninstall,
    [string]$TaskName = 'RayTrophiPerceptionWeb'
)

$ErrorActionPreference = 'Stop'

function Resolve-ExistingPath {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Candidates
    )
    foreach ($candidate in $Candidates) {
        if ([string]::IsNullOrWhiteSpace($candidate)) {
            continue
        }
        $fullPath = [System.IO.Path]::GetFullPath($candidate)
        if (Test-Path -LiteralPath $fullPath -PathType Leaf) {
            return $fullPath
        }
    }
    return $null
}

function Get-PrimaryLanIp {
    try {
        $ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Stop |
            Where-Object {
                $_.IPAddress -ne '127.0.0.1' -and
                $_.IPAddress -notlike '169.254.*' -and
                $_.AddressState -eq 'Preferred'
            } |
            Sort-Object -Property InterfaceMetric
        if ($ips -and $ips.Count -gt 0) {
            return $ips[0].IPAddress
        }
    } catch {
        # Ignore and use placeholder below.
    }
    return '<ALGI_PC_LAN_IP>'
}

function Stop-RunningManagerProcesses {
    try {
        $procs = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -and $_.CommandLine -like '*multisensor*cli.py*manager*' -or ($_.CommandLine -like '*multisensor.cli*manager*') }
        foreach ($p in $procs) {
            Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
        }
    } catch {
        # Best-effort stop.
    }
}

if ([string]::IsNullOrWhiteSpace($TaskName)) {
    throw 'TaskName bos olamaz.'
}

$startupDir = [Environment]::GetFolderPath('Startup')
$shortcutPath = Join-Path $startupDir ($TaskName + '.lnk')

if ($Uninstall) {
    Stop-RunningManagerProcesses
    if (Test-Path -LiteralPath $shortcutPath) {
        Remove-Item -LiteralPath $shortcutPath -Force
    }
    try {
        $legacy = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        if ($null -ne $legacy) {
            Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
            Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
        }
    } catch {
        # Ignore non-admin scheduled task lookup.
    }
    Write-Host "[TAMAM] RayTrophi algilama web servisi kaldirildi: $shortcutPath"
    exit 0
}

if ($WebPort -lt 1 -or $WebPort -gt 65535) {
    throw "Gecersiz WebPort ($WebPort). 1..65535 araliginda olmalidir."
}

$scriptDir = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($scriptDir)) {
    $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
}
$parentDir = Split-Path -Parent $scriptDir

$pythonExe = Resolve-ExistingPath -Candidates @(
    (Join-Path $parentDir 'python\pythonw.exe'),
    (Join-Path $parentDir 'python\python.exe'),
    (Join-Path $parentDir '.venv\Scripts\pythonw.exe'),
    (Join-Path $parentDir '.venv\Scripts\python.exe')
)

if ($null -eq $pythonExe) {
    $cmdPythonW = Get-Command 'pythonw.exe' -ErrorAction SilentlyContinue
    if ($null -ne $cmdPythonW -and -not [string]::IsNullOrWhiteSpace($cmdPythonW.Source)) {
        $pythonExe = $cmdPythonW.Source
    } else {
        $pythonExe = 'pythonw.exe'
    }
}

$cliPath = Resolve-ExistingPath -Candidates @(
    (Join-Path $parentDir 'bridge\multisensor\cli.py'),
    (Join-Path $parentDir 'multisensor\cli.py')
)

if ($null -eq $cliPath) {
    throw "multisensor\cli.py bulunamadi ($parentDir altinda bridge\multisensor\cli.py veya multisensor\cli.py)."
}

$bindHost = if ($LanAccess) { '0.0.0.0' } else { '127.0.0.1' }
$workingDir = Split-Path -Parent (Split-Path -Parent $cliPath)
$taskArgs = "`"$cliPath`" manager --host $bindHost --web-port $WebPort"

if (-not (Test-Path -LiteralPath $startupDir)) {
    New-Item -ItemType Directory -Path $startupDir -Force | Out-Null
}

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $pythonExe
$shortcut.Arguments = $taskArgs
$shortcut.WorkingDirectory = $workingDir
$shortcut.WindowStyle = 7
$shortcut.Description = 'RayTrophi Perception Web Management Console (Local-LAN-only, No Disk Recording)'
$shortcut.Save()

$liveOk = $false
if ($StartNow) {
    Stop-RunningManagerProcesses
    Start-Process -FilePath $pythonExe -ArgumentList $taskArgs -WorkingDirectory $workingDir -WindowStyle Hidden | Out-Null
    $probeUrl = "http://127.0.0.1:$WebPort/api/node/status"
    $deadline = (Get-Date).AddSeconds(6)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -Uri $probeUrl -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $liveOk = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 200
        }
    }
    if (-not $liveOk) {
        throw "Web servisi baslatildi ancak $probeUrl yanit vermedi."
    }
}

$displayUrl = if ($LanAccess) {
    $lanIp = Get-PrimaryLanIp
    "http://${lanIp}:$WebPort"
} else {
    "http://127.0.0.1:$WebPort"
}

Write-Host '============================================================================'
Write-Host 'RayTrophi Algilama Web Yonetim Servisi (Windows Sessiz Arka Plan)'
Write-Host '============================================================================'
Write-Host "Kisayol    : $shortcutPath"
Write-Host "Python     : $pythonExe"
Write-Host "CLI        : $cliPath"
Write-Host "Dinleme    : ${bindHost}:$WebPort"
Write-Host "Web UI URL : $displayUrl"
if ($LanAccess) {
    Write-Host "Yerel URL  : http://127.0.0.1:$WebPort"
}
Write-Host 'Gizlilik   : Yalnizca yerel ag (LAN) politikasi etkindir; disk kaydi kapali'
Write-Host '             (kamera kareleri yalnizca bellekte islenir, diske yazilmaz).'
if (-not $StartNow) {
    Write-Host '[BILGI] Oturum acilisinda otomatik baslar. Simdi baslatmak icin -StartNow ekleyin.'
} else {
    Write-Host "[TAMAM] Web konsolu arka planda aktif: $displayUrl"
}
Write-Host '============================================================================'
