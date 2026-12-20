# Read-only preview smoke test against an already running Studio.
$ErrorActionPreference = 'Stop'
Import-Module "$PSScriptRoot/RtIpc.psm1" -Force

function Get-PlantPreview([int]$Seed, [double]$Yaw) {
    $request = @{
        species = 'English Oak'
        parameters = @{ seed = $Seed }
        save = $false
        preview = @{ yaw = $Yaw; zoom = 1.0 }
    }
    $frame = Invoke-RtIpc vegetation.build $request
    if ($frame.asset -or $frame.objects -or $frame.stats.triangles -le 0 -or
        $frame.jpeg_hex -notmatch '^ffd8[0-9a-f]+ffd9$' -or $frame.jpeg_hex.Length % 2) {
        throw 'Invalid preview response'
    }
    return $frame
}

$before = (Invoke-RtIpc vegetation.list).assets | ConvertTo-Json -Depth 20 -Compress
$first = Get-PlantPreview 7 32
$second = Get-PlantPreview 7 110
$third = Get-PlantPreview 8 32
$again = Get-PlantPreview 7 32
if ($first.jpeg_hex -eq $second.jpeg_hex -or $first.jpeg_hex -eq $third.jpeg_hex -or
    $first.jpeg_hex -ne $again.jpeg_hex -or $first.stats.triangles -ne $second.stats.triangles) {
    throw 'Unexpected camera, seed or repeat result'
}
foreach ($key in 'zoom', 'yaw', 'unknown') {
    $request = @{ species = 'English Oak'; save = $false; preview = @{ $key = 999 } }
    $reply = Invoke-RtIpc vegetation.build $request -Raw
    if ($reply.field -ne "preview.$key") { throw "Missing error for $key" }
}
$after = (Invoke-RtIpc vegetation.list).assets | ConvertTo-Json -Depth 20 -Compress
if ($before -ne $after) { throw 'Plant library changed during preview' }
Write-Host 'ALL PASSED'
