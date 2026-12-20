# Drives the plant generator in a running Studio: discovery, refusals, build, library round trip, scene placement.
# Writes one library asset ("Smoke Oak", replaced on every run); removes the scene object again unless -Keep is given.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/ipc/Test-VegetationBuild.ps1
param([switch]$Keep)
$ErrorActionPreference = 'Stop'
Import-Module "$PSScriptRoot/RtIpc.psm1" -Force
$script:failures = 0
function Check([bool]$ok, [string]$what) {
    if ($ok) { Write-Host "  ok    $what" } else { $script:failures++; Write-Host "  FAIL  $what" }
}
function Refused([string]$method, [hashtable]$params, [string]$field) {
    $reply = Invoke-RtIpc $method $params -Raw
    Check ($null -ne $reply.PSObject.Properties['error'] -and $reply.field -eq $field) "$method refuses, field '$field': $($reply.error)"
}
function Near([double]$a, [double]$b) { [Math]::Abs($a - $b) -lt 0.02 }

$placed = @()
try {
    Write-Host 'Discovery'
    $species = (Invoke-RtIpc vegetation.species).species
    Check ($species -contains 'English Oak') "species: $($species -join ', ')"
    $fields = (Invoke-RtIpc vegetation.parameters @{ species = 'English Oak' }).parameters
    Check ($fields.Count -gt 90) "$($fields.Count) parameters"

    Write-Host 'Refusals'
    Refused vegetation.parameters @{ species = 'No Such Tree' } 'species'
    Refused vegetation.build @{ species = 'English Oak'; parameters = @{ noSuchField = 1 }; save = $false } 'noSuchField'
    Refused vegetation.build @{ species = 'English Oak'; parameters = @{ seed = 'abc' }; save = $false } 'seed'
    Refused vegetation.build @{ species = 'English Oak'; parameters = @{ seed = $null; height = @(1, 2) }; save = 5 } 'save'
    Refused vegetation.add_to_scene @{ asset = '../Smoke Oak' } 'asset'
    $partial = $fields | Where-Object { $_.PSObject.Properties['choices'] -and $_.PSObject.Properties['available'] } | Select-Object -First 1
    if ($partial) {
        $closed = $partial.choices | Where-Object { $partial.available -notcontains $_ } | Select-Object -First 1
        Refused vegetation.build @{ species = 'English Oak'; parameters = @{ $partial.name = $closed }; save = $false } $partial.name
    } else { Check $false 'a choice that is not available yet' }

    Write-Host 'Build'
    $recipe = @{ seed = 7 }
    $dry = Invoke-RtIpc vegetation.build @{ species = 'English Oak'; parameters = $recipe; save = $false }
    Check ($null -eq $dry.PSObject.Properties['asset'] -and $dry.stats.leaves -gt 1000) "measured only: $($dry.stats.triangles) triangles, $($dry.stats.leaves) leaves, $($dry.stats.build_ms) ms"
    $at = @(5.0, 0.0, -3.0)
    $oak = Invoke-RtIpc vegetation.build @{ species = 'English Oak'; parameters = $recipe; name = 'Smoke Oak'; overwrite = $true; add_to_scene = $true; position = $at }
    $placed = @($oak.objects)
    Check ($oak.stats.triangles -eq $dry.stats.triangles) 'same recipe, same triangle count'
    Check ($oak.stats.file_bytes -gt 1000000) "$($oak.asset), $($oak.stats.file_bytes) bytes, written in $($oak.stats.write_ms) ms"
    Refused vegetation.build @{ species = 'English Oak'; parameters = $recipe; name = 'Smoke Oak' } 'name'

    Write-Host 'Library'
    $listed = (Invoke-RtIpc vegetation.list).assets | Where-Object { $_.asset -eq $oak.asset }
    Check ($null -ne $listed -and $listed.species -eq 'English Oak') 'listed'
    $stored = Invoke-RtIpc vegetation.recipe @{ asset = $oak.asset }
    Check ($stored.parameters.seed -eq 7 -and $stored.name -eq 'Smoke Oak') 'stored recipe'
    Check (@((Invoke-RtIpc scatter.list_assets) | Where-Object { $_.relative_path -like '*Smoke*Oak*.glb' -or $_.relative_path -eq $oak.asset }).Count -eq 1) 'visible to the scatter library'

    Write-Host 'Scene'
    Check ($placed.Count -ge 1) "objects: $($placed -join ', ')"
    $lo = @(1e30, 1e30, 1e30); $hi = @(-1e30, -1e30, -1e30); $triangles = 0; $materials = @()
    foreach ($name in $placed) {
        $info = Invoke-RtIpc scene.object_info @{ name = $name }
        $triangles += $info.triangles
        for ($i = 0; $i -lt 3; $i++) {
            $lo[$i] = [Math]::Min($lo[$i], $info.world_min[$i]); $hi[$i] = [Math]::Max($hi[$i], $info.world_max[$i])
        }
        $materials += @(Invoke-RtIpc material.of_object @{ object_name = $name })
    }
    Check ($triangles -eq $oak.stats.triangles) "$triangles triangles in the scene"
    $boundsOk = $true
    for ($i = 0; $i -lt 3; $i++) {
        $boundsOk = $boundsOk -and (Near $lo[$i] ($oak.stats.bounds_min[$i] + $at[$i])) -and (Near $hi[$i] ($oak.stats.bounds_max[$i] + $at[$i]))
    }
    Check $boundsOk "bounds match the generator ($($lo -join ' ') .. $($hi -join ' '))"
    $leaf = $materials | Where-Object { $_ -like '*Leaf*' } | Select-Object -First 1
    Check ($null -ne $leaf) "materials: $($materials -join ', ')"
    if ($leaf) { Check ((Invoke-RtIpc material.get_param @{ material_name = $leaf; param = 'alpha_cutout' }) -ne 0) 'leaf material is cut out, not blended' }
} finally {
    if (-not $Keep) { foreach ($name in $placed) { Invoke-RtIpc scene.delete @{ name = $name } -Raw | Out-Null } }
    Disconnect-RtIpc
}
if ($script:failures) { Write-Host "$script:failures FAILED"; exit 1 }
Write-Host 'ALL PASSED'
