<#
.SYNOPSIS
  Builds a self-contained RayTrophi Player folder (and optional zip) from the
  current Release output. The default is the public Player and its neutral scene.

.DESCRIPTION
  Layout of the package:
    RayTrophiPlayer.exe + the DLLs it actually loads (resolved with dumpbin)
    VC++ runtime DLLs (app-local, from the Visual Studio redist folder)
    shaders\                 Release shaders selected by player_shader_manifest.json
    assets\vfx\              Shared desktop VFX libraries
    scenes\<folder>\         .rtp + .rtp.bin + .rtp.shared + sidecars + <stem>_audio\
    player_scenes.json       scene list; F6 opens the game library
    licenses\                third-party notices
    redist\vc_redist.x64.exe fallback installer if app-local runtime is refused

  Not packaged on purpose:
    vulkan-1.dll             comes with the GPU driver
    Vulkan pipeline cache    keyed to GPU + driver version (VkPipelineCache
                             header); the target machine builds its own on the
                             first run. The Player's raster path does not use
                             the RT pipeline cache at all.
    CUDA/OptiX/OIDN/Embree/Python   Studio only; the Player does not link them.

.EXAMPLE
  .\scripts\package_player.ps1
  .\scripts\package_player.ps1 -Zip
  .\scripts\package_player.ps1 -Local -Zip
  .\scripts\package_player.ps1 -Local -Scenes 'path\to\game.rtp'
  .\scripts\package_player.ps1 -RoadValley -Zip      # Son Sinyal test package
#>
[CmdletBinding()]
param(
    # Scene order determines the order of cards in the library.
    [string[]]$Scenes,
    # Display names for the F6 list, same order as -Scenes. Empty = file name.
    [string[]]$SceneNames,
    [switch]$Local,
    # Son Sinyal - RoadValley, one scene, no camera runtime: dist\SonSinyal_RoadValley.
    [switch]$RoadValley,
    [string]$OutDir,
    [string]$ReleaseDir = 'x64\Release',
    [switch]$Zip,
    # Leave the scenes' embedded audio out (third-party clips without a
    # confirmed licence live there; see commit d1c1709a).
    [switch]$NoSceneAudio,
    [switch]$NoPerception,
    [switch]$ShaderInventoryOnly,
    [switch]$FaunaInventoryOnly,
    [switch]$ScenePreflightOnly,
    [switch]$AndroidAssetsOnly,
    [string]$ProfileRequest,
    [string]$ProfileRequestPath,
    [switch]$ReadProfileRequest,
    [string]$BridgePython = 'tools\perception_bridge\.venv\Scripts\python.exe',
    [string]$PoseModel = 'tools\perception_bridge\models\pose_landmarker.task'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$release = if ([IO.Path]::IsPathRooted($ReleaseDir)) { $ReleaseDir } else {
    Join-Path $repo $ReleaseDir
}
$release = [IO.Path]::GetFullPath($release)
$exe = Join-Path $release 'RayTrophiPlayer.exe'
$publicOutput = [IO.Path]::GetFullPath((Join-Path $repo 'dist\RayTrophiPlayerPublic'))
if ($RoadValley) {
    if ($PSBoundParameters.ContainsKey('Scenes') -or $PSBoundParameters.ContainsKey('SceneNames') -or
        $ReadProfileRequest -or $ProfileRequestPath -or $ProfileRequest) {
        throw '-RoadValley selects its own scene.'
    }
    $Local = $true
    $NoPerception = $true
    $Scenes = @('RayTrophiStudio\assets\scenes\son_sinyal_roadwalley\RoadValley.rtp')
    $SceneNames = @('Son Sinyal - RoadValley')
    if (-not $OutDir) { $OutDir = 'dist\SonSinyal_RoadValley' }
}
$profileRequested = $ReadProfileRequest -or $ProfileRequestPath -or
    $PSBoundParameters.ContainsKey('ProfileRequest')
$publicPackage = -not ($Local -or $profileRequested)
if ($publicPackage) {
    if ($PSBoundParameters.ContainsKey('Scenes') -or $PSBoundParameters.ContainsKey('SceneNames')) {
        throw 'Custom scenes require -Local. The public Player always ships the neutral sample.'
    }
    if (-not $OutDir) { $OutDir = $publicOutput }
    $Scenes = @('RayTrophiStudio\assets\scenes\default\neutral_sample.rtp')
    $SceneNames = @('Neutral Sample')
    $NoSceneAudio = $true
    $NoPerception = $true
} else {
    if (-not $OutDir) { $OutDir = 'dist\RayTrophiPlayer' }
    if (-not $RoadValley -and -not $PSBoundParameters.ContainsKey('Scenes')) {
        $Scenes = @(
            'RayTrophiStudio\assets\scenes\hidden-pictures\hidden_pictures_oval_toys.rtp',
            'RayTrophiStudio\assets\scenes\balon-bahcesi\park.rtp'
        )
        if (-not $PSBoundParameters.ContainsKey('SceneNames')) {
            $SceneNames = @('Gizli Resimler', ('Balon Bah{0}esi' -f [char]0x00E7))
        }
    }
}
$out = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $repo $OutDir }
$packageTarget = [IO.Path]::GetFullPath($out)
if ($publicPackage -and $packageTarget -ne $publicOutput) {
    throw 'The public Player output is dist/RayTrophiPlayerPublic.'
}
if (-not $publicPackage -and ($packageTarget -eq $publicOutput -or
    $packageTarget.StartsWith($publicOutput + '\', [StringComparison]::OrdinalIgnoreCase))) {
    throw 'The public Player output is reserved for the neutral package.'
}
$marker = '.raytrophi_player_package'
$dumpbin = $null
$warnings = New-Object System.Collections.Generic.List[string]
function Warn([string]$m) { $warnings.Add($m); Write-Warning $m }

function Get-PackageSha256([string]$Path) {
    $stream = [IO.File]::OpenRead($Path)
    try {
        $sha256 = [Security.Cryptography.SHA256]::Create()
        try {
            [BitConverter]::ToString($sha256.ComputeHash($stream)).Replace('-', '')
        } finally {
            $sha256.Dispose()
        }
    } finally {
        $stream.Dispose()
    }
}

function Test-SamePackageFile([IO.FileInfo]$Source, [string]$TargetPath) {
    $target = Get-Item -LiteralPath $TargetPath -ErrorAction SilentlyContinue
    return ($target -is [IO.FileInfo] -and $target.Length -eq $Source.Length -and
            (Get-PackageSha256 $target.FullName) -eq (Get-PackageSha256 $Source.FullName))
}

function Test-SamePackageTree([string]$SourcePath, [string]$TargetPath) {
    $sourceEntries = @(Get-ChildItem -LiteralPath $SourcePath -Recurse -Force)
    $targetEntries = @(Get-ChildItem -LiteralPath $TargetPath -Recurse -Force)
    if ($sourceEntries.Count -ne $targetEntries.Count) { return $false }
    foreach ($entry in $sourceEntries) {
        $relative = $entry.FullName.Substring($SourcePath.Length + 1)
        $targetEntry = Join-Path $TargetPath $relative
        if ($entry.PSIsContainer) {
            if (-not (Test-Path -LiteralPath $targetEntry -PathType Container)) { return $false }
        } elseif (-not (Test-SamePackageFile $entry $targetEntry)) {
            return $false
        }
    }
    return $true
}

function Assert-PublicPlayer([string]$Path) {
    if (-not $dumpbin) { throw 'dumpbin is required to verify a public Player build.' }
    $exports = & $dumpbin.FullName /nologo /exports $Path
    if ($LASTEXITCODE -ne 0 -or -not ($exports -match '\bRayTrophiPublicPlayerV1\s*$')) {
        throw 'Public package requires a new Player x64 Release build from a source tree without the private game module. Use -ReleaseDir to select that build.'
    }
}

$profileRoot = $null
$profile = $null
$profileIdentity = $null

function Test-IdentitySlug([string]$Value, [string]$Label) {
    if ([string]::IsNullOrEmpty($Value) -or $Value.Length -gt 64 -or
        $Value -cnotmatch '^[a-z0-9][a-z0-9._-]{0,63}\z' -or $Value.EndsWith('.')) {
        throw "$Label must be a lowercase ASCII slug (1-64 chars, no trailing dot)."
    }
}

function Get-IdentityPath([string]$Value, [string]$Label) {
    if ([string]::IsNullOrEmpty($Value) -or $Value.Length -gt 1024 -or
        [IO.Path]::IsPathRooted($Value) -or $Value -cnotmatch '\.rtp\z' -or
        $Value -match '[\\:*?"<>|\x00-\x1f]' -or $Value.Contains('//') -or
        $Value -match '[. ](/|$)' -or $Value.StartsWith('/')) {
        throw "$Label must be a portable relative .rtp path."
    }
    $Value
}

function Read-ProfileIdentity($Value) {
    if ($null -eq $Value) { return $null }
    if (-not $Value.PSObject.Properties['game_id'] -or
        -not $Value.PSObject.Properties['scenes']) {
        throw 'game_identity must contain only game_id and scenes.'
    }
    $propertyNames = @($Value.PSObject.Properties | ForEach-Object Name)
    if (@($propertyNames | Where-Object { $_ -notin @('game_id', 'scenes') }).Count -ne 0) {
        throw 'game_identity must contain only game_id and scenes.'
    }
    if ($Value.game_id -isnot [string] -or $Value.scenes -isnot [Array]) {
        throw 'game_identity.game_id must be a string and scenes must be an array.'
    }
    Test-IdentitySlug ([string]$Value.game_id) 'game_identity.game_id'
    $entries = @($Value.scenes)
    if ($entries.Count -lt 1 -or $entries.Count -gt 256) {
        throw 'game_identity.scenes requires 1 to 256 scenes.'
    }
    $seenIds = @{}
    $seenPaths = @{}
    $normalized = @()
    foreach ($entry in $entries) {
        if ($null -eq $entry -or -not $entry.PSObject.Properties['id'] -or
            -not $entry.PSObject.Properties['path']) {
            throw 'Each game_identity.scenes entry must contain only id and path.'
        }
        $entryProperties = @($entry.PSObject.Properties | ForEach-Object Name)
        if (@($entryProperties | Where-Object { $_ -notin @('id', 'path') }).Count -ne 0) {
            throw 'Each game_identity.scenes entry must contain only id and path.'
        }
        if ($entry.id -isnot [string] -or $entry.path -isnot [string]) {
            throw 'Each game_identity scene id and path must be strings.'
        }
        $id = [string]$entry.id
        $path = Get-IdentityPath ([string]$entry.path) 'game_identity scene path'
        Test-IdentitySlug $id 'game_identity scene id'
        if ($seenIds.ContainsKey($id)) { throw "Duplicate game_identity scene id: $id" }
        if ($seenPaths.ContainsKey($path)) { throw "Duplicate game_identity scene path: $path" }
        $seenIds[$id] = $true
        $seenPaths[$path] = $true
        $normalized += [ordered]@{ id = $id; path = $path }
    }
    [ordered]@{ game_id = [string]$Value.game_id; scenes = $normalized }
}
if ($ReadProfileRequest) {
    [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
    $ProfileRequest = [Console]::In.ReadToEnd()
    if (-not $ProfileRequest) { throw 'No build profile received from Studio.' }
}
if ($ProfileRequestPath) {
    [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
    $ProfileRequest = [IO.File]::ReadAllText([IO.Path]::GetFullPath($ProfileRequestPath),
        [Text.Encoding]::UTF8)
    if (-not $ProfileRequest) { throw 'Profile request file is empty.' }
}
if ($ProfileRequest) {
    $request = $ProfileRequest | ConvertFrom-Json
    if ($null -ne $request.game_identity) {
        $profileIdentity = Read-ProfileIdentity $request.game_identity
    }
    $Scenes = @($request.scenes)
    $SceneNames = @($request.title)
    if ($request.root) {
        $profileRoot = [IO.Path]::GetFullPath($request.root).TrimEnd('\') + '\'
        $profile = [ordered]@{ title = $request.title; version = $request.version }
        $Scenes = @($Scenes | ForEach-Object {
            if ([IO.Path]::IsPathRooted($_)) { throw "Profile scene must be relative: $_" }
            $path = [IO.Path]::GetFullPath((Join-Path $profileRoot $_))
            if (-not $path.StartsWith($profileRoot, [StringComparison]::OrdinalIgnoreCase)) {
                throw "Profile scene is outside the project folder: $_"
            }
            $path
        })
        $SceneNames = @()
    }
    if ($profileIdentity -and -not $profileRoot) {
        throw 'game_identity requires a profile root.'
    }
}
if ($AndroidAssetsOnly) {
    $androidScratch = [IO.Path]::GetFullPath((Join-Path $repo 'dist\android')) + '\'
    if (-not $profile -or $Zip -or -not $packageTarget.StartsWith(
            $androidScratch + '.profile-package-', [StringComparison]::OrdinalIgnoreCase) -or
        (Split-Path -Parent $packageTarget) -ne $androidScratch.TrimEnd('\') -or
        (Test-Path -LiteralPath $packageTarget)) {
        throw 'Android asset staging requires a profile and a new scratch folder under dist/android.'
    }
}

function Test-ExcludedRawMegascansPath([string]$Path) {
    if ([string]::IsNullOrWhiteSpace($Path)) { return $false }
    $normalized = $Path.Replace('/', '\')
    return ($normalized -match '(?i)(^|\\)bridgeKlasoru\\Downloaded(\\|$)' -or
            $normalized -match '(?i)(^|\\)megascans_raw(\\|$)')
}

function Add-StructuredCreditEntry([object]$Entry, [string]$SceneLabel, [System.Collections.Generic.List[object]]$Credits) {
    if ($null -eq $Entry) { return }
    if ($Entry -is [string]) {
        if (-not [string]::IsNullOrWhiteSpace($Entry)) {
            $Credits.Add([PSCustomObject]@{
                scene = $SceneLabel; source = ''; id = ''; title = $Entry.Trim()
                revision = ''; license = ''; attribution = $Entry.Trim()
            })
        }
        return
    }
    if ($Entry -isnot [System.Management.Automation.PSCustomObject]) { return }
    $props = $Entry.PSObject.Properties
    $src = if ($props['source']) { [string]$Entry.source } else { '' }
    $id = if ($props['id']) { [string]$Entry.id } else { '' }
    $title = if ($props['title']) { [string]$Entry.title } elseif ($props['name']) { [string]$Entry.name } else { '' }
    $rev = if ($props['revision']) { [string]$Entry.revision } else { '' }
    $lic = if ($props['license']) { [string]$Entry.license } else { '' }
    $attr = if ($props['attribution']) { [string]$Entry.attribution } elseif ($props['author']) { [string]$Entry.author } else { '' }
    if ([string]::IsNullOrWhiteSpace($id) -and [string]::IsNullOrWhiteSpace($title) -and
        [string]::IsNullOrWhiteSpace($attr) -and [string]::IsNullOrWhiteSpace($lic)) {
        return
    }
    $Credits.Add([PSCustomObject]@{
        scene = $SceneLabel; source = $src; id = $id; title = $title
        revision = $rev; license = $lic; attribution = $attr
    })
}

function Collect-AssetCreditNodes(
    [object]$Node,
    [string]$SceneLabel,
    [System.Collections.Generic.List[object]]$Credits,
    [System.Collections.Generic.List[string]]$Refs,
    [int]$Depth = 0
) {
    if ($null -eq $Node -or $Depth -gt 24) { return }
    if ($Node -is [array]) {
        foreach ($entry in $Node) {
            Collect-AssetCreditNodes $entry $SceneLabel $Credits $Refs ($Depth + 1)
        }
        return
    }
    if ($Node -is [string]) {
        if ($Node -match '(?i)\b(simready|CC-BY(?:-4\.0)?)\b') {
            [void]$Refs.Add("$SceneLabel`: $($Node.Trim())")
        }
        return
    }
    if ($Node -isnot [System.Management.Automation.PSCustomObject]) { return }
    $props = $Node.PSObject.Properties
    $hasDirectCredit = $false
    if (($props['license'] -and ([string]$Node.license) -match '(?i)CC-BY') -or
        ($props['source'] -and ([string]$Node.source) -match '(?i)^simready$') -or
        ($props['attribution'] -and ([string]$Node.attribution) -match '(?i)(simready|CC-BY)')) {
        Add-StructuredCreditEntry $Node $SceneLabel $Credits
        $hasDirectCredit = $true
    }
    foreach ($property in $props) {
        if ($property.Name -eq 'credits' -or $property.Name -eq 'asset_credits') {
            $val = $property.Value
            if ($val -is [array]) {
                foreach ($item in $val) { Add-StructuredCreditEntry $item $SceneLabel $Credits }
            } elseif ($null -ne $val) {
                Add-StructuredCreditEntry $val $SceneLabel $Credits
            }
            continue
        }
        if ($hasDirectCredit -and $property.Name -in @('source', 'id', 'title', 'name', 'revision', 'license', 'attribution', 'author')) {
            continue
        }
        Collect-AssetCreditNodes $property.Value $SceneLabel $Credits $Refs ($Depth + 1)
    }
}

function Write-AssetCreditsFile([object[]]$ScenePlans, [string]$OutputDir) {
    $credits = New-Object System.Collections.Generic.List[object]
    $refs = New-Object System.Collections.Generic.List[string]
    foreach ($plan in $ScenePlans) {
        Collect-AssetCreditNodes $plan.Document $plan.File $credits $refs 0
        $auxPath = "$($plan.Project).aux.json"
        if (Test-Path -LiteralPath $auxPath -PathType Leaf) {
            try {
                $auxDoc = Get-Content -LiteralPath $auxPath -Raw | ConvertFrom-Json
                Collect-AssetCreditNodes $auxDoc "$($plan.File).aux.json" $credits $refs 0
            } catch {
                Warn "Could not parse aux metadata for credits ($auxPath): $($_.Exception.Message)"
            }
        }
        foreach ($reference in $plan.References) {
            if ($reference.Path -match '(?i)(simready|CC-BY)') {
                [void]$refs.Add("$($plan.File): $($reference.Path)")
            }
        }
    }
    if ($credits.Count -eq 0 -and $refs.Count -eq 0) { return }

    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add('RayTrophi Player - Asset Credits & Attributions')
    $lines.Add('===============================================')
    $lines.Add('')

    $hasSimReadyOrCcBy = ($refs.Count -gt 0)
    foreach ($c in $credits) {
        if ($c.source -match '(?i)simready' -or $c.license -match '(?i)CC-BY' -or $c.attribution -match '(?i)(simready|CC-BY)') {
            $hasSimReadyOrCcBy = $true
            break
        }
    }
    if ($hasSimReadyOrCcBy) {
        $lines.Add('Creative Commons Attribution 4.0 (CC-BY-4.0) / NVIDIA SimReady References:')
        $lines.Add('  NVIDIA SimReady Assets (https://huggingface.co/datasets/nvidia/simready-assets) - CC-BY-4.0')
        $lines.Add('')
    }

    $seenCredits = @{}
    if ($credits.Count -gt 0) {
        $lines.Add('Asset Credit Entries:')
        foreach ($c in $credits) {
            $key = "{0}|{1}|{2}|{3}|{4}" -f $c.source, $c.id, $c.title, $c.license, $c.attribution
            if ($seenCredits.ContainsKey($key)) { continue }
            $seenCredits[$key] = $true
            $label = if (-not [string]::IsNullOrWhiteSpace($c.title)) { $c.title } elseif (-not [string]::IsNullOrWhiteSpace($c.id)) { $c.id } else { 'Asset' }
            if (-not [string]::IsNullOrWhiteSpace($c.id) -and $c.title -ne $c.id) {
                $label = "$label ($($c.id))"
            }
            $meta = New-Object System.Collections.Generic.List[string]
            if (-not [string]::IsNullOrWhiteSpace($c.source)) { $meta.Add("source: $($c.source)") }
            if (-not [string]::IsNullOrWhiteSpace($c.license)) { $meta.Add("license: $($c.license)") }
            if (-not [string]::IsNullOrWhiteSpace($c.revision)) { $meta.Add("revision: $($c.revision)") }
            if (-not [string]::IsNullOrWhiteSpace($c.attribution)) { $meta.Add("attribution: $($c.attribution)") }
            if (-not [string]::IsNullOrWhiteSpace($c.scene)) { $meta.Add("scene: $($c.scene)") }
            $suffix = if ($meta.Count -gt 0) { " [" + ($meta -join '; ') + "]" } else { '' }
            $lines.Add("  - $label$suffix")
        }
        $lines.Add('')
    }

    $seenRefs = @{}
    if ($refs.Count -gt 0) {
        $lines.Add('Detected SimReady / CC-BY References:')
        foreach ($r in $refs) {
            if ($seenRefs.ContainsKey($r)) { continue }
            $seenRefs[$r] = $true
            $lines.Add("  - $r")
        }
        $lines.Add('')
    }

    [IO.File]::WriteAllText((Join-Path $OutputDir 'ASSET_CREDITS.txt'),
        ($lines -join "`r`n"), (New-Object Text.UTF8Encoding($false)))
}

function Get-ScenePackageReference([string]$Root, [string]$Path, [string]$Label, [switch]$Vfx) {
    if ([IO.Path]::IsPathRooted($Path) -or $Path.Contains(':')) {
        throw "$Label must be scene-relative: $Path"
    }
    $rootPrefix = [IO.Path]::GetFullPath($Root).TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    $full = [IO.Path]::GetFullPath((Join-Path $Root $Path))
    if (-not $full.StartsWith($rootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "$Label escapes the scene folder: $Path"
    }
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "$Label is missing: $Path"
    }
    # Keep the VFX dependency inside its project even through directory junctions.
    $cursor = $full
    while ($Vfx) {
        $item = Get-Item -LiteralPath $cursor -Force -ErrorAction Stop
        if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "$Label traverses a reparse point: $Path"
        }
        $parent = Split-Path -Parent $cursor
        if ([string]::IsNullOrEmpty($parent) -or
            $parent.TrimEnd('\', '/') -eq $rootPrefix.TrimEnd('\', '/')) {
            break
        }
        $cursor = $parent
    }
    [PSCustomObject]@{ Path = $full.Substring($rootPrefix.Length); Source = $full }
}

function Get-ReferencedVfxAssets([object]$Node, [string]$Root, [string]$Label) {
    if ($null -eq $Node) { return }
    if ($Node -is [array]) {
        $index = 0
        foreach ($entry in $Node) {
            Get-ReferencedVfxAssets $entry $Root "$Label[$index]"
            $index++
        }
        return
    }
    if ($Node -isnot [System.Management.Automation.PSCustomObject]) { return }
    # VfxProjectile opens these optional desktop companions on contact.
    # Missing clips retain the runtime's procedural fallback.
    if (-not $AndroidAssetsOnly -and $Node.type -ceq 'vfx.spawn' -and $Node.kind -ceq 'plasma') {
        foreach ($clip in 'fx/plasma/gas.rtvfx', 'fx/plasma/dem.rtvfx') {
            if (Test-Path -LiteralPath (Join-Path $Root $clip) -PathType Leaf) {
                Get-ScenePackageReference $Root $clip "$Label.plasma" -Vfx
            }
        }
    }
    foreach ($property in $Node.PSObject.Properties) {
        if ($property.Name -eq 'cache_asset') {
            if ($property.Value -isnot [string] -or
                $property.Value.Length -gt 240 -or $property.Value.Contains('..') -or
                $property.Value -cnotmatch '^fx/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.rtvfx\z') {
                throw "$Label.cache_asset must be a project-relative fx/*.rtvfx path"
            }
            Get-ScenePackageReference $Root $property.Value "$Label.cache_asset" -Vfx
        }
        Get-ReferencedVfxAssets $property.Value $Root "$Label.$($property.Name)"
    }
}

function Get-ScenePackagePlan([string]$ProjectPath) {
    $rtp = if ([IO.Path]::IsPathRooted($ProjectPath)) { $ProjectPath } else { Join-Path $repo $ProjectPath }
    $rtp = [IO.Path]::GetFullPath($rtp)
    $src = Split-Path -Parent $rtp
    $file = Split-Path -Leaf $rtp
    $stem = [IO.Path]::GetFileNameWithoutExtension($file)
    foreach ($part in @($rtp, "$rtp.bin")) {
        if (-not (Test-Path -LiteralPath $part -PathType Leaf)) { throw "Scene part missing: $part" }
    }
    $document = Get-Content -LiteralPath $rtp -Raw | ConvertFrom-Json
    $sharedPath = "$rtp.shared"
    $shared = $null
    if (Test-Path -LiteralPath $sharedPath -PathType Leaf) {
        $shared = Get-Content -LiteralPath $sharedPath -Raw | ConvertFrom-Json
    } elseif ([string]$document.format_version -match '^([3-9]|[1-9][0-9]+)\.') {
        throw "Scene material and texture manifest missing: $sharedPath"
    }
    $distributionPath = Join-Path $src "$stem.distribution.json"
    $distribution = $null
    if (Test-Path -LiteralPath $distributionPath -PathType Leaf) {
        $distribution = Get-Content -LiteralPath $distributionPath -Raw | ConvertFrom-Json
        if ($distribution.schema -ne 1 -or -not $distribution.game_design.balloon_demo) {
            throw "Invalid scene distribution design: $distributionPath"
        }
        $design = [ordered]@{}
        foreach ($entry in $document.game_design.PSObject.Properties) {
            $design[$entry.Name] = $entry.Value
        }
        foreach ($key in @('balloon_demo', 'wet_paint', 'hidden_objects')) {
            $entry = $distribution.game_design.PSObject.Properties[$key]
            if ($entry) { $design[$key] = $entry.Value }
        }
        if (-not $design.Contains('version') -and $distribution.game_design.version) {
            $design['version'] = $distribution.game_design.version
        }
        $document | Add-Member -NotePropertyName game_design -NotePropertyValue ([PSCustomObject]$design) -Force
        $document | Add-Member -NotePropertyName project_name -NotePropertyValue $distribution.name -Force
        $document | Add-Member -NotePropertyName description -NotePropertyValue $distribution.description -Force
    }
    $references = @(
        if ($document.world.hdri_path) {
            if (Test-ExcludedRawMegascansPath $document.world.hdri_path) {
                Warn "$file skips raw Megascans path: $($document.world.hdri_path)"
            } else {
                Get-ScenePackageReference $src $document.world.hdri_path "$file HDRI"
            }
        }
        if ($document.world.advanced.env_overlay_path) {
            if (Test-ExcludedRawMegascansPath $document.world.advanced.env_overlay_path) {
                Warn "$file skips raw Megascans path: $($document.world.advanced.env_overlay_path)"
            } else {
                Get-ScenePackageReference $src $document.world.advanced.env_overlay_path "$file sky overlay"
            }
        }
        # Terrain binary heightmaps (.rthm), fallback PNG heightmaps and splatmaps.
        foreach ($terrain in $document.terrain_system.terrains) {
            if ($terrain.heightmap) {
                foreach ($hmFile in @($terrain.heightmap.binary_file, $terrain.heightmap.source_binary_file, $terrain.heightmap.file)) {
                    if ($hmFile -and (Test-Path -LiteralPath (Join-Path $src $hmFile) -PathType Leaf)) {
                        Get-ScenePackageReference $src $hmFile "$file terrain heightmap"
                    }
                }
            }
            if ($terrain.splatmap_file -and (Test-Path -LiteralPath (Join-Path $src $terrain.splatmap_file) -PathType Leaf)) {
                Get-ScenePackageReference $src $terrain.splatmap_file "$file terrain splatmap"
            }
        }
        # HUD icon widgets load scene-relative images at runtime (HudCanvas).
        foreach ($widget in $document.game_design.hud) {
            foreach ($icon in @($widget.icon, $widget.empty_icon)) {
                if ($icon) { Get-ScenePackageReference $src $icon "$file HUD icon / $($widget.id)" }
            }
        }
        # The Player decodes animated emission sources from their original relative paths.
        foreach ($display in $document.game_design.dynamic_textures) {
            if (-not $display.type -or $display.type -eq 'oscilloscope') { continue }
            $label = "$file dynamic texture / $($display.id)"
            if ($display.type -eq 'camera') { continue }
            if ($display.type -eq 'png_sequence') {
                if ($display.paths -isnot [array] -or $display.paths.Count -lt 1 -or
                    $display.paths.Count -gt 128) {
                    throw "$label requires an array of 1..128 PNG paths"
                }
                $mediaPaths = $display.paths
            } elseif ($display.type -in @('gif', 'mp4', 'sprite_sheet')) {
                if ($display.path -isnot [string]) { throw "$label requires a single file path" }
                $mediaPaths = @($display.path)
            } else {
                throw "$label has an unknown source type: $($display.type)"
            }
            $extension = switch ($display.type) {
                'gif' { '.gif'; break }
                'mp4' { '.mp4'; break }
                default { '.png' }
            }
            foreach ($mediaPath in $mediaPaths) {
                if ($mediaPath -isnot [string] -or [IO.Path]::GetExtension($mediaPath) -ne $extension -or
                    [Text.Encoding]::UTF8.GetByteCount($mediaPath) -gt 512 -or
                    $mediaPath -match '(^|[\\/])\.\.([\\/]|$)') {
                    throw "$label requires a scene-relative $extension file: $mediaPath"
                }
                $mediaReference = Get-ScenePackageReference $src $mediaPath $label
                $mediaBytes = (Get-Item -LiteralPath $mediaReference.Source).Length
                if ($mediaBytes -lt 1 -or $mediaBytes -gt 16MB) {
                    throw "$label requires a nonempty file of at most 16 MiB: $mediaPath"
                }
                $mediaReference
            }
        }
        foreach ($surface in $document.game_design.wet_paint.surfaces) {
            $picture = $surface.settings.reveal_picture
            if ($picture -and $picture -ne '@base') {
                Get-ScenePackageReference $src $picture "$file hidden picture / $($surface.object)"
            }
        }
        # VFX clips are project-relative dependencies.  Walk game_design rather
        # than assuming a fixed action/event nesting shape.
        Get-ReferencedVfxAssets $document.game_design $src "$file game_design"
        $textures = if ($shared) { $shared.textures } else { $document.textures }
        foreach ($texture in $textures) {
            if ($texture.mode -eq 'path') {
                if (-not $texture.path) { throw "$file texture $($texture.id) has no path" }
                if (Test-ExcludedRawMegascansPath $texture.path) {
                    Warn "$file skips raw Megascans path: $($texture.path)"
                    continue
                }
                Get-ScenePackageReference $src $texture.path "$file texture / $($texture.id)"
            }
        }
        if (-not $NoSceneAudio) {
            foreach ($asset in $document.audio.assets) {
                if ($asset.path) {
                    if (Test-ExcludedRawMegascansPath $asset.path) {
                        Warn "$file skips raw Megascans path: $($asset.path)"
                        continue
                    }
                    Get-ScenePackageReference $src $asset.path "$file audio / $($asset.id)"
                }
            }
        }
    ) | Sort-Object -Property Path -Unique
    $libraryPath = if ($profileRoot) {
        'scenes/' + $rtp.Substring($profileRoot.Length).Replace('\', '/')
    } else {
        "scenes/$(Split-Path -Leaf $src)/$file"
    }
    [PSCustomObject]@{
        Project = $rtp; Source = $src; File = $file; Stem = $stem
        LibraryPath = $libraryPath
        Document = $document; References = $references
        Distribution = $distribution; DistributionPath = $distributionPath
    }
}

function Get-PlayerLocaleFiles([string]$ProjectDirectory) {
    $root = Join-Path $ProjectDirectory 'assets/i18n'
    if ($publicPackage -or -not (Test-Path -LiteralPath $root)) {
        $root = Join-Path $repo 'RayTrophiStudio/assets/i18n'
    }
    $manifest = Join-Path $root 'locales.json'
    $registry = ConvertFrom-Json -InputObject ([IO.File]::ReadAllText($manifest))
    if ($registry.locales -isnot [array]) { throw "Invalid locale registry: $manifest" }
    $seen = @{}
    $manifest
    foreach ($entry in $registry.locales) {
        $code = $entry.code
        if ($code -isnot [string] -or $code -cnotmatch '\A[a-z]+(?:-[a-z]+)*\z' -or
            $code -eq 'locales' -or $seen.ContainsKey($code) -or
            $entry.name -isnot [string] -or [string]::IsNullOrWhiteSpace($entry.name)) {
            throw "Invalid or duplicate locale in ${manifest}: $code"
        }
        $seen[$code] = $true
        $file = Join-Path $root "$code.json"
        $raw = [IO.File]::ReadAllText($file)
        $catalog = ConvertFrom-Json -InputObject $raw
        if (-not $raw.TrimStart().StartsWith('{') -or $catalog -isnot [PSCustomObject] -or
            @($catalog.PSObject.Properties).Count -eq 0) {
            throw "Invalid locale catalog: $file"
        }
        foreach ($property in $catalog.PSObject.Properties) {
            if ($property.Value -isnot [string]) {
                throw "Expected translated text for $($property.Name) in $file"
            }
        }
        $file
    }
    if (-not $seen.ContainsKey('en')) { throw "Missing English fallback in $manifest" }
}

function Get-FaunaModelPlan([string]$RepoRoot, [bool]$IsPublic) {
    # Explicit hand-maintained lists (never inferred): public packages ship only first-party models.
    $publicFaunaModels = [System.Collections.Generic.HashSet[string]]::new(
        [StringComparer]::OrdinalIgnoreCase)
    foreach ($name in @(
        'bee.glb', 'bee_lod1.glb', 'bee_lod2.glb',
        'butterfly.glb', 'butterfly_lod1.glb', 'butterfly_lod2.glb',
        'dragonfly.glb', 'dragonfly_lod1.glb', 'dragonfly_lod2.glb',
        'grasshopper.glb', 'grasshopper_lod1.glb', 'grasshopper_lod2.glb',
        'ladybug.glb', 'ladybug_lod1.glb', 'ladybug_lod2.glb'
    )) { [void]$publicFaunaModels.Add($name) }

    $thirdPartyFaunaModels = [System.Collections.Generic.HashSet[string]]::new(
        [StringComparer]::OrdinalIgnoreCase)
    foreach ($name in @(
        'fox.glb',
        'hummingbird.glb', 'hummingbird_lod1.glb', 'hummingbird_lod2.glb',
        'red_deer.glb', 'red_deer_female.glb',
        'roe_deer.glb',
        'sparrow.glb', 'sparrow_lod1.glb', 'sparrow_lod2.glb',
        'wolf.glb'
    )) { [void]$thirdPartyFaunaModels.Add($name) }

    $modelsDir = Join-Path $RepoRoot 'RayTrophiStudio\assets\fauna\models'
    $included = New-Object System.Collections.Generic.List[object]
    $excluded = New-Object System.Collections.Generic.List[object]
    if (Test-Path -LiteralPath $modelsDir) {
        $files = @(Get-ChildItem -LiteralPath $modelsDir -File | Sort-Object Name)
        foreach ($f in $files) {
            if (-not $IsPublic) {
                $included.Add($f)
            } elseif ($publicFaunaModels.Contains($f.Name)) {
                $included.Add($f)
            } elseif ($thirdPartyFaunaModels.Contains($f.Name)) {
                $excluded.Add([PSCustomObject]@{ name = $f.Name; reason = 'third-party' })
            } else {
                throw "Unclassified fauna model in public package: $($f.Name). Add it explicitly to `$publicFaunaModels or `$thirdPartyFaunaModels."
            }
        }
        if ($IsPublic) {
            foreach ($expected in $publicFaunaModels) {
                $found = $false
                foreach ($f in $included) {
                    if ($f.Name.Equals($expected, [StringComparison]::OrdinalIgnoreCase)) { $found = $true; break }
                }
                if (-not $found) {
                    throw "Required public fauna model missing: $expected"
                }
            }
        }
    }
    $mode = if ($IsPublic) { 'public' } else { 'local' }
    return [PSCustomObject]@{
        Mode = $mode
        Included = $included.ToArray()
        Excluded = $excluded.ToArray()
    }
}

$faunaModelPlan = Get-FaunaModelPlan -RepoRoot $repo -IsPublic $publicPackage
if ($FaunaInventoryOnly) {
    $speciesJsons = New-Object System.Collections.Generic.List[string]
    foreach ($faunaKind in 'insects', 'animals', 'birds', 'fish') {
        $faunaSource = Join-Path $repo "RayTrophiStudio\assets\fauna\$faunaKind"
        if (Test-Path -LiteralPath $faunaSource) {
            foreach ($jf in @(Get-ChildItem -LiteralPath $faunaSource -Filter '*.json' -File | Sort-Object Name)) {
                $speciesJsons.Add("assets/fauna/$faunaKind/$($jf.Name)")
            }
        }
    }
    if ($publicPackage -and $faunaModelPlan.Excluded.Count -gt 0) {
        $excludedNames = ($faunaModelPlan.Excluded | ForEach-Object { $_.name }) -join ', '
        Write-Host "Fauna public package excludes third-party models ($($faunaModelPlan.Excluded.Count)): $excludedNames"
    }
    [PSCustomObject]@{
        mode = $faunaModelPlan.Mode
        species_json_count = $speciesJsons.Count
        models_included = @($faunaModelPlan.Included | ForEach-Object { "assets/fauna/models/$($_.Name)" })
        models_excluded = @($faunaModelPlan.Excluded)
    } | ConvertTo-Json -Depth 4
    return
}

if (-not $ShaderInventoryOnly) {
    if ($Scenes.Count -lt 1) { throw 'At least one scene is required.' }
    $scenePlans = @($Scenes | ForEach-Object { Get-ScenePackagePlan $_ })
    $localeOwner = $scenePlans[0].Source
    if ($profileRoot -and (Test-Path -LiteralPath (Join-Path $profileRoot 'assets/i18n'))) {
        $localeOwner = $profileRoot
    }
    $localeFiles = @(Get-PlayerLocaleFiles $localeOwner)
    if ($publicPackage) {
        $sample = $scenePlans[0]
        if ($sample.Distribution -or $sample.References.Count -gt 0 -or $sample.Document.game_design -or
            $sample.Document.audio) {
            throw 'The public sample must be self-contained and contain only neutral scene data.'
        }
    }
    $seenPaths = @{}
    $seenFolders = @{}
    foreach ($plan in $scenePlans) {
        if ($seenPaths.ContainsKey($plan.LibraryPath)) {
            throw "Scene package destination collision: $($plan.LibraryPath), $($seenPaths[$plan.LibraryPath]), $($plan.Project)"
        }
        $seenPaths[$plan.LibraryPath] = $plan.Project
        $folder = Split-Path -Parent $plan.LibraryPath
        if ($seenFolders.ContainsKey($folder) -and $seenFolders[$folder] -ne $plan.Source) {
            throw "Scene package folder collision: $folder, $($seenFolders[$folder]), $($plan.Source)"
        }
        $seenFolders[$folder] = $plan.Source
    }
    $packagedIdentity = $null
    if ($profileIdentity) {
        $ownerPlan = $scenePlans[0]
        $ownerRoot = [IO.Path]::GetFullPath($ownerPlan.Source).TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
        $profileScenePaths = @{}
        foreach ($scenePath in $Scenes) {
            $profileScenePaths[[IO.Path]::GetFullPath($scenePath)] = $true
        }
        $identityScenes = @()
        foreach ($identityScene in $profileIdentity.scenes) {
            $identityPath = [IO.Path]::GetFullPath((Join-Path $ownerPlan.Source $identityScene.path))
            if (-not $identityPath.StartsWith($ownerRoot, [StringComparison]::OrdinalIgnoreCase)) {
                throw "game_identity scene path escapes the owner RTP directory: $($identityScene.path)"
            }
            if (-not $profileScenePaths.ContainsKey($identityPath)) {
                throw "game_identity scene is not in the packaged profile: $($identityScene.path)"
            }
            $identityScenes += [ordered]@{ id = $identityScene.id; source = $identityPath }
        }
        if ($identityScenes.Count -ne $scenePlans.Count) {
            throw 'game_identity.scenes must cover each packaged profile scene exactly once.'
        }
        foreach ($plan in $scenePlans) {
            if (@($identityScenes | Where-Object { $_.source -eq $plan.Project }).Count -ne 1) {
                throw "Packaged profile scene is missing or duplicated in game_identity: $($plan.Project)"
            }
        }
        $identityOutputScenes = @()
        foreach ($identityScene in $identityScenes) {
            $matchingPlan = $scenePlans | Where-Object { $_.Project -eq $identityScene.source } |
                Select-Object -First 1
            $identityOutputScenes += [ordered]@{
                id = $identityScene.id
                path = $matchingPlan.LibraryPath
            }
        }
        $packagedIdentity = [ordered]@{
            game_id = $profileIdentity.game_id
            scenes = $identityOutputScenes
        }
        $ownerDesign = [ordered]@{}
        foreach ($entry in $ownerPlan.Document.game_design.PSObject.Properties) {
            $ownerDesign[$entry.Name] = $entry.Value
        }
        $ownerDesign.game_identity = [ordered]@{
            game_id = $profileIdentity.game_id
            scenes = @($profileIdentity.scenes | ForEach-Object {
                [ordered]@{ id = $_.id; path = $_.path }
            })
        }
        $ownerPlan.Document | Add-Member -NotePropertyName game_design -NotePropertyValue ([PSCustomObject]$ownerDesign) -Force
    }
    if ($profile) {
        foreach ($plan in $scenePlans) {
            foreach ($rule in $plan.Document.game_design.rules_v2) {
                foreach ($action in $rule.actions) {
                    if ($action.type -ne 'scene.load') { continue }
                    if (-not $action.path -or [IO.Path]::IsPathRooted($action.path)) {
                        throw "$($plan.File) rule '$($rule.id)' must load a relative RTP path"
                    }
                    $target = [IO.Path]::GetFullPath((Join-Path $plan.Source $action.path))
                    if ($target -notin $Scenes) {
                        throw "$($plan.File) rule '$($rule.id)' loads a scene outside the profile: $($action.path)"
                    }
                }
            }
        }
    }
    if ($ScenePreflightOnly) {
        $scenePlans | ForEach-Object {
            [PSCustomObject]@{
                project = $_.Project; destination = $_.LibraryPath
                references = @($_.References | ForEach-Object Path)
                game_design_fields = if ($_.Document.game_design) {
                    @($_.Document.game_design.PSObject.Properties | ForEach-Object Name)
                } else { @() }
            }
        } | ConvertTo-Json -Depth 5
        return
    }
}

$shaderDirectory = Join-Path $release 'shaders'
$vfxAssetDirectory = Join-Path $release 'assets\vfx'
$shaderManifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'player_shader_manifest.json') -Raw |
    ConvertFrom-Json
$shaderGroups = @{}
foreach ($classification in @('required', 'conditional')) {
    foreach ($group in $shaderManifest.$classification.PSObject.Properties) {
        foreach ($name in $group.Value) {
            if ($shaderGroups.ContainsKey($name) -or $name -in $shaderManifest.studioOnly) {
                throw "Conflicting Player shader classification: $name"
            }
            $shaderGroups[$name] = "$classification/$($group.Name)"
            if ($classification -eq 'required' -and
                -not (Test-Path -LiteralPath (Join-Path $shaderDirectory $name) -PathType Leaf)) {
                throw "Required Player shader missing from Release: $name"
            }
        }
    }
}
$shaderFiles = @(Get-ChildItem -LiteralPath $shaderDirectory -File | Sort-Object Name)
function Test-SharedVfxLibrary([System.IO.FileInfo]$File) {
    if ($File.Extension -ne '.rtvfx') { return $true }
    $magic = switch ($File.Name) {
        'transient_vfx.rtvfx' { 'RTVFX002' }
        'transient_vfx_library.rtvfx' { 'RTVFX003' }
        default { return $false }
    }
    $stream = $File.OpenRead()
    try {
        $bytes = [byte[]]::new(8)
        if ($stream.Read($bytes, 0, 8) -ne 8 -or
            [Text.Encoding]::ASCII.GetString($bytes) -cne $magic) {
            throw "Invalid shared VFX library: $($File.FullName)"
        }
        return $true
    } finally {
        $stream.Dispose()
    }
}
$playerShaderFiles = @($shaderFiles | Where-Object {
    $_.Name -notin $shaderManifest.studioOnly -and $_.Extension -ne '.rtvfx'
})
# A Vulkan 1.2 driver takes SPIR-V up to 1.5. Only the ray tracing group may be newer:
# those stages are never created on such a device.
if (-not $ScenePreflightOnly) {
    foreach ($file in $playerShaderFiles | Where-Object {
        $shaderGroups.ContainsKey($_.Name) -and $shaderGroups[$_.Name] -ne 'conditional/HardwareRT' }) {
        $stream = [IO.File]::OpenRead($file.FullName)
        try {
            $header = [byte[]]::new(8)
            if ($stream.Read($header, 0, 8) -ne 8) { throw "Truncated shader: $($file.Name)" }
        } finally { $stream.Dispose() }
        if ($header[6] -gt 1 -or $header[5] -gt 5) {
            throw "$($file.Name) is SPIR-V $($header[6]).$($header[5]); Vulkan 1.2 GPUs need 1.5. Compile it with --target-env=vulkan1.2 (see compile_shaders.ps1)."
        }
    }
}
$playerVfxFiles = @()
if (Test-Path -LiteralPath $vfxAssetDirectory -PathType Container) {
    $playerVfxFiles = @(Get-ChildItem -LiteralPath $vfxAssetDirectory -Filter '*.rtvfx' -File |
        Sort-Object Name | Where-Object { Test-SharedVfxLibrary $_ })
}
if ($playerVfxFiles.Count -eq 0) {
    # Legacy Release packages kept the shared libraries beside the SPIR-V files.
    $playerVfxFiles = @($shaderFiles | Where-Object { $_.Extension -eq '.rtvfx' -and
        (Test-SharedVfxLibrary $_) })
}

if ($ShaderInventoryOnly) {
    $inventory = foreach ($file in $shaderFiles | Where-Object Extension -eq '.spv') {
        $bytes = [IO.File]::ReadAllBytes($file.FullName)
        if ($bytes.Length -lt 20 -or ($bytes.Length % 4) -ne 0 -or
            [BitConverter]::ToUInt32($bytes, 0) -ne 0x07230203) {
            throw "Invalid SPIR-V header: $($file.Name)"
        }
        $version = [BitConverter]::ToUInt32($bytes, 4)
        $group = if ($file.Name -in $shaderManifest.studioOnly) { 'studioOnly' }
                 elseif ($shaderGroups.ContainsKey($file.Name)) { $shaderGroups[$file.Name] }
                 else { 'retained/unclassified' }
        [PSCustomObject]@{
            name = $file.Name
            group = $group
            spirv = '{0}.{1}' -f (($version -shr 16) -band 255), (($version -shr 8) -band 255)
        }
    }
    $inventory | ConvertTo-Json -Depth 3
    return
}

# --- 0. Sanity ---------------------------------------------------------------
if (-not $AndroidAssetsOnly) {
    if (-not (Test-Path $exe)) { throw "Player exe not found: $exe (build RayTrophiPlayer first)" }
    $dumpbin = Get-ChildItem 'C:\Program Files\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe' -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1
    if ($publicPackage) { Assert-PublicPlayer $exe }
    $exeTime = (Get-Item $exe).LastWriteTime
    $playerMain = Join-Path $repo 'RayTrophiStudio\source\src\Core\PlayerMain.cpp'
    if ((Test-Path $playerMain) -and (Get-Item $playerMain).LastWriteTime -gt $exeTime) {
        Warn "PlayerMain.cpp is newer than RayTrophiPlayer.exe ($exeTime): the exe may be stale (no scene list / F6)."
    }
}
if ($Scenes.Count -lt 1) { throw 'At least one scene is required.' }

# Assemble away from the active package. Preserve its runtime settings/tokens/logs.
if (Test-Path -LiteralPath $packageTarget) {
    if (-not (Test-Path -LiteralPath (Join-Path $packageTarget $marker))) {
        throw "Output folder exists and is not a Player package: $packageTarget"
    }
}
$out = if ($AndroidAssetsOnly) { $packageTarget } else {
    $packageTarget + '.staging-' + [Guid]::NewGuid().ToString('N')
}
New-Item -ItemType Directory -Force $out | Out-Null
Set-Content -Path (Join-Path $out $marker) -Value "made by scripts/package_player.ps1 $(Get-Date -Format s)" -Encoding ascii

function Copy-WindowsRuntime {
    # --- 1. Exe + DLLs it loads (transitive, from x64\Release) ---------------------
    $fallbackDlls = @('SDL2.dll', 'SDL2_image.dll', 'openvdb.dll', 'Imath-3_1.dll', 'tbb12.dll', 'blosc.dll',
                      'zlib1.dll', 'lz4.dll', 'snappy.dll', 'zstd.dll', 'libssl-3-x64.dll', 'libcrypto-3-x64.dll')
    $localDlls = @{}
    if ($dumpbin) {
        $queue = New-Object System.Collections.Generic.Queue[string]
        $queue.Enqueue($exe)
        $seen = @{}
        while ($queue.Count -gt 0) {
            $bin = $queue.Dequeue()
            $deps = & $dumpbin.FullName /nologo /dependents $bin | ForEach-Object { $_.Trim() } | Where-Object { $_ -match '\.dll$' }
            foreach ($d in $deps) {
                $key = $d.ToLowerInvariant()
                if ($seen.ContainsKey($key)) { continue }
                $seen[$key] = $true
                $candidate = Join-Path $release $d
                if (Test-Path $candidate) {
                    $localDlls[$key] = $candidate
                    $queue.Enqueue($candidate)
                }
            }
        }
    } else {
        Warn 'dumpbin not found; using the fixed DLL list (may be out of date).'
        foreach ($d in $fallbackDlls) {
            $p = Join-Path $release $d
            if (Test-Path $p) { $localDlls[$d.ToLowerInvariant()] = $p } else { Warn "missing DLL: $d" }
        }
    }
    Copy-Item $exe $out
    if ($publicPackage) { Assert-PublicPlayer (Join-Path $out 'RayTrophiPlayer.exe') }
    foreach ($p in $localDlls.Values) { Copy-Item $p $out }
    $fsrDll = Join-Path $release 'amd_fidelityfx_vk.dll'
    $fsrLicense = Join-Path $release 'FidelityFX-LICENSE.txt'
    # FSR is loaded at run time (LoadLibrary in VulkanFsrLoader.cpp), so dumpbin never lists it.
    # A package without it still starts and silently falls back to TAA: refuse instead.
    if (-not ((Test-Path -LiteralPath $fsrDll -PathType Leaf) -and
              (Test-Path -LiteralPath $fsrLicense -PathType Leaf))) {
        throw 'amd_fidelityfx_vk.dll or FidelityFX-LICENSE.txt missing from x64\Release (run scripts/setup_fidelityfx.ps1).'
    }
    Copy-Item -LiteralPath $fsrDll, $fsrLicense -Destination $out
    foreach ($bad in @('cudart64_12.dll', 'embree4.dll', 'OpenImageDenoise.dll', 'python311.dll')) {
        if ($localDlls.ContainsKey($bad.ToLowerInvariant())) { Warn "Player now depends on Studio-only $bad" }
    }

    # --- 2. VC++ runtime, app-local ---------------------------------------------------
    $redistRoot = Get-ChildItem 'C:\Program Files\Microsoft Visual Studio\*\*\VC\Redist\MSVC\*' -Directory -ErrorAction SilentlyContinue |
        Where-Object { Test-Path (Join-Path $_.FullName 'x64\Microsoft.VC143.CRT') } |
        Sort-Object Name -Descending | Select-Object -First 1
    if ($redistRoot) {
        Copy-Item (Join-Path $redistRoot.FullName 'x64\Microsoft.VC143.CRT\*.dll') $out
        $omp = Join-Path $redistRoot.FullName 'x64\Microsoft.VC143.OpenMP\vcomp140.dll'
        if (Test-Path $omp) { Copy-Item $omp $out } else { Warn 'vcomp140.dll (OpenMP) not found in redist' }
        $installer = Join-Path $redistRoot.FullName 'vc_redist.x64.exe'
        if (Test-Path $installer) {
            New-Item -ItemType Directory -Force (Join-Path $out 'redist') | Out-Null
            Copy-Item $installer (Join-Path $out 'redist')
        }
    } else {
        Warn 'VC++ redist folder not found; target needs vc_redist.x64 installed.'
    }
    $localDlls.Count
}

$runtimeDllCount = if ($AndroidAssetsOnly) { 0 } else { Copy-WindowsRuntime }

# --- 3. Shaders ------------------------------------------------------------------
$packageShaderDirectory = Join-Path $out 'shaders'
New-Item -ItemType Directory -Force $packageShaderDirectory | Out-Null
foreach ($shaderFile in $playerShaderFiles) {
    Copy-Item -LiteralPath $shaderFile.FullName -Destination $packageShaderDirectory
}
if (-not $AndroidAssetsOnly -and $playerVfxFiles.Count) {
    $packageVfxDirectory = Join-Path $out 'assets/vfx'
    New-Item -ItemType Directory -Force $packageVfxDirectory | Out-Null
    foreach ($vfxFile in $playerVfxFiles) {
        Copy-Item -LiteralPath $vfxFile.FullName -Destination $packageVfxDirectory
    }
}
$characterRoot = Join-Path $repo 'RayTrophiStudio/assets/characters'
foreach ($folder in @('rigs', 'motions')) {
    $target = Join-Path $out "assets/characters/$folder"
    New-Item -ItemType Directory -Force $target | Out-Null
    Get-ChildItem -LiteralPath (Join-Path $characterRoot $folder) -Filter '*.json' -File |
        Copy-Item -Destination $target
}
# Cinematic geometry is opt-in at runtime; keep bundled desktop data available
# for projects requesting it. Avoid adding the dense anatomy bake to Android.
$cinematicRoot = Join-Path $characterRoot 'cinematic'
if (-not $AndroidAssetsOnly -and (Test-Path -LiteralPath $cinematicRoot)) {
    $cinematicTarget = Join-Path $out 'assets/characters/cinematic'
    New-Item -ItemType Directory -Force $cinematicTarget | Out-Null
    Get-ChildItem -LiteralPath $cinematicRoot -Filter '*.rtanat' -File |
        Copy-Item -Destination $cinematicTarget
    $cinematicBodyTarget = Join-Path $out 'assets/characters/bodies'
    New-Item -ItemType Directory -Force $cinematicBodyTarget | Out-Null
    Get-ChildItem -LiteralPath (Join-Path $characterRoot 'bodies') -Filter '*.json' -File |
        Copy-Item -Destination $cinematicBodyTarget
}
$itemTarget = Join-Path $out 'assets/items'
New-Item -ItemType Directory -Force $itemTarget | Out-Null
Get-ChildItem -LiteralPath (Join-Path $repo 'RayTrophiStudio/assets/items') -Filter '*.json' -File |
    Copy-Item -Destination $itemTarget
foreach ($faunaKind in 'insects', 'animals', 'birds', 'fish') {
    $faunaSource = Join-Path $repo "RayTrophiStudio\assets\fauna\$faunaKind"
    if (Test-Path -LiteralPath $faunaSource) {
        $faunaTarget = Join-Path $out "assets/fauna/$faunaKind"
        New-Item -ItemType Directory -Force $faunaTarget | Out-Null
        Get-ChildItem -LiteralPath $faunaSource -Filter '*.json' -File | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination $faunaTarget
        }
    }
}
if ($faunaModelPlan.Included.Count -gt 0) {
    $faunaModelsTarget = Join-Path $out 'assets/fauna/models'
    New-Item -ItemType Directory -Force $faunaModelsTarget | Out-Null
    foreach ($modelFile in $faunaModelPlan.Included) {
        Copy-Item -LiteralPath $modelFile.FullName -Destination $faunaModelsTarget
    }
}
if ($publicPackage -and $faunaModelPlan.Excluded.Count -gt 0) {
    $excludedNames = ($faunaModelPlan.Excluded | ForEach-Object { $_.name }) -join ', '
    Write-Host "Fauna public package excluded third-party models ($($faunaModelPlan.Excluded.Count)): $excludedNames"
}
$wildlifeTarget = Join-Path $out 'assets/audio/wildlife'
New-Item -ItemType Directory -Force $wildlifeTarget | Out-Null
Get-ChildItem -LiteralPath (Join-Path $repo 'RayTrophiStudio/assets/audio/wildlife') -File |
    Where-Object { $_.Extension -in '.wav', '.json' } | Copy-Item -Destination $wildlifeTarget
# Only ship registered catalogs, never project-local backups or preferences.
$localeTarget = Join-Path $out 'assets/i18n'
New-Item -ItemType Directory -Force $localeTarget | Out-Null
foreach ($localeFile in $localeFiles) {
    Copy-Item -LiteralPath $localeFile -Destination $localeTarget -Force
}


# --- 4. Scenes -------------------------------------------------------------------
$sceneDir = Join-Path $out 'scenes'
New-Item -ItemType Directory -Force $sceneDir | Out-Null
$listEntries = @()
$audioEntries = @()
for ($i = 0; $i -lt $Scenes.Count; $i++) {
    $plan = $scenePlans[$i]
    $rtp = $plan.Project
    $src = $plan.Source
    $file = $plan.File
    $stem = $plan.Stem
    if ($publicPackage) {
        $dst = Join-Path $out (Split-Path -Parent $plan.LibraryPath)
        New-Item -ItemType Directory -Force $dst | Out-Null
        Copy-Item -LiteralPath $rtp, "$rtp.bin", "$rtp.shared" -Destination $dst
        $listEntries += [ordered]@{ name = $SceneNames[$i]; path = $plan.LibraryPath }
        continue
    }
    # A save in progress (or a failed one) leaves .tmp siblings: the copy could be half old.
    $tmp = Get-ChildItem $src -Filter "$file*.tmp" -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -ge (Get-Item $rtp).LastWriteTime }
    if ($tmp) {
        Warn "$file has newer .tmp files ($($tmp.Name -join ', ')): a save may be in progress or have failed. Re-save in Studio and repackage."
    }
    $dst = Join-Path $out (Split-Path -Parent $plan.LibraryPath)
    New-Item -ItemType Directory -Force $dst | Out-Null
    foreach ($suffix in @('', '.bin', '.shared', '.aux.json', '.balloons.json', '.controller.json')) {
        $p = "$rtp$suffix"
        if (Test-Path -LiteralPath $p -PathType Leaf) {
            Copy-Item -LiteralPath $p -Destination $dst
        }
        elseif ($suffix -in @('', '.bin')) { throw "Scene part missing: $p" }
    }
    # Intentional game cover + field-test instructions (not verification captures).
    foreach ($assetName in @("$stem.preview.png", "$stem.TEST.md")) {
        $assetPath = Join-Path $src $assetName
        if (Test-Path -LiteralPath $assetPath) { Copy-Item -LiteralPath $assetPath -Destination $dst }
    }
    if ($i -eq 0 -and (Test-Path -LiteralPath (Join-Path $src "$stem.TEST.md"))) {
        Copy-Item -LiteralPath (Join-Path $src "$stem.TEST.md") -Destination (Join-Path $out 'KAMERA_TESTI.md')
    }
    # World HDRI / sky overlay images saved next to the project (ProjectManager).
    $envDir = Join-Path $src "${stem}_environment"
    if (Test-Path $envDir) { Copy-Item $envDir (Join-Path $dst "${stem}_environment") -Recurse }
    # Hidden reveal pictures saved next to the project (GameDesign).
    $picDir = Join-Path $src "${stem}_pictures"
    if (Test-Path $picDir) { Copy-Item $picDir (Join-Path $dst "${stem}_pictures") -Recurse }
    $audio = Join-Path $src "${stem}_audio"
    if ((Test-Path $audio) -and -not $NoSceneAudio) {
        Copy-Item $audio (Join-Path $dst "${stem}_audio") -Recurse
        Warn "$file embeds audio from ${stem}_audio: check the clips' licence before giving this package to a customer."
    }
    foreach ($reference in $plan.References) {
        if ((Test-ExcludedRawMegascansPath $reference.Path) -or
            (Test-ExcludedRawMegascansPath $reference.Source)) {
            Warn "$file excludes raw Megascans download path: $($reference.Path)"
            continue
        }
        $destination = Join-Path $dst $reference.Path
        New-Item -ItemType Directory -Path (Split-Path -Parent $destination) -Force | Out-Null
        Copy-Item -LiteralPath $reference.Source -Destination $destination -Force
    }
    foreach ($stagedEntry in @(Get-ChildItem -LiteralPath $dst -Recurse -Force -ErrorAction SilentlyContinue |
        Where-Object { Test-ExcludedRawMegascansPath $_.FullName })) {
        if (Test-Path -LiteralPath $stagedEntry.FullName) {
            Warn "$file excludes raw Megascans download folder/file: $($stagedEntry.FullName)"
            Remove-Item -LiteralPath $stagedEntry.FullName -Recurse -Force
        }
    }
    # Apply only the reviewed legacy overlay; retain the RTP's authored game data.
    if ($plan.Distribution) {
        $projectCopy = Join-Path $dst $file
        [IO.File]::WriteAllText($projectCopy, ($plan.Document | ConvertTo-Json -Depth 100),
                              (New-Object Text.UTF8Encoding($false)))
        [IO.File]::WriteAllText("$projectCopy.balloons.json",
            ($plan.Distribution.game_design.balloon_demo | ConvertTo-Json -Depth 100),
            (New-Object Text.UTF8Encoding($false)))
        Copy-Item -LiteralPath $plan.DistributionPath -Destination $dst
    }
    if (-not $NoSceneAudio) {
        foreach ($asset in $plan.Document.audio.assets) {
            if (-not $asset.path) { continue }
            $audioFile = Get-ScenePackageReference $dst $asset.path "$file packaged audio / $($asset.id)"
            $sourceAudio = Get-ScenePackageReference $src $asset.path "$file audio / $($asset.id)"
            $hash = Get-PackageSha256 $audioFile.Source
            if ($hash -ne (Get-PackageSha256 $sourceAudio.Source)) {
                throw "Packaged audio differs from source: $file / $($asset.id)"
            }
            $audioEntries += [ordered]@{
                scene = $file; id = $asset.id; path = $asset.path; sha256 = $hash
            }
        }
    }
    $name = if ($i -lt $SceneNames.Count -and $SceneNames[$i]) { $SceneNames[$i] } else { $stem }
    $listEntries += [ordered]@{ name = $name; path = $plan.LibraryPath }
}
# The scene folders carry runtime assets only, including in recursive sidecars.
$sourceAssets = @(Get-ChildItem -LiteralPath $sceneDir -Recurse -File |
    Where-Object { $_.Name -match '\.(blend\d*|glb|gltf)$' })
if ($sourceAssets.Count -ne 0) {
    throw "Authoring files in staged scenes: $($sourceAssets.FullName -join ', ')"
}
# A clean recipient gets portable library roots, no camera IDs/calibration/tokens.
$defaults = [ordered]@{ version = 1; roots = @('scenes'); locale = 'tr'; appearance = 'camera' }
if (-not $AndroidAssetsOnly) {
    $defaults.render = [ordered]@{ depth_prepass = $true }
}
if ($RoadValley) {
    # The look the scene is tuned with; quality stays automatic for weak GPUs.
    $defaults.render.color = [ordered]@{ ev_compensation = 0.3; gamma = 1.03; saturation = 1.11 }
    $defaults.render.tone_mapping = 'aces_fitted'
    $defaults.render.quality = 'auto'
    $defaults.render.upscale = 'auto'
}
[IO.File]::WriteAllText((Join-Path $out 'player_operator.json'),
    ($defaults | ConvertTo-Json -Depth 4), (New-Object Text.UTF8Encoding($false)))
$library = [ordered]@{ scenes = $listEntries }
if ($publicPackage) { $library.startup_scene = $listEntries[0].path }
if ($profile) {
    $library.startup_scene = $listEntries[0].path
    $library.title = $profile.title
    $library.version = $profile.version
    if ($packagedIdentity) { $library.game_identity = $packagedIdentity }
}
$listJson = $library | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText((Join-Path $out 'player_scenes.json'), $listJson, (New-Object System.Text.UTF8Encoding($false)))
if ($AndroidAssetsOnly) {
    Write-Host "Android scene and shader assets staged at $out"
    return
}

# --- 5. Licences + readme ---------------------------------------------------------
$assets = Join-Path $repo 'RayTrophiStudio\assets'
if (Test-Path (Join-Path $assets 'licenses')) { Copy-Item (Join-Path $assets 'licenses') (Join-Path $out 'licenses') -Recurse }
if (Test-Path (Join-Path $assets 'THIRD_PARTY_ASSETS.md')) { Copy-Item (Join-Path $assets 'THIRD_PARTY_ASSETS.md') $out }
Write-AssetCreditsFile -ScenePlans $scenePlans -OutputDir $out
Copy-Item -LiteralPath (Join-Path $repo 'RayTrophiStudio\source\LICENSE') -Destination (Join-Path $out 'LICENSE.txt')
$notices = Get-Content -LiteralPath (Join-Path $repo 'LICENSE.txt') -Raw
if ($notices -notmatch '(?ms)^Third-party components\r?\n.*\z') { throw 'Missing dependency notices.' }
Set-Content -LiteralPath (Join-Path $out 'THIRD_PARTY_NOTICES.txt') -Value $Matches[0] -Encoding utf8
$playerExeHash = Get-PackageSha256 (Join-Path $out 'RayTrophiPlayer.exe')
$readme = if ($publicPackage) {
@"
RayTrophi Player
================
Extract the package to a writable folder and start RayTrophiPlayer.exe.
The Player opens the Neutral Sample with its cube, floor, camera and light.
F6 opens the project library. F2 opens the operator console.
F11 toggles fullscreen. F5 switches to the debug camera.

Requires Windows x64, a Vulkan-capable GPU and a current driver.
The bundled Visual C++ redistributable is in redist if Windows requires it.
The camera bridge is distributed separately.
See LICENSE.txt and THIRD_PARTY_NOTICES.txt for licensing.

Packaged Player EXE SHA-256: $playerExeHash
"@
} else {
@"
RayTrophi Player
================
Run RayTrophiPlayer.exe. With multiple bundled games, select a card in the library.
A single bundled game opens directly.
For this demo, read KAMERA_TESTI.md for mouse/camera selection and camera setup.

Keys
  F6        game library
  F11       fullscreen        F1  HUD
  F2        operator console  F3  60 Hz / uncapped
  F8        clear paint and in-flight paint drops
  F9        clean the room (paint + balloons)
  F5        debug camera

Command line
  RayTrophiPlayer.exe [scene.rtp] --fullscreen --no-hud --render-scale 0.75

Requirements
  Windows 10/11 x64, a GPU and driver supporting Vulkan 1.3 and the
  RayFusion and scene compute features used by the selected project.
  If the program does not start, run redist\vc_redist.x64.exe once.
  Install into a user-writable folder (not Program Files): logs are written next to the exe.
  The first launch on a new GPU/driver compiles shaders in the driver and is slower.

Vulkan 1.2 candidate test
  Extract the complete package to a writable folder. Launch RayTrophiPlayer.exe.
  Check that the workshop appears, pop a balloon, and check that paint reaches
  the room surfaces. If the camera is configured, also check the depth card.
  Report which step passed or failed. Include SceneLog.txt from the package
  folder before launching again. If generated during the test, also include
  StartupCrashStack.txt. Do not send the entire folder.
  Packaged Player EXE SHA-256: $playerExeHash
"@
}
Set-Content -Path (Join-Path $out 'README.txt') -Value $readme -Encoding utf8
if ($RoadValley) {
    # README.txt describes the paint workshop; this package ships its own text.
    $text = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'player_package\roadvalley_readme.txt'))
    [IO.File]::WriteAllText((Join-Path $out 'README.txt'),
        $text + "`r`nPlayer EXE SHA-256: $playerExeHash`r`n", (New-Object Text.UTF8Encoding($true)))
    foreach ($name in 'SonSinyal_Tani.cmd', 'SonSinyal_Huzmeler.cmd', 'SonSinyal_Huzmeler.ps1') {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot "player_package\$name") -Destination $out
    }
}

# --- 6. External perception runtime (no Python link in Player) ------------------
if (-not $NoPerception) {
    Copy-Item -LiteralPath (Join-Path $repo 'docs\dev\PERCEPTION_FIELD_GUIDE.md') -Destination $out
    Copy-Item -LiteralPath (Join-Path $repo 'RayTrophi_Kontrol_Paneli.bat') -Destination $out
    $bridgeExe = if ([IO.Path]::IsPathRooted($BridgePython)) { $BridgePython } else { Join-Path $repo $BridgePython }
    $modelFile = if ([IO.Path]::IsPathRooted($PoseModel)) { $PoseModel } else { Join-Path $repo $PoseModel }
    if (-not (Test-Path -LiteralPath $bridgeExe)) { throw "Bridge Python missing: $bridgeExe" }
    if (-not (Test-Path -LiteralPath $modelFile)) { throw "Pose model missing: $modelFile" }
    & $bridgeExe (Join-Path $repo 'tools\perception_bridge\package_runtime.py') `
        --output (Join-Path $out 'perception') --model $modelFile
    if ($LASTEXITCODE -ne 0) { throw 'Perception runtime packaging/portable import validation failed.' }
    Add-Content -LiteralPath (Join-Path $out 'README.txt') -Encoding utf8 -Value @"

Perception runtime
  RayTrophi_Kontrol_Paneli.bat opens the local web console.
  See PERCEPTION_FIELD_GUIDE.md for Camera PC and Player PC setup.
  perception\python\python.exe is a separate portable Python runtime.
  Game scripts use perception\bridge\game_bridge.py (BridgeProcess context manager).
  The worker requires --model and --calibration; --video replays an existing MP4.
  F2 > Camera selects a device, previews, calibrates and starts tracking.
  F2 > Game settings > Camera / skeleton controls toggles body input; mouse remains usable.
  Frames stay in memory. No camera recordings or machine-specific calibration are included.
  See perception\manifest.json for dependency versions and the model SHA-256.
"@
}

# --- 7. Publish the complete package without deleting runtime-owned files ------
$manifest = [ordered]@{
    schema = 1
    generated_at = (Get-Date -Format o)
    canonical_output = if ($publicPackage) { 'dist/RayTrophiPlayerPublic' } else { 'dist/RayTrophiPlayer' }
    distribution = if ($publicPackage) { 'public' } else { 'local' }
    player_sha256 = $playerExeHash
    scene_audio = (-not $NoSceneAudio)
    perception = (-not $NoPerception)
    audio_assets = @($audioEntries)
    scenes = @($listEntries)
}
if ($profile) {
    $manifest.build_profile = $profile
    $manifest.startup_scene = $library.startup_scene
}
$manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $out 'package_manifest.json') -Encoding utf8
if ($Zip) {
    # Archive generated payload only, never the active package's local IPC tokens/logs.
    $zipPath = "$packageTarget.zip"
    $zipTemporary = "$out.zip"
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    try {
        [IO.Compression.ZipFile]::CreateFromDirectory(
            $out, $zipTemporary, [IO.Compression.CompressionLevel]::Fastest, $false)
        if ([IO.File]::Exists($zipPath)) {
            [IO.File]::Replace($zipTemporary, $zipPath, [NullString]::Value)
        } else {
            [IO.File]::Move($zipTemporary, $zipPath)
        }
    } finally {
        if ([IO.File]::Exists($zipTemporary)) {
            Remove-Item -LiteralPath $zipTemporary
        }
    }
}
New-Item -ItemType Directory -Force $packageTarget | Out-Null
# Explicit lean-package switches must also work when refreshing an existing package.
$excludedTargets = @()
if ($NoPerception) {
    foreach ($name in @('perception', 'RayTrophi_Kontrol_Paneli.bat', 'PERCEPTION_FIELD_GUIDE.md')) {
        $excludedTargets += (Join-Path $packageTarget $name)
    }
}
if ($NoSceneAudio) {
    foreach ($entry in $listEntries) {
        $scenePath = Join-Path $packageTarget $entry.path
        $audioName = [IO.Path]::GetFileNameWithoutExtension($scenePath) + '_audio'
        $excludedTargets += (Join-Path (Split-Path -Parent $scenePath) $audioName)
    }
}
foreach ($excludedTarget in $excludedTargets) {
    $resolved = [IO.Path]::GetFullPath($excludedTarget)
    if (-not $resolved.StartsWith($packageTarget.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Excluded generated content is outside the package.'
    }
    if (Test-Path -LiteralPath $resolved) { Remove-Item -LiteralPath $resolved -Recurse -Force }
}
# The generated scene tree is replaced, so removing a scene from -Scenes really
# removes its .rtp and assets from distribution and recursive library discovery.
$publishedScenes = [IO.Path]::GetFullPath((Join-Path $packageTarget 'scenes'))
$packagePrefix = $packageTarget.TrimEnd('\') + '\'
if (-not $publishedScenes.StartsWith($packagePrefix, [StringComparison]::OrdinalIgnoreCase) -or
    [IO.Path]::GetFileName($publishedScenes) -ne 'scenes' -or
    -not (Test-Path -LiteralPath (Join-Path $out $marker))) {
    throw 'Refusing to reconcile an unverified generated scene directory.'
}
$sameScenes = (Test-Path -LiteralPath $publishedScenes -PathType Container) -and
    (Test-SamePackageTree (Join-Path $out 'scenes') $publishedScenes)
if (-not $sameScenes -and (Test-Path -LiteralPath $publishedScenes)) {
    Remove-Item -LiteralPath $publishedScenes -Recurse -Force
}
function Enable-PackagedDepthPrepass([string]$Path) {
    # Merge only after ZIP creation. Local settings must never enter the archive.
    $settings = ConvertFrom-Json -InputObject ([IO.File]::ReadAllText($Path))
    if ($settings -isnot [PSCustomObject]) { throw "Invalid operator settings: $Path" }
    if ($null -eq $settings.render) {
        $settings | Add-Member -NotePropertyName render -NotePropertyValue ([PSCustomObject]@{}) -Force
    }
    if ($settings.render -isnot [PSCustomObject]) { throw "Invalid render settings: $Path" }
    if ($settings.render.depth_prepass -is [bool] -and $settings.render.depth_prepass) { return }
    $settings.render | Add-Member -NotePropertyName depth_prepass -NotePropertyValue $true -Force
    $temporary = "$Path.$([Guid]::NewGuid().ToString('N')).tmp"
    try {
        [IO.File]::WriteAllText($temporary, ($settings | ConvertTo-Json -Depth 100),
            (New-Object Text.UTF8Encoding($false)))
        [IO.File]::Replace($temporary, $Path, [NullString]::Value)
    } finally {
        if ([IO.File]::Exists($temporary)) { Remove-Item -LiteralPath $temporary }
    }
}

foreach ($item in Get-ChildItem -LiteralPath $out -Force) {
    $targetPath = Join-Path $packageTarget $item.Name
    if ($item.Name -eq 'player_operator.json' -and (Test-Path -LiteralPath $targetPath)) {
        Enable-PackagedDepthPrepass $targetPath
        continue
    }
    if ($sameScenes -and $item.Name -eq 'scenes') { continue }
    # Loaded executables and DLLs can be reused while the Player is open.
    if (-not $item.PSIsContainer -and
        (Test-SamePackageFile $item (Join-Path $packageTarget $item.Name))) { continue }

    if ($item.Name -eq 'perception' -and $item.PSIsContainer) {
        # Windows keeps loaded Python executables and DLLs locked. A refresh of
        # the bridge should reuse a byte-identical runtime while a panel is open.
        foreach ($file in Get-ChildItem -LiteralPath $item.FullName -Recurse -File -Force) {
            $relative = Join-Path $item.Name $file.FullName.Substring($item.FullName.Length + 1)
            $targetFile = Join-Path $packageTarget $relative
            if (Test-SamePackageFile $file $targetFile) {
                continue
            }
            $targetDirectory = Split-Path -Parent $targetFile
            if (-not (Test-Path -LiteralPath $targetDirectory -PathType Container)) {
                New-Item -ItemType Directory -Force $targetDirectory | Out-Null
            }
            Copy-Item -LiteralPath $file.FullName -Destination $targetFile -Force
        }
        continue
    }

    Copy-Item -LiteralPath $item.FullName -Destination $packageTarget -Recurse -Force
}
# Reconcile the known Studio-only files left by an older generated package.
$publishedShaders = Join-Path $packageTarget 'shaders'
foreach ($name in $shaderManifest.studioOnly) {
    if ($name -ne [IO.Path]::GetFileName($name) -or $name -notlike '*.spv') {
        throw "Invalid Studio-only shader filename: $name"
    }
    $oldShader = Join-Path $publishedShaders $name
    if (Test-Path -LiteralPath $oldShader -PathType Leaf) {
        Remove-Item -LiteralPath $oldShader -Force
    }
}
# Remove this invocation's verified, generated staging tree after publication.
$stagePath = [IO.Path]::GetFullPath($out)
if (-not $stagePath.StartsWith($packageTarget + '.staging-', [StringComparison]::OrdinalIgnoreCase) -or
    -not (Test-Path -LiteralPath (Join-Path $stagePath $marker))) {
    throw 'Refusing to remove an unverified package staging directory.'
}
Remove-Item -LiteralPath $stagePath -Recurse -Force
$out = $packageTarget

# --- 8. Zip + report -----------------------------------------------------------
$size = (Get-ChildItem $out -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("Package: {0}  ({1:N1} MB, {2} DLLs, {3} scenes)" -f $out, $size, $runtimeDllCount, $Scenes.Count)
if ($Zip) {
    Write-Host ("Zip: {0}  ({1:N1} MB)" -f $zipPath, ((Get-Item $zipPath).Length / 1MB))
}
if ($warnings.Count -gt 0) {
    Write-Host ''
    Write-Host "$($warnings.Count) warning(s):"
    $warnings | ForEach-Object { Write-Host "  - $_" }
}
