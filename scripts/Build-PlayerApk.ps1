<#
.SYNOPSIS
    One command from the packaged Player to an installable Android APK.

.DESCRIPTION
    Stages scenes + shaders into android/app/src/main/assets, runs the Gradle Release (default)
    or Debug build for
    the chosen ABI(s), copies each APK to an output folder under a dated name and optionally
    installs it with adb. Every step stops with a clear message naming the step that failed.

    The scene set comes from dist/RayTrophiPlayer (scripts/package_player.ps1 -Local); shader contents
    come from x64/Release/shaders (see stage_player_android_assets.py).

.EXAMPLE
    .\scripts\Build-PlayerApk.ps1                      # arm64 phone/tablet APK, all scenes
.EXAMPLE
    .\scripts\Build-PlayerApk.ps1 -Abi x86_64 -Install # emulator round, installs on the emulator
.EXAMPLE
    .\scripts\Build-PlayerApk.ps1 -Abi both -Install -Device HVA751MH
#>
[CmdletBinding()]
param(
    [string]$ReleaseProfileJson = '',
    [string]$ResultJson = '',
    [switch]$PreflightOnly,
    # arm64 = real phones and tablets, x86_64 = emulator, both = two separate APKs.
    [ValidateSet('arm64', 'x86_64', 'both')]
    [string]$Abi = 'arm64',

    # Comma-separated scene folder names; empty = every packaged scene (library shows a card each).
    [string]$Scenes = '',

    # Maximum embedded texture edge in pixels (Android default 512).
    [int]$MaxTexture = 512,

    # Install with `adb install -r` after the build.
    [switch]$Install,

    # adb serial when more than one device is attached (see `adb devices`).
    [string]$Device = '',

    # Skip asset staging (reuse what is already in android/app/src/main/assets).
    [switch]$SkipStage,

    # Release is the default: on ARM devices the optimized native build is markedly faster
    # (Lenovo first frame: Debug 163.6 s -> Release 63.8 s). The release APK is signed with
    # the local debug keystore (~/.android/debug.keystore), i.e. installable for testing,
    # not a store upload. Debug keeps jniDebuggable for native debugging.
    [ValidateSet('Release', 'Debug')]
    [string]$Configuration = 'Release',

    [string]$OutputDir = '',
    [string]$JavaHome = 'C:\Program Files\Java\jdk-17',
    [string]$AndroidSdk = (Join-Path $env:LOCALAPPDATA 'Android\Sdk'),
    [string]$Sdl2Dir = 'E:/SDL2-2.30.4/SDL2-2.30.11',
    [string]$Sdl2ImageDir = 'E:/SDL2-2.30.4/SDL2_image-2.8.2_src'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$JavaHome = if ($env:JAVA_HOME) { $env:JAVA_HOME } else { $JavaHome }
$AndroidSdk = if ($env:ANDROID_SDK_ROOT) { $env:ANDROID_SDK_ROOT } elseif ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { $AndroidSdk }
$Sdl2Dir = if ($env:RT_ANDROID_SDL2_DIR) { $env:RT_ANDROID_SDL2_DIR } else { $Sdl2Dir }
$Sdl2ImageDir = if ($env:RT_ANDROID_SDL2_IMAGE_DIR) { $env:RT_ANDROID_SDL2_IMAGE_DIR } else { $Sdl2ImageDir }
if (-not $OutputDir) { $OutputDir = Join-Path $root 'dist\android' }
$started = Get-Date
if (($PreflightOnly -or $ResultJson) -and -not $ReleaseProfileJson) {
    throw '-PreflightOnly and -ResultJson require -ReleaseProfileJson.'
}

function Write-ProfileResult([string]$Path, [bool]$Ok, [object[]]$Artifacts = @(), [string]$Error = '') {
    if (-not $Path) { return }
    $result = [ordered]@{ ok = $Ok; artifacts = @($Artifacts | ForEach-Object {
            if ($_ -is [string]) { [IO.Path]::GetFullPath($_) } else { $_ }
        }) }
    if ($Error) { $result.error = $Error }
    [IO.File]::WriteAllText([IO.Path]::GetFullPath($Path),
        ($result | ConvertTo-Json -Depth 5), (New-Object Text.UTF8Encoding($false)))
}

function Get-AndroidBuildTool([string]$Sdk, [string]$Name) {
    Get-ChildItem (Join-Path $Sdk 'build-tools') -Directory -ErrorAction SilentlyContinue |
        Sort-Object { [version]($_.Name -replace '[^0-9.].*$', '') } -Descending |
        ForEach-Object { Join-Path $_.FullName $Name } |
        Where-Object { Test-Path $_ } | Select-Object -First 1
}

function Test-ReleaseKey([string]$Java, [string]$Store, [string]$Alias) {
    # Generating a request proves the private key is accessible without changing the keystore.
    $csr = Join-Path ([IO.Path]::GetTempPath()) ("rt-android-" + [Guid]::NewGuid() + ".csr")
    try {
        & (Join-Path $Java 'bin\keytool.exe') -certreq -keystore $Store -alias $Alias `
            '-storepass:env' RT_ANDROID_STORE_PASSWORD '-keypass:env' RT_ANDROID_KEY_PASSWORD `
            -file $csr | Out-Null
        if ($LASTEXITCODE -or -not (Test-Path -LiteralPath $csr -PathType Leaf)) {
            throw 'Cannot access the release signing key. Check the keystore, alias and passwords.'
        }
    } finally {
        if (Test-Path -LiteralPath $csr) { Remove-Item -LiteralPath $csr }
    }
}

function Write-Step([string]$text) {
    Write-Host ''
    Write-Host "==> $text" -ForegroundColor Cyan
}

function Stop-Build([string]$step, [string]$why) {
    Write-Host ''
    Write-Host "FAILED at step: $step" -ForegroundColor Red
    Write-Host "  $why" -ForegroundColor Red
    exit 1
}

# Profile and legacy builds share Gradle and the staged asset tree. Keep the
# lock until those outputs have been copied, including across separate Studio instances.
$buildLock = $null
if (-not $PreflightOnly) {
    $lockDirectory = Join-Path $root 'android\app\build'
    New-Item -ItemType Directory -Force -Path $lockDirectory | Out-Null
    try {
        $buildLock = [IO.File]::Open((Join-Path $lockDirectory 'rt-android-build.lock'),
            [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    } catch [IO.IOException] {
        Stop-Build 'build lock' 'Another Android packaging command owns the build directory.'
    }
}

# Studio profile lane: package the supplied absolute RTP paths before staging, so a stale
# dist player_scenes.json can never select unrelated scenes.
if ($ReleaseProfileJson) {
    [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
    $profileArtifacts = @()
    $requestPath = $null
    $scratchPackage = $null
    $previousProfileEnv = $env:RT_ANDROID_RELEASE_PROFILE
    try {
        if (-not (Test-Path -LiteralPath $ReleaseProfileJson -PathType Leaf)) { throw "Release profile not found: $ReleaseProfileJson" }
        $profile = [IO.File]::ReadAllText([IO.Path]::GetFullPath($ReleaseProfileJson),
            [Text.Encoding]::UTF8) | ConvertFrom-Json
        if ($profile.format -notin @('apk', 'aab', 'both')) { throw 'Profile format must be apk, aab, or both.' }
        if ($profile.abi -notin @('arm64', 'x86_64', 'both')) { throw 'Profile abi must be arm64, x86_64, or both.' }
        if ($profile.application_id -cnotmatch '^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)+$') {
            throw 'Profile application_id is invalid.'
        }
        if ($profile.version_code -lt 1 -or $profile.version_code -gt 2100000000 -or
            -not $profile.version_name -or -not $profile.title) {
            throw 'Profile title/version_code/version_name is invalid.'
        }
        $scenePaths = @($profile.scenes)
        if ($scenePaths.Count -lt 1) { throw 'Profile scenes must contain at least one absolute RTP path.' }
        foreach ($scene in $scenePaths) {
            if (-not [IO.Path]::IsPathRooted($scene) -or -not (Test-Path -LiteralPath $scene -PathType Leaf) -or [IO.Path]::GetExtension($scene) -ne '.rtp') {
                throw "Profile scene must be an existing absolute RTP path: $scene"
            }
        }
        if ($profile.max_texture -lt 32 -or $profile.max_texture -gt 4096) {
            throw 'Profile max_texture must be 32–4096.'
        }
        if (-not (Test-Path (Join-Path $JavaHome 'bin\java.exe'))) { throw "JDK 17 not found at '$JavaHome'." }
        if (-not (Test-Path $AndroidSdk)) { throw "Android SDK not found at '$AndroidSdk'." }
        if (-not (Test-Path -LiteralPath $profile.keystore -PathType Leaf)) { throw 'Profile keystore not found.' }
        if (-not $profile.alias) { throw 'Profile alias is required.' }
        foreach ($tool in @('java.exe', 'jarsigner.exe', 'keytool.exe')) {
            if (-not (Test-Path (Join-Path $JavaHome "bin\$tool"))) { throw "JDK tool missing: $tool" }
        }
        foreach ($dir in @($Sdl2Dir, $Sdl2ImageDir)) { if (-not (Test-Path $dir)) { throw "SDL source tree not found: $dir" } }
        if (-not (Get-Command python -ErrorAction SilentlyContinue)) { throw 'python is not on PATH.' }
        if (-not (Test-Path (Join-Path $root 'android\gradlew.bat'))) { throw 'Gradle wrapper is missing.' }
        if (-not (Test-Path (Join-Path $root 'android\app\src\main\cpp\CMakeLists.txt'))) { throw 'Android CMake template is missing.' }
        if (-not (Test-Path (Join-Path $AndroidSdk 'platforms\android-36\android.jar'))) { throw 'Android API 36 platform is required for publishing.' }
        if (-not (Test-Path (Join-Path $AndroidSdk 'ndk\28.2.13676358\source.properties'))) { throw 'Android NDK 28.2.13676358 is required for publishing.' }
        if (-not (Test-Path (Join-Path $AndroidSdk 'cmake\3.22.1\bin\cmake.exe'))) { throw 'Android CMake 3.22.1 is required for publishing.' }
        if (-not $env:RT_ANDROID_STORE_PASSWORD) { throw 'RT_ANDROID_STORE_PASSWORD is required for publishing.' }
        if (-not $env:RT_ANDROID_KEY_PASSWORD) { $env:RT_ANDROID_KEY_PASSWORD = $env:RT_ANDROID_STORE_PASSWORD }
        Test-ReleaseKey $JavaHome ([IO.Path]::GetFullPath($profile.keystore)) $profile.alias
        $apksigner = Get-AndroidBuildTool $AndroidSdk 'apksigner.bat'
        if ($profile.format -ne 'aab' -and -not $apksigner) {
            throw 'Android build-tools apksigner.bat not found.'
        }
        $package = Join-Path $root 'scripts\package_player.ps1'
        $profileRoot = if ($profile.root) { [IO.Path]::GetFullPath($profile.root).TrimEnd('\') } else { Split-Path -Parent $scenePaths[0] }
        $rootPrefix = $profileRoot.TrimEnd('\') + '\'
        $relativeScenes = @($scenePaths | ForEach-Object {
            $full = [IO.Path]::GetFullPath($_)
            if (-not $full.StartsWith($rootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
                throw "Profile scene is outside profile root: $full"
            }
            $full.Substring($rootPrefix.Length).Replace('\', '/')
        })
        $requestPath = Join-Path ([IO.Path]::GetTempPath()) ("rt-android-scenes-" + [Guid]::NewGuid() + ".json")
        $request = [ordered]@{ root = $profileRoot; title = [string]$profile.title; version = $profile.version_name; scenes = $relativeScenes }
        if ($null -ne $profile.game_identity) { $request.game_identity = $profile.game_identity }
        [IO.File]::WriteAllText($requestPath, ($request | ConvertTo-Json -Depth 5), (New-Object Text.UTF8Encoding($false)))
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $package -ProfileRequestPath $requestPath -ScenePreflightOnly
        if ($LASTEXITCODE) { throw 'package_player.ps1 scene preflight failed.' }
        if ($PreflightOnly) {
            Write-ProfileResult -Path $ResultJson -Ok $true
            exit 0
        }

        $env:JAVA_HOME = $JavaHome; $env:ANDROID_HOME = $AndroidSdk; $env:ANDROID_SDK_ROOT = $AndroidSdk
        $scratchRoot = [IO.Path]::GetFullPath((Join-Path $root 'dist\android'))
        $scratchPackage = Join-Path $scratchRoot ('.profile-package-' + [Guid]::NewGuid())
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $package `
            -ProfileRequestPath $requestPath -OutDir $scratchPackage -AndroidAssetsOnly
        if ($LASTEXITCODE) { throw 'package_player.ps1 failed while packaging profile scenes.' }
        & python (Join-Path $root 'scripts\compile_player_android_vk11.py')
        if ($LASTEXITCODE) { throw 'Android Vulkan 1.1 shader compilation failed.' }
        & python (Join-Path $root 'scripts\gen_player_android_cmake.py')
        if ($LASTEXITCODE) { throw 'Android CMake source generation failed.' }
        & python (Join-Path $root 'scripts\stage_player_android_assets.py') --dist $scratchPackage --out (Join-Path $root 'android\app\build\rt_assets') --all --max-texture ([int]$profile.max_texture)
        if ($LASTEXITCODE) { throw 'Android asset staging failed.' }

        $abis = switch ($profile.abi) { 'arm64' { @('arm64-v8a') } 'x86_64' { @('x86_64') } 'both' { @('arm64-v8a', 'x86_64') } }
        $formats = switch ($profile.format) { 'apk' { @('apk') } 'aab' { @('aab') } 'both' { @('apk', 'aab') } }
        $out = Join-Path $root 'dist\android'; New-Item -ItemType Directory -Force $out | Out-Null
        $stamp = Get-Date -Format 'yyyy-MM-dd_HHmmss'; $gradlew = Join-Path $root 'android\gradlew.bat'
        $env:RT_ANDROID_RELEASE_PROFILE = [IO.Path]::GetFullPath($ReleaseProfileJson)
        $tasks = @($formats | ForEach-Object { if ($_ -eq 'apk') { 'assembleRelease' } else { 'bundleRelease' } })
        $gradleAbi = $abis -join ','
        & $gradlew -p (Join-Path $root 'android') @tasks --no-daemon '-PrtPublishing=true' `
            "-PrtSdl2Dir=$Sdl2Dir" "-PrtSdl2ImageDir=$Sdl2ImageDir" "-PrtAbis=$gradleAbi"
        if ($LASTEXITCODE) { throw "Gradle $($tasks -join ',') failed for $gradleAbi." }
        $verified = foreach ($kind in $formats) {
            $source = if ($kind -eq 'apk') {
                Join-Path $root 'android\app\build\outputs\apk\release\app-release.apk'
            } else {
                Join-Path $root 'android\app\build\outputs\bundle\release\app-release.aab'
            }
            if (-not (Test-Path $source)) { throw "Gradle did not produce $kind for $gradleAbi." }
            if ($kind -eq 'apk') {
                & $apksigner verify --verbose $source | Out-Null
            } else {
                $verifyOutput = & (Join-Path $JavaHome 'bin\jarsigner.exe') '-J-Duser.language=en' `
                    '-J-Duser.country=US' -verify -certs $source | Out-String
                if ($verifyOutput -notmatch '(?im)^jar verified\.' -or
                    $verifyOutput -match '(?i)unsigned entries') {
                    throw 'The AAB is unsigned or its signature does not cover all entries.'
                }
            }
            if ($LASTEXITCODE) { throw "$kind signature verification failed for $gradleAbi." }
            [pscustomobject]@{ Kind = $kind; Source = $source }
        }
        foreach ($artifact in $verified) {
            $target = Join-Path $out "$($profile.application_id)-$($profile.version_code)-$($profile.abi)-$stamp.$($artifact.Kind)"
            Copy-Item -LiteralPath $artifact.Source -Destination $target -ErrorAction Stop
            $profileArtifacts += [IO.Path]::GetFullPath($target)
        }
        Write-ProfileResult -Path $ResultJson -Ok $true -Artifacts $profileArtifacts
        exit 0
    } catch {
        Write-ProfileResult -Path $ResultJson -Ok $false -Error $_.Exception.Message
        Write-Error $_.Exception.Message -ErrorAction Continue
        exit 1
    } finally {
        $env:RT_ANDROID_RELEASE_PROFILE = $previousProfileEnv
        if ($requestPath -and (Test-Path -LiteralPath $requestPath)) {
            Remove-Item -LiteralPath $requestPath -ErrorAction SilentlyContinue
        }
        if ($scratchPackage -and (Test-Path -LiteralPath (Join-Path $scratchPackage '.raytrophi_player_package'))) {
            $resolved = (Resolve-Path -LiteralPath $scratchPackage).Path
            if ((Split-Path -Parent $resolved) -eq $scratchRoot -and
                (Split-Path -Leaf $resolved) -like '.profile-package-*' -and
                -not ((Get-Item -LiteralPath $resolved).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                Remove-Item -LiteralPath $resolved -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
        if ($buildLock) { $buildLock.Dispose() }
    }
}

# --- 1. Tools --------------------------------------------------------------------------------
Write-Step '1/5 Checking tools'
if (-not (Test-Path (Join-Path $JavaHome 'bin\java.exe'))) {
    Stop-Build 'tools' "JDK 17 not found at '$JavaHome'. Pass -JavaHome <path>."
}
if (-not (Test-Path $AndroidSdk)) {
    Stop-Build 'tools' "Android SDK not found at '$AndroidSdk'. Pass -AndroidSdk <path>."
}
foreach ($dir in @($Sdl2Dir, $Sdl2ImageDir)) {
    if (-not (Test-Path $dir)) { Stop-Build 'tools' "SDL source tree not found: '$dir'." }
}
$adb = Join-Path $AndroidSdk 'platform-tools\adb.exe'
if ($Install -and -not (Test-Path $adb)) {
    Stop-Build 'tools' "adb not found at '$adb' (install SDK platform-tools)."
}
$python = (Get-Command python -ErrorAction SilentlyContinue)
if (-not $SkipStage -and -not $python) { Stop-Build 'tools' 'python is not on PATH.' }

$env:JAVA_HOME = $JavaHome
$env:ANDROID_HOME = $AndroidSdk
$env:ANDROID_SDK_ROOT = $AndroidSdk
Write-Host "  JDK      $JavaHome"
Write-Host "  SDK      $AndroidSdk"

# --- 2. Assets -------------------------------------------------------------------------------
if ($SkipStage) {
    Write-Step '2/5 Asset staging skipped (-SkipStage)'
} else {
    Write-Step "2/5 Staging scenes and shaders (max texture $MaxTexture px)"
    # Android ships the Vulkan 1.1 (SPIR-V 1.3) build of the shader set on every device.
    & python (Join-Path $root 'scripts\compile_player_android_vk11.py')
    if ($LASTEXITCODE) {
        Stop-Build 'staging' ('compile_player_android_vk11.py failed: a raster/compute shader ' +
            'does not compile for Vulkan 1.1 (see ERROR lines above).')
    }
    $stageArgs = @((Join-Path $root 'scripts\stage_player_android_assets.py'),
                   '--max-texture', "$MaxTexture")
    if ($Scenes) { $stageArgs += @('--scenes', $Scenes) } else { $stageArgs += '--all' }
    & python @stageArgs
    if ($LASTEXITCODE) {
        Stop-Build 'staging' ('stage_player_android_assets.py failed. If it says dist/RayTrophiPlayer ' +
            'is missing, run scripts/package_player.ps1 -Local first.')
    }
}

# --- 3. Build + 4. Copy ----------------------------------------------------------------------
& python (Join-Path $root 'scripts\gen_player_android_cmake.py')
if ($LASTEXITCODE) {
    Stop-Build 'cmake-gen' 'gen_player_android_cmake.py failed.'
}
$abis = switch ($Abi) {
    'arm64'  { @('arm64-v8a') }
    'x86_64' { @('x86_64') }
    'both'   { @('arm64-v8a', 'x86_64') }
}
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$gradlew = Join-Path $root 'android\gradlew.bat'
$gradleTask = if ($Configuration -eq 'Release') { 'assembleRelease' } else { 'assembleDebug' }
$apkSource = if ($Configuration -eq 'Release') {
    Join-Path $root 'android\app\build\outputs\apk\release\app-release-unsigned.apk'
} else {
    Join-Path $root 'android\app\build\outputs\apk\debug\app-debug.apk'
}
$apksigner = $null
$keystore = Join-Path $env:USERPROFILE '.android\debug.keystore'
if ($Configuration -eq 'Release') {
    $apksigner = Get-ChildItem (Join-Path $AndroidSdk 'build-tools') -Directory -ErrorAction SilentlyContinue |
        Sort-Object { [version]($_.Name -replace '[^0-9.].*$', '') } -Descending |
        ForEach-Object { Join-Path $_.FullName 'apksigner.bat' } |
        Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $apksigner) { Stop-Build 'tools' 'apksigner.bat not found under Android SDK build-tools.' }
    if (-not (Test-Path $keystore)) {
        Stop-Build 'tools' ('Debug keystore missing: ' + $keystore + '. Build one Debug APK first ' +
            '(Gradle creates it) or pass -Configuration Debug.')
    }
}
$stamp = Get-Date -Format 'yyyy-MM-dd_HHmm'
$built = @()

foreach ($abiName in $abis) {
    Write-Step "3/5 Gradle build for $abiName (first build compiles all C++ with the NDK: slow)"
    if (Test-Path $apkSource) { Remove-Item $apkSource -Force }
    & $gradlew -p (Join-Path $root 'android') $gradleTask --no-daemon `
        "-PrtSdl2Dir=$Sdl2Dir" "-PrtSdl2ImageDir=$Sdl2ImageDir" "-PrtAbis=$abiName"
    if ($LASTEXITCODE -or -not (Test-Path $apkSource)) {
        Stop-Build "gradle ($abiName)" 'Build failed; the first compiler/linker error above is the cause.'
    }

    Write-Step "4/5 Copying APK ($abiName)"
    $short = if ($abiName -eq 'arm64-v8a') { 'arm64' } else { $abiName }
    $suffix = if ($Configuration -eq 'Release') { 'release' } else { 'debug' }
    $target = Join-Path $OutputDir "RayTrophiPlayer-$short-$suffix-$stamp.apk"
    if ($Configuration -eq 'Release') {
        & $apksigner sign --ks $keystore --ks-pass pass:android --key-pass pass:android `
            --ks-key-alias androiddebugkey --out $target $apkSource
        if ($LASTEXITCODE -or -not (Test-Path $target)) {
            Stop-Build "sign ($abiName)" 'apksigner failed; see the message above.'
        }
    } else {
        Copy-Item $apkSource $target -Force
    }
    $size = [math]::Round((Get-Item $target).Length / 1MB, 1)
    Write-Host "  $target ($size MB)"
    $built += [pscustomobject]@{ Abi = $abiName; Path = $target }
}

# --- 5. Install ------------------------------------------------------------------------------
if (-not $Install) {
    Write-Step '5/5 Install skipped (add -Install to install with adb)'
} else {
    Write-Step '5/5 Installing'
    $devices = & $adb devices | Select-Object -Skip 1 | Where-Object { $_ -match '\tdevice$' } |
        ForEach-Object { ($_ -split "`t")[0] }
    if (-not $devices) {
        Stop-Build 'install' ('No device in `adb devices`. Phone: enable USB debugging and accept ' +
            'the prompt. Emulator: start it first.')
    }
    $serial = $Device
    if (-not $serial) {
        if (@($devices).Count -gt 1) {
            Stop-Build 'install' ("More than one device attached ($($devices -join ', ')). " +
                'Pass -Device <serial>.')
        }
        $serial = @($devices)[0]
    }
    # An emulator reports x86_64, a phone arm64-v8a: install the matching APK.
    $deviceAbi = (& $adb -s $serial shell getprop ro.product.cpu.abi).Trim()
    $apk = $built | Where-Object { $_.Abi -eq $deviceAbi } | Select-Object -First 1
    if (-not $apk) {
        Stop-Build 'install' ("Device $serial is $deviceAbi but this run built " +
            "$($built.Abi -join ', '). Rerun with the matching -Abi.")
    }
    & $adb -s $serial install -r $apk.Path
    if ($LASTEXITCODE) { Stop-Build 'install' "adb install failed on $serial." }
    Write-Host "  Installed on $serial ($deviceAbi)."
}

$minutes = [math]::Round(((Get-Date) - $started).TotalMinutes, 1)
Write-Host ''
Write-Host "DONE in $minutes min." -ForegroundColor Green
$built | ForEach-Object { Write-Host "  $($_.Path)" }
if ($buildLock) { $buildLock.Dispose() }
