# RayTrophi Player - Android (touch build)

Plan and status: `docs/dev/PLAYER_ANDROID_PORT.md`. This folder is the Gradle + CMake project.
The native source list is NOT hand-written: it is generated from the same inputs as the Windows
Player (`RayTrophiStudio.vcxproj` + `scripts/player_include_manifest.json`) plus the Android overlay
`scripts/player_android_manifest.json` (exclusions, stubs, flags, dependency variables).

## Prerequisites (one-time)

- JDK 17 and the included Gradle 8.11.1 wrapper.
- Android SDK with platform 34, Android SDK Build Tools, and Platform-Tools for the
  local test lane (`adb` is only needed for device install/acceptance).
- NDK `27.3.13750724` for local test builds and CMake `3.22.1`.
- SDL2 **source** tree (2.30.x) and SDL2_image source tree. They provide the `org.libsdl.app.*` Java
  classes (`<SDL2>/android-project/app/src/main/java`) and are built by this CMake via `add_subdirectory`.
- A device or emulator with Vulkan 1.2 (x86_64 image with gfxstream, or Mali-G57 class or better).

The signed Studio release profile uses platform 36 and NDK `28.2.13676358`.
See [Player packaging](../docs/dev/PLAYER_PACKAGING.md) for the release workflow.

### New-machine setup

Install the Android toolchain and SDL source trees alongside Studio.
Install JDK 17 separately. Install Android SDK Platform 34 (test) or
Platform 36 (publishing), Build Tools `35.0.0`, NDK `27.3.13750724` (test) or
`28.2.13676358` (publishing), and CMake `3.22.1` using Android Studio's SDK
Manager or the official [`sdkmanager`](https://developer.android.com/tools/sdkmanager).
Keep the SDL2 and SDL2_image **source** trees available as described above.

Before running PowerShell, set `JAVA_HOME`, `ANDROID_SDK_ROOT` (or pass
`-AndroidSdk`), `RT_ANDROID_SDL2_DIR`, and `RT_ANDROID_SDL2_IMAGE_DIR` (or pass
the corresponding script arguments). The Gradle wrapper downloads Gradle.
With the SDK licenses accepted, Gradle can also fetch required SDK packages.
Studio's publishing preflight expects the pinned platform, NDK and CMake
to be installed before the Gradle build starts.
The Studio Android Release preflight checks API 36 and NDK
`28.2.13676358`. Run Studio from the source workspace so the card can find
`scripts/Build-PlayerApk.ps1` and the build sources. A prebuilt signed APK can
be installed directly on the device. `-Install` uses `adb` from Platform-Tools.

Official references: [Android Studio install](https://developer.android.com/studio/install),
[SDK Manager](https://developer.android.com/tools/sdkmanager).

## Dependency variables

| CMake variable (Gradle property) | What |
|---|---|
| `RT_SDL2_DIR` (`rtSdl2Dir`) | SDL2 source tree |
| `RT_SDL2_IMAGE_DIR` (`rtSdl2ImageDir`) | SDL2_image source tree |

Jolt, ozz-animation, imgui, miniz and xatlas are compiled from `RayTrophiStudio/external`.

## Build

**One command (use this):** `scripts/Build-PlayerApk.ps1` stages assets, builds, copies the APK to
`E:/rt_android_build/RayTrophiPlayer-<abi>-<date>.apk` and optionally installs it. adb does not
need to be on PATH (it is taken from the SDK).

```powershell
.\scripts\Build-PlayerApk.ps1                      # arm64 (phones/tablets), all scenes
.\scripts\Build-PlayerApk.ps1 -Abi x86_64 -Install # emulator
.\scripts\Build-PlayerApk.ps1 -Abi both -Install -Device <serial>
```

Manual steps, for reference:

```
python scripts/gen_player_android_cmake.py          # regenerate android/app/src/main/cpp/player_sources.cmake
python scripts/gen_player_android_cmake.py --check  # staleness check
cd android
gradle assembleDebug -PrtSdl2Dir=<path> -PrtSdl2ImageDir=<path>
```

Rerun the generator after adding or removing a source in the Studio vcxproj, or after editing
`scripts/player_android_manifest.json`; `--check` fails when the checked-in fragment is stale.

## Assets

`app/src/main/assets/` is filled by batch A4 (shaders `.spv` + scene). See the README there.
