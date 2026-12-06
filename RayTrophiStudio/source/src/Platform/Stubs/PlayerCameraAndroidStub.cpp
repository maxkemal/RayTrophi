// Android stub for the camera/perception bridge (replaces Core/PlayerCamera.cpp and
// UI/PlayerOperatorCameraUI.cpp). Everything else in the operator layer (library, game settings,
// hidden objects, display, audio, IPC) is the shared code and runs on Android. The camera needs
// a Windows Media Foundation device and a Python worker child process, neither exists here:
// every command returns an explicit error and the status reports an empty device catalog.
#include "Core/PlayerCamera.h"
#include "Game/HudDeviceInsets.h"
#include "../../UI/PlayerOperatorWidgets.h"

#if defined(__ANDROID__)
#include <jni.h>

#include <algorithm>
#include <atomic>
#include <cmath>

namespace {
std::atomic<float> g_hud_inset_left_fraction{0.0f};
std::atomic<float> g_hud_inset_top_fraction{0.0f};
std::atomic<float> g_hud_inset_right_fraction{0.0f};
std::atomic<float> g_hud_inset_bottom_fraction{0.0f};

float clampInsetFraction(float value) {
    return std::isfinite(value) ? std::clamp(value, 0.0f, 1.0f) : 0.0f;
}
} // namespace

extern "C" JNIEXPORT void JNICALL
Java_com_raytrophi_player_PlayerActivity_nativeSetHudDeviceInsets(
    JNIEnv *, jclass, jfloat left, jfloat top, jfloat right, jfloat bottom) {
    // Java supplies fractions of the current decor view. Atomics make the
    // UI-thread callback safe to consume from the render thread without a JNI
    // call or lock on every HUD draw.
    g_hud_inset_left_fraction.store(clampInsetFraction(left), std::memory_order_relaxed);
    g_hud_inset_top_fraction.store(clampInsetFraction(top), std::memory_order_relaxed);
    g_hud_inset_right_fraction.store(clampInsetFraction(right), std::memory_order_relaxed);
    g_hud_inset_bottom_fraction.store(clampInsetFraction(bottom), std::memory_order_relaxed);
}

namespace Game {
std::array<float, 4> hudDeviceInsets(float width, float height) {
    const float safe_width = std::max(0.0f, width);
    const float safe_height = std::max(0.0f, height);
    return {
        g_hud_inset_left_fraction.load(std::memory_order_relaxed) * safe_width,
        g_hud_inset_top_fraction.load(std::memory_order_relaxed) * safe_height,
        g_hud_inset_right_fraction.load(std::memory_order_relaxed) * safe_width,
        g_hud_inset_bottom_fraction.load(std::memory_order_relaxed) * safe_height,
    };
}
} // namespace Game
#endif

namespace AppRuntime {
struct PlayerCamera::Impl {};

PlayerCamera::PlayerCamera() = default;
PlayerCamera::~PlayerCamera() = default;

rtapi::Result PlayerCamera::command(const std::string &, const nlohmann::json &) {
    return rtapi::Result::fail("camera input is not available on Android");
}
nlohmann::json PlayerCamera::status() {
    return {{"active", false},
            {"state", "unavailable"},
            {"catalog", {{"devices", nlohmann::json::array()}}}};
}
void PlayerCamera::tick() {}
ImTextureData *PlayerCamera::preview(SDL_Renderer *) {
    return nullptr;
}
} // namespace AppRuntime

namespace PlayerConsole {
// The console hides the Camera page on Android; this keeps the symbol linked.
void camera(SDL_Renderer *) {}
} // namespace PlayerConsole
