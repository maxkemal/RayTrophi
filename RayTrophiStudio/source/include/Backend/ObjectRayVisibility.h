#pragma once

// Per-object ray visibility: "seen by the camera" and "casts shadows" as two
// independent flags, on top of the existing visible/hidden switch.
//
// The flags are carried by the instance MASK byte that both Vulkan paths already
// own, so no instance struct changes layout:
//   - Vulkan RT TLAS: camera/bounce/reflection rays cull with RT_MASK_CAMERA
//     (0xFE), direct-light shadow rays with RT_MASK_DIRECT_SHADOW (0x05); see
//     shaders/rt_payload.glsl.
//   - Raster: the same byte lives in RasterInstance::mask; the instance upload
//     turns it into two per-instance flags the vertex shaders read (main pass
//     drops camera-hidden instances, shadow passes drop shadow-hidden ones).
//   - RayFusion builds its TLAS from RasterInstance::mask, so it inherits both.
//
// ★ Mask values must never be exactly 0x02 or 0x08: those route an instance to
// the volume hit groups (VulkanVolumeStageSplit.h). 0x01 and 0xF0 are safe.
// OptiX (frozen) and the CPU renderer ignore these flags.

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>

namespace RayVisibility {

struct Flags {
    bool camera = true;
    bool shadow = true;
    bool isDefault() const { return camera && shadow; }
};

constexpr uint8_t kMaskBoth = 0xFFu;
constexpr uint8_t kMaskShadowOnly = 0x01u;   // seen only by shadow/AO probes
constexpr uint8_t kMaskCameraOnly = 0xF0u;   // seen by camera rays, casts no shadow
constexpr uint8_t kCameraCull = 0xFEu;       // == RT_MASK_CAMERA
constexpr uint8_t kShadowCull = 0x05u;       // == RT_MASK_DIRECT_SHADOW

inline uint8_t maskFor(const Flags& f) {
    if (f.camera && f.shadow) return kMaskBoth;
    if (f.shadow) return kMaskShadowOnly;
    if (f.camera) return kMaskCameraOnly;
    return 0u;
}

// Raster flags derived from an instance mask (0 = hidden, handled elsewhere).
inline bool cameraHidden(uint8_t mask) { return mask != 0u && (mask & kCameraCull) == 0u; }
inline bool shadowHidden(uint8_t mask) { return mask != 0u && (mask & kShadowCull) == 0u; }

// Raster instance upload: a column-major model matrix has two unused slots in
// its last row (model[7] = col1.w, model[11] = col2.w; model[3] already holds the
// object random). The vertex shaders read them as flags and zero them before
// building the matrix:
//   col1.w > 0.5 -> hidden from the camera (main pass, depth prepass, picking)
//   col2.w > 0.5 -> casts no shadow (shadow atlas passes)
inline void packRasterFlags(uint8_t mask, float model[16]) {
    model[7] = cameraHidden(mask) ? 1.0f : 0.0f;
    model[11] = shadowHidden(mask) ? 1.0f : 0.0f;
}

namespace detail {
struct Table {
    std::mutex mutex;
    std::unordered_map<std::string, Flags> flags;
    std::atomic<size_t> count{0};
};
inline Table& table() {
    static Table t;
    return t;
}
}  // namespace detail

// True when any object carries non-default flags (cheap; no lock).
inline bool any() {
    return detail::table().count.load(std::memory_order_acquire) != 0;
}

inline Flags get(const std::string& name) {
    auto& t = detail::table();
    if (t.count.load(std::memory_order_acquire) == 0) return {};
    std::lock_guard<std::mutex> lock(t.mutex);
    auto it = t.flags.find(name);
    return it == t.flags.end() ? Flags{} : it->second;
}

// Returns true when the stored flags changed.
inline bool set(const std::string& name, const Flags& f) {
    if (name.empty()) return false;
    auto& t = detail::table();
    std::lock_guard<std::mutex> lock(t.mutex);
    auto it = t.flags.find(name);
    const Flags previous = it == t.flags.end() ? Flags{} : it->second;
    if (f.isDefault()) {
        if (it != t.flags.end()) t.flags.erase(it);
    } else {
        t.flags[name] = f;
    }
    t.count.store(t.flags.size(), std::memory_order_release);
    return previous.camera != f.camera || previous.shadow != f.shadow;
}

inline void clear() {
    auto& t = detail::table();
    std::lock_guard<std::mutex> lock(t.mutex);
    t.flags.clear();
    t.count.store(0, std::memory_order_release);
}

inline std::unordered_map<std::string, Flags> snapshot() {
    auto& t = detail::table();
    std::lock_guard<std::mutex> lock(t.mutex);
    return t.flags;
}

// Mask for a backend instance. Instance node names may carry a per-material
// suffix ("Name_mat_3", see matchesNodeNameForInstance); the object's flags apply.
inline uint8_t maskForNode(const std::string& instanceNodeName) {
    auto& t = detail::table();
    if (instanceNodeName.empty() || t.count.load(std::memory_order_acquire) == 0) return kMaskBoth;
    std::lock_guard<std::mutex> lock(t.mutex);
    auto it = t.flags.find(instanceNodeName);
    if (it == t.flags.end()) {
        const size_t cut = instanceNodeName.rfind("_mat_");
        if (cut == std::string::npos || cut == 0) return kMaskBoth;
        it = t.flags.find(instanceNodeName.substr(0, cut));
        if (it == t.flags.end()) return kMaskBoth;
    }
    return maskFor(it->second);
}

}  // namespace RayVisibility
