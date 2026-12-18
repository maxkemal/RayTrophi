#pragma once

// ===========================================================================
// Per-group scatter shadow policy (P2, docs/dev/SCATTER_LOD_SHADOW_POLICY.md).
//
// Controls whether a scatter group casts shadows, which cascades/distances it
// participates in, and which LOD level is bound when drawing shadow depth
// (without changing the camera-independent instance subsets/ranges).
//
// ★★ Single source of truth: backend, shadow pass, API, IPC, Python and UI
//   all call resolve(); nothing else may interpret `mode` or invent defaults.
// ===========================================================================

#include <cstdint>
#include <cstring>
#include <string>

namespace ScatterShadowPolicy {

enum class Mode : std::uint8_t {
    Auto = 0, // small wind foliage -> Near + bias 1; trees -> All + bias 1; rocks -> All + bias 0
    None = 1, // casts no shadows
    Near = 2, // nearest sun cascade (ordinal 0) only (+ local lights within distance_m)
    All  = 3, // all sun cascades & local lights (within distance_m if > 0)
};

inline constexpr float kAutoSmallFoliageMaxRadius = 2.0f; // m
inline constexpr float kAutoSmallFoliageDistanceM = 25.0f;
inline constexpr int   kAutoFoliageLodBias        = 1;
inline constexpr int   kMaxLodBias                = 2;
inline constexpr float kMaxDistanceM              = 10000.0f;

// Stored per scatter group (InstanceGroup::shadow, RTP "shadow").
struct Settings {
    std::uint8_t mode = static_cast<std::uint8_t>(Mode::Auto);
    float distance_m = 0.0f;   // 0 = auto/unlimited
    std::int8_t lod_bias = 0;  // 0..2; in Auto: +1 for foliage, 0 for rocks/props
};

// What the shadow pass actually applies.
struct Resolved {
    Mode effective_mode = Mode::All;
    float distance_m = 0.0f;
    int lod_bias = 0;
};

inline Mode modeOf(const Settings& s) {
    return s.mode <= static_cast<std::uint8_t>(Mode::All)
        ? static_cast<Mode>(s.mode)
        : Mode::Auto;
}

inline float clampDistance(float v) {
    if (!(v > 0.0f)) {
        return 0.0f;
    }
    return v > kMaxDistanceM ? kMaxDistanceM : v;
}

inline int clampBias(int v) {
    if (v < 0) {
        return 0;
    }
    return v > kMaxLodBias ? kMaxLodBias : v;
}

inline Resolved resolve(const Settings& s, bool foliage, float maxRadius = 0.0f) {
    Resolved r;
    const Mode m = modeOf(s);
    switch (m) {
    case Mode::None:
        r.effective_mode = Mode::None;
        r.distance_m = 0.0f;
        r.lod_bias = 0;
        return r;
    case Mode::Near:
        r.effective_mode = Mode::Near;
        r.distance_m = clampDistance(s.distance_m);
        r.lod_bias = clampBias(s.lod_bias);
        return r;
    case Mode::All:
        r.effective_mode = Mode::All;
        r.distance_m = clampDistance(s.distance_m);
        r.lod_bias = clampBias(s.lod_bias);
        return r;
    case Mode::Auto:
    default: {
        const bool smallFoliage =
            foliage && (maxRadius <= 0.0f || maxRadius <= kAutoSmallFoliageMaxRadius);
        if (smallFoliage) {
            r.effective_mode = Mode::Near;
            r.distance_m = kAutoSmallFoliageDistanceM;
            r.lod_bias = kAutoFoliageLodBias;
        } else if (foliage) {
            // Large wind foliage (trees): cast in all cascades, using LOD1+ in shadows.
            r.effective_mode = Mode::All;
            r.distance_m = 0.0f;
            r.lod_bias = kAutoFoliageLodBias;
        } else {
            r.effective_mode = Mode::All;
            r.distance_m = 0.0f;
            r.lod_bias = 0;
        }
        return r;
    }
    }
}

inline const char* modeName(Mode m) {
    switch (m) {
    case Mode::None: return "none";
    case Mode::Near: return "near";
    case Mode::All:  return "all";
    case Mode::Auto:
    default:         return "auto";
    }
}

inline bool parseMode(const std::string& text, Mode& out) {
    if (text == "auto") { out = Mode::Auto; return true; }
    if (text == "none") { out = Mode::None; return true; }
    if (text == "near") { out = Mode::Near; return true; }
    if (text == "all")  { out = Mode::All;  return true; }
    return false;
}

inline std::uint32_t floatBits(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

inline std::uint64_t signature(std::uint64_t h, const Resolved& r) {
    auto mix = [&h](std::uint32_t v) { h = (h ^ v) * 1099511628211ull; };
    mix(static_cast<std::uint32_t>(r.effective_mode));
    mix(floatBits(r.distance_m));
    mix(static_cast<std::uint32_t>(r.lod_bias));
    return h;
}

// Target LOD level (0 = full, 1 = LOD1, 2 = LOD2) for shadow depth rendering.
// ★ The same for EVERY view of a caster -- no per-cascade step. A step (LOD1
//   in the nearest sun cascade, LOD2 beyond) made a tree's canopy denser
//   inside the ~5 m nearest cascade of an FPS camera: sun gaps on the ground
//   closed as the player walked up to them (RoadValley fir, 2026-12-15).
//   Cheaper distant shadows come from lod_bias, which applies everywhere.
inline int targetShadowLodLevel(const Resolved& r, bool /*perspective*/, unsigned /*cascadeOrdinal*/) {
    return clampBias(r.lod_bias);
}

// True when a scatter caster should be skipped for this shadow view.
inline bool rejectsView(const Resolved& r, bool perspective, unsigned cascadeOrdinal) {
    if (r.effective_mode == Mode::None) {
        return true;
    }
    if (!perspective && r.effective_mode == Mode::Near && cascadeOrdinal > 0u) {
        return true;
    }
    return false;
}

} // namespace ScatterShadowPolicy
