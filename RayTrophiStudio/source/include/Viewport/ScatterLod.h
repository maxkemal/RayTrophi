#pragma once

// ===========================================================================
// Scatter level-of-detail chain: per-source LOD meshes selected on the GPU by
// projected screen size (raster_cull.comp).
//
//   LOD0  the authored source mesh
//   LOD1  component-thinned or QEM-simplified copy, ~lod1_keep of the area/tris
//   LOD2  component-thinned or QEM-simplified copy, ~lod2_keep of the area/tris
//   proxy the existing cross-ribbon card (ensureScatterProxyMesh)
//   cull  dropped from main view + depth prepass below cull_px (shadows untouched)
//
// Selection metric: the projected DIAMETER of the instance's world bounding
// sphere, in pixels of the current viewport height. An instance whose
// diameter is below lod1_px draws LOD1, below lod2_px LOD2, below proxy_px the
// proxy. Each threshold is jittered per instance (stable hash) so a level
// change is a dissolve band, never a sweeping line.
//
// ★★ This header is the ONE place where the stored per-group settings meet
//   their defaults. Backend, API, IPC, Python and the panel all call
//   resolve(); nothing else may interpret `mode` or invent a default.
//
// ★ Independent of the viewport quality preset. The preset drives only the
//   triangle-target budget (kFlagLodSplit); the chain is a per-group choice,
//   so the game's "full" preset gets it too.
// ===========================================================================

#include <cstdint>
#include <cstring>
#include <string>

namespace ScatterLod {

enum class Mode : std::uint8_t {
    Auto   = 0,  // default thresholds; proxy card only for wind foliage
    Custom = 1,  // authored thresholds and keep fractions
    Off    = 2,  // source mesh at every distance
};

// Defaults, bounding-sphere diameter in pixels. A 1.4 m plant at 73 deg
// vertical FOV, 720p: LOD1 beyond ~4 m, LOD2 beyond ~11 m, proxy beyond ~43 m,
// cull beyond ~115 m.
inline constexpr float kAutoLod1Px  = 160.0f;
inline constexpr float kAutoLod2Px  = 64.0f;
inline constexpr float kAutoProxyPx = 16.0f;
inline constexpr float kAutoCullPx  = 6.0f;
inline constexpr float kAutoCullMaxRadius = 2.0f; // m, small foliage only in Auto

// Large / dense meshes (e.g. trees, hero rocks): a 10 m spruce with 68k tris
// at 160 px stays full-detail out to ~30 m. Higher thresholds switch it to
// LOD1 around ~13 m (still >2x sub-pixel density) and LOD2 around ~35 m.
// Measured in a 2.5 M plant forest at 1080p: triangles, not shading, are the
// frame (64 M drawn twice). 900 / 300 / 120 px looks the same as 360 / 140 / 90.
inline constexpr std::uint32_t kAutoTreeMinTriangles = 8000u;
inline constexpr float kAutoTreeMinRadius  = 2.5f;   // m
inline constexpr float kAutoTreeLod1Px     = 900.0f;
inline constexpr float kAutoTreeLod2Px     = 300.0f;
inline constexpr float kAutoTreeProxyPx    = 120.0f;

// Fraction of the thinnable components' AREA (or QEM triangles) kept. The
// kept components are widened to give back part of the lost coverage.
inline constexpr float kAutoLod1Keep = 0.5f;
inline constexpr float kAutoLod2Keep = 0.2f;
// Half-width of the per-instance threshold jitter (0.15 => [0.85x, 1.15x]).
inline constexpr float kBandWidth = 0.15f;

// Stored per scatter group (InstanceGroup::lod, RTP "lod").
struct Settings {
    std::uint8_t mode = static_cast<std::uint8_t>(Mode::Auto);
    // Custom only. 0 disables that level.
    float lod1_px = kAutoLod1Px;
    float lod2_px = kAutoLod2Px;
    float proxy_px = kAutoProxyPx;
    float cull_px = kAutoCullPx;
    // Custom only. Changing these rebuilds the LOD meshes.
    float lod1_keep = kAutoLod1Keep;
    float lod2_keep = kAutoLod2Keep;
};

// What the GPU and the mesh builder actually apply.
struct Resolved {
    bool enabled = false;
    float lod1_px = 0.0f;
    float lod2_px = 0.0f;
    float proxy_px = 0.0f;
    float cull_px = 0.0f;
    float lod1_keep = kAutoLod1Keep;
    float lod2_keep = kAutoLod2Keep;
};

inline Mode modeOf(const Settings& s) {
    return s.mode <= static_cast<std::uint8_t>(Mode::Off) ? static_cast<Mode>(s.mode)
                                                          : Mode::Auto;
}

inline float clampKeep(float v, float fallback) {
    if (!(v > 0.0f)) return fallback;      // NaN or <= 0
    return v < 0.02f ? 0.02f : (v > 0.95f ? 0.95f : v);
}

inline float clampPx(float v) {
    if (!(v > 0.0f)) return 0.0f;
    return v > 4096.0f ? 4096.0f : v;
}

// foliage: wind-animated, non-transient group. The cross-ribbon proxy is a
// foliage silhouette; on a rock it reads as a flat card, so Auto keeps rocks
// on real geometry. sourceTriangles / boundingRadius let Auto pick the
// tree/dense-mesh threshold profile and gate cull_px to small foliage only.
inline Resolved resolve(const Settings& s,
                        bool foliage,
                        std::uint32_t sourceTriangles = 0,
                        float boundingRadius = 0.0f) {
    Resolved r;
    switch (modeOf(s)) {
    case Mode::Off:
        return r;
    case Mode::Custom: {
        r.lod1_px = clampPx(s.lod1_px);
        r.lod2_px = clampPx(s.lod2_px);
        r.proxy_px = clampPx(s.proxy_px);
        r.cull_px = clampPx(s.cull_px);
        // Thresholds must not cross: a deeper level never starts nearer.
        if (r.lod2_px > r.lod1_px && r.lod1_px > 0.0f) r.lod2_px = r.lod1_px;
        const float lastMesh = r.lod2_px > 0.0f ? r.lod2_px : r.lod1_px;
        if (lastMesh > 0.0f && r.proxy_px > lastMesh) {
            r.proxy_px = lastMesh;
        }
        const float cullCap = r.proxy_px > 0.0f ? r.proxy_px : lastMesh;
        if (r.cull_px > cullCap && cullCap > 0.0f) r.cull_px = cullCap;
        r.lod1_keep = clampKeep(s.lod1_keep, kAutoLod1Keep);
        r.lod2_keep = clampKeep(s.lod2_keep, kAutoLod2Keep);
        if (r.lod2_keep > r.lod1_keep) r.lod2_keep = r.lod1_keep;
        r.enabled = r.lod1_px > 0.0f || r.lod2_px > 0.0f ||
                    r.proxy_px > 0.0f || r.cull_px > 0.0f;
        return r;
    }
    case Mode::Auto:
    default: {
        const bool largeOrDense = (sourceTriangles >= kAutoTreeMinTriangles) ||
                                  (boundingRadius >= kAutoTreeMinRadius);
        const bool smallFoliage = foliage &&
                                  (boundingRadius <= 0.0f || boundingRadius <= kAutoCullMaxRadius);
        r.enabled = true;
        r.lod1_px = largeOrDense ? kAutoTreeLod1Px : kAutoLod1Px;
        r.lod2_px = largeOrDense ? kAutoTreeLod2Px : kAutoLod2Px;
        r.proxy_px = foliage && !smallFoliage ? kAutoTreeProxyPx : 0.0f;
        r.cull_px = smallFoliage ? kAutoCullPx : 0.0f;
        return r;
    }
    }
}

inline const char* modeName(Mode m) {
    switch (m) {
    case Mode::Custom: return "custom";
    case Mode::Off: return "off";
    case Mode::Auto:
    default: return "auto";
    }
}

inline bool parseMode(const std::string& text, Mode& out) {
    if (text == "auto") { out = Mode::Auto; return true; }
    if (text == "custom") { out = Mode::Custom; return true; }
    if (text == "off") { out = Mode::Off; return true; }
    return false;
}

inline std::uint32_t floatBits(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

// Change detector for the cull bindings (thresholds, on/off). Includes the
// resolved values so an equivalent edit stays silent.
inline std::uint64_t bindingSignature(std::uint64_t h, int groupId, const Resolved& r) {
    auto mix = [&h](std::uint32_t v) { h = (h ^ v) * 1099511628211ull; };
    mix(static_cast<std::uint32_t>(groupId + 1));
    mix(r.enabled ? 1u : 0u);
    mix(floatBits(r.lod1_px));
    mix(floatBits(r.lod2_px));
    mix(floatBits(r.proxy_px));
    mix(floatBits(r.cull_px));
    return h;
}

// The keep fractions are baked into the LOD meshes; a change needs a mesh
// rebuild, not just new bindings.
inline bool sameMeshes(const Resolved& a, const Resolved& b) {
    return a.lod1_keep == b.lod1_keep && a.lod2_keep == b.lod2_keep;
}

} // namespace ScatterLod
