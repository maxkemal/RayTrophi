#pragma once
// Standalone, platform-independent grass tuft geometry generator.
// Emits a single tuft in local space (+Y up, metres, root base at origin) into
// the existing Vegetation::BuildResult / Part contract without modifying it.
// Standard library only: no renderer, Vulkan, or Python dependencies.

#include "Vegetation/VegetationBuild.h"

#include <array>
#include <cstdint>
#include <string>

namespace Vegetation {

enum class GrassTuftDetail : uint8_t {
    Low = 0,  // 2 vertical segments per blade (3 triangles / blade)
    High = 1, // 5 vertical segments per blade (9 triangles / blade)
};

// All dimensions are in metres. Colours are linear RGB.
struct GrassTuftParams {
    uint64_t seed = 1;
    uint32_t bladeCount = 32;        // [1, 1024]
    float clumpRadius = 0.08f;       // [0.0, 2.0]
    float bladeHeight = 0.28f;       // [0.01, 5.0]
    float heightVariation = 0.25f;   // [0.0, 0.9] fractional +/- around bladeHeight
    float bladeWidth = 0.014f;       // [0.001, 0.5]
    float widthVariation = 0.20f;    // [0.0, 0.8] fractional +/- around bladeWidth
    float bend = 0.35f;              // [0.0, 2.0] arch droop factor relative to height
    float bendVariation = 0.30f;     // [0.0, 0.9] fractional +/- around bend
    float tilt = 0.22f;              // [0.0, 1.2] outward base lean in radians
    float tiltSpread = 0.18f;        // [0.0, 0.8] random tilt jitter in radians
    float taper = 0.85f;             // [0.0, 1.0] 1.0 tapers to a sharp point at the tip
    std::array<float, 3> rootColor{0.055f, 0.115f, 0.032f};
    std::array<float, 3> tipColor{0.235f, 0.390f, 0.095f};
    GrassTuftDetail detail = GrassTuftDetail::High;
};

// Parameter bounds used by both validation and authoring UIs.
struct GrassTuftLimits {
    static constexpr uint32_t kMinBlades = 1u;
    static constexpr uint32_t kMaxBlades = 1024u;
    static constexpr float kMinClumpRadius = 0.0f;
    static constexpr float kMaxClumpRadius = 2.0f;
    static constexpr float kMinHeight = 0.01f;
    static constexpr float kMaxHeight = 5.0f;
    static constexpr float kMaxHeightVariation = 0.9f;
    static constexpr float kMinWidth = 0.001f;
    static constexpr float kMaxWidth = 0.5f;
    static constexpr float kMaxWidthVariation = 0.8f;
    static constexpr float kMaxBend = 2.0f;
    static constexpr float kMaxBendVariation = 0.9f;
    static constexpr float kMaxTilt = 1.2f;
    static constexpr float kMaxTiltSpread = 0.8f;
};

inline constexpr const char* kGrassTuftGeneratorVersion = "grass-tuft-v1";

// Ready-to-use profile presets for common ground cover silhouettes.
GrassTuftParams grassTuftFlatLawnPreset(uint64_t seed = 101);
GrassTuftParams grassTuftShortMeadowPreset(uint64_t seed = 202);
GrassTuftParams grassTuftSparseTallPreset(uint64_t seed = 303);

// Validates finiteness and limits. Returns empty string on success, otherwise "field: reason".
std::string validateGrassTuftParams(const GrassTuftParams& params);

// Builds a single grass tuft into BuildResult::parts[0] (Slot::Leaf).
// Pure and stateless: identical seed and blade order always produce bit-identical output,
// independent of thread count.
//
// Material limitation note: Vegetation::Material currently expects a bark/leaf texture atlas
// pair. This generator emits vertex positions, normals, linear root-to-tip vertex colours,
// UVs (u in [0, 1] across width, v = 1 at root -> v = 0 at tip), and indices only; callers
// should bind a suitable double-sided grass material in the renderer or scatter layer.
BuildResult buildGrassTuft(const GrassTuftParams& params);

} // namespace Vegetation
