#pragma once
// Standalone, platform-independent fern clump geometry generator.
// Emits arching frond rachises (Slot::Bark) and paired pinnae leaflets
// (Slot::Leaf) in local space (+Y up, metres, root base at origin) into the
// existing Vegetation::BuildResult / Part contract without modifying it.
// Standard library only: no renderer, Vulkan, or Python dependencies.

#include "Vegetation/VegetationBuild.h"

#include <array>
#include <cstdint>
#include <string>

namespace Vegetation {

enum class FernDetail : uint8_t {
    Low = 0,  // 3-sided rachis, fewer pinnae segments
    High = 1, // 4-sided rachis, smoother arching fronds
};

// All dimensions are in metres. Colours are linear RGB.
struct FernParams {
    uint64_t seed = 1;
    uint32_t frondCount = 11;        // [1, 36] fronds radiating from crown
    uint32_t pinnaePairs = 14;       // [2, 32] leaflet pairs per frond
    float clumpRadius = 0.045f;      // [0.0, 0.5] basal crown radius at y = 0
    float frondLength = 0.72f;       // [0.1, 3.5] total frond length
    float lengthVariation = 0.22f;   // [0.0, 0.75] fractional +/- variation
    float frondWidth = 0.20f;        // [0.03, 1.2] widest total width across pinnae
    float pitch = 0.72f;             // [0.15, 1.45] initial upward launch angle (rad)
    float arch = 0.85f;              // [0.0, 2.0] outward droop curvature along frond
    float stemRadius = 0.0045f;      // [0.001, 0.04] rachis base radius
    float leafletTilt = 0.22f;       // [-0.5, 0.8] upward V-angle of pinnae
    std::array<float, 3> stemColor{0.055f, 0.145f, 0.028f};
    std::array<float, 3> baseColor{0.042f, 0.135f, 0.028f};
    std::array<float, 3> tipColor{0.175f, 0.340f, 0.068f};
    FernDetail detail = FernDetail::High;
};

struct FernLimits {
    static constexpr uint32_t kMinFronds = 1u;
    static constexpr uint32_t kMaxFronds = 36u;
    static constexpr uint32_t kMinPinnaePairs = 2u;
    static constexpr uint32_t kMaxPinnaePairs = 32u;
    static constexpr float kMaxClumpRadius = 0.5f;
    static constexpr float kMinFrondLength = 0.1f;
    static constexpr float kMaxFrondLength = 3.5f;
    static constexpr float kMaxLengthVariation = 0.75f;
    static constexpr float kMinFrondWidth = 0.03f;
    static constexpr float kMaxFrondWidth = 1.2f;
    static constexpr float kMinPitch = 0.15f;
    static constexpr float kMaxPitch = 1.45f;
    static constexpr float kMaxArch = 2.0f;
    static constexpr float kMinStemRadius = 0.001f;
    static constexpr float kMaxStemRadius = 0.04f;
    static constexpr float kMinLeafletTilt = -0.5f;
    static constexpr float kMaxLeafletTilt = 0.8f;
};

inline constexpr const char* kFernGeneratorVersion = "fern-gen-v1";

// Ready-to-use fern silhouettes.
FernParams fernSwordPreset(uint64_t seed = 101);
FernParams fernLadyPreset(uint64_t seed = 202);
FernParams fernMaidenhairPreset(uint64_t seed = 303);

// Validates finiteness and limits. Returns empty string on success, otherwise "field: reason".
std::string validateFernParams(const FernParams& params);

// Builds a single fern clump into BuildResult::parts:
//   parts[0] -> Slot::Bark (arching rachis tubes)
//   parts[1] -> Slot::Leaf (paired pinnae leaflets tapering toward tip)
// Pure and stateless: identical seed produces bit-identical output on any thread.
BuildResult buildFern(const FernParams& params);

} // namespace Vegetation
