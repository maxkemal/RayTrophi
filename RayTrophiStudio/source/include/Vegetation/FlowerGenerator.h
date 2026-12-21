#pragma once
// Standalone, platform-independent wildflower / flower clump geometry generator.
// Emits stems (Slot::Bark) and basal leaves, petals, and flower centers
// (Slot::Leaf) in local space (+Y up, metres, root base at origin) into the
// existing Vegetation::BuildResult / Part contract without modifying it.
// Standard library only: no renderer, Vulkan, or Python dependencies.

#include "Vegetation/VegetationBuild.h"

#include <array>
#include <cstdint>
#include <string>

namespace Vegetation {

enum class FlowerDetail : uint8_t {
    Low = 0,  // 3-sided stems, coarser petal curvature
    High = 1, // 5-sided stems, smoother cupped petals
};

// All dimensions are in metres. Colours are linear RGB.
struct FlowerParams {
    uint64_t seed = 1;
    uint32_t stemCount = 5;          // [1, 32] flower stems per clump
    uint32_t petalsPerHead = 10;     // [3, 24] petals arranged radially around head
    uint32_t basalLeafCount = 6;     // [0, 32] leaves radiating from base
    float clumpRadius = 0.09f;       // [0.0, 1.5] root spread radius at y = 0
    float stemHeight = 0.36f;        // [0.05, 3.0] average stem height
    float heightVariation = 0.25f;   // [0.0, 0.8] fractional +/- variation
    float stemRadius = 0.005f;       // [0.001, 0.08] base stem radius
    float lean = 0.20f;              // [0.0, 0.9] outward stem lean factor
    float headRadius = 0.048f;       // [0.01, 0.45] outer bloom radius
    float petalWidth = 0.018f;       // [0.003, 0.25] widest petal width
    float petalCup = 0.28f;          // [-0.6, 0.8] positive cups upward, negative reflexes
    float centerRadius = 0.015f;     // [0.002, 0.2] central disc radius
    float leafLength = 0.14f;        // [0.02, 1.2] basal leaf length
    float leafWidth = 0.028f;        // [0.005, 0.35] basal leaf width
    std::array<float, 3> stemColor{0.070f, 0.185f, 0.040f};
    std::array<float, 3> leafColor{0.060f, 0.160f, 0.036f};
    std::array<float, 3> petalColor{0.820f, 0.800f, 0.740f};
    std::array<float, 3> centerColor{0.780f, 0.520f, 0.045f};
    FlowerDetail detail = FlowerDetail::High;
};

struct FlowerLimits {
    static constexpr uint32_t kMinStems = 1u;
    static constexpr uint32_t kMaxStems = 32u;
    static constexpr uint32_t kMinPetals = 3u;
    static constexpr uint32_t kMaxPetals = 24u;
    static constexpr uint32_t kMaxBasalLeaves = 32u;
    static constexpr float kMaxClumpRadius = 1.5f;
    static constexpr float kMinStemHeight = 0.05f;
    static constexpr float kMaxStemHeight = 3.0f;
    static constexpr float kMaxHeightVariation = 0.8f;
    static constexpr float kMinStemRadius = 0.001f;
    static constexpr float kMaxStemRadius = 0.08f;
    static constexpr float kMaxLean = 0.9f;
    static constexpr float kMinHeadRadius = 0.01f;
    static constexpr float kMaxHeadRadius = 0.45f;
    static constexpr float kMinPetalWidth = 0.003f;
    static constexpr float kMaxPetalWidth = 0.25f;
    static constexpr float kMinPetalCup = -0.6f;
    static constexpr float kMaxPetalCup = 0.8f;
    static constexpr float kMinCenterRadius = 0.002f;
    static constexpr float kMaxCenterRadius = 0.2f;
    static constexpr float kMinLeafLength = 0.02f;
    static constexpr float kMaxLeafLength = 1.2f;
    static constexpr float kMinLeafWidth = 0.005f;
    static constexpr float kMaxLeafWidth = 0.35f;
};

inline constexpr const char* kFlowerGeneratorVersion = "flower-gen-v1";

// Ready-to-use wildflower silhouettes.
FlowerParams flowerDaisyPreset(uint64_t seed = 101);
FlowerParams flowerPoppyPreset(uint64_t seed = 202);
FlowerParams flowerLavenderPreset(uint64_t seed = 303);
FlowerParams flowerButtercupPreset(uint64_t seed = 404);

// Validates finiteness and limits. Returns empty string on success, otherwise "field: reason".
std::string validateFlowerParams(const FlowerParams& params);

// Builds a single flower clump into BuildResult::parts:
//   parts[0] -> Slot::Bark (tapered stems)
//   parts[1] -> Slot::Leaf (basal leaves, cupped petals, and flower centers)
// Pure and stateless: identical seed produces bit-identical output on any thread.
//
// Material limitation note: BuildResult::materials is left empty because the
// engine's vegetation material writer expects ProcThreeTree texture atlases.
// Callers should bind double-sided vertex-colour materials for stems/petals.
BuildResult buildFlower(const FlowerParams& params);

} // namespace Vegetation
