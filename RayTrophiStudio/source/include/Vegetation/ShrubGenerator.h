#pragma once
// Standalone, platform-independent multi-stem shrub geometry generator.
// Emits woody stems (Slot::Bark) and leaf cards (Slot::Leaf) in local space
// (+Y up, metres, base at origin) into the existing Vegetation::BuildResult
// / Part contract without modifying it.
// Standard library only: no renderer, Vulkan, or Python dependencies.

#include "Vegetation/VegetationBuild.h"

#include <array>
#include <cstdint>
#include <string>

namespace Vegetation {

enum class ShrubDetail : uint8_t {
    Low = 0,  // 4-sided stems, 2 segments per stem, fewer leaf cards
    High = 1, // 6-sided stems, 4 segments per stem, full leaf cards
};

// All dimensions are in metres. Colours are linear RGB.
struct ShrubParams {
    uint64_t seed = 1;
    uint32_t stemCount = 9;           // [1, 48] primary woody stems from base
    uint32_t branchesPerStem = 3;     // [0, 8] secondary forks per primary stem
    float height = 1.2f;              // [0.15, 6.0] target crown height
    float spread = 0.85f;             // [0.1, 5.0] outer horizontal radius
    float baseRadius = 0.04f;         // [0.0, 1.0] root cluster radius at y = 0
    float stemRadius = 0.022f;        // [0.002, 0.25] base radius of primary stems
    float droop = 0.25f;              // [0.0, 1.5] outward arching droop
    float irregularity = 0.35f;       // [0.0, 1.0] random variation in angle/length
    float leafDensity = 1.0f;         // [0.1, 3.0] leaf card multiplier
    float leafSize = 0.09f;           // [0.015, 0.45] leaf card length
    float leafAspect = 0.65f;         // [0.2, 1.5] card width / length ratio
    std::array<float, 3> barkColor{0.140f, 0.095f, 0.060f};
    std::array<float, 3> leafColor{0.070f, 0.165f, 0.045f};
    std::array<float, 3> tipColor{0.215f, 0.350f, 0.090f};
    ShrubDetail detail = ShrubDetail::High;
};

struct ShrubLimits {
    static constexpr uint32_t kMinStems = 1u;
    static constexpr uint32_t kMaxStems = 48u;
    static constexpr uint32_t kMaxBranchesPerStem = 8u;
    static constexpr float kMinHeight = 0.15f;
    static constexpr float kMaxHeight = 6.0f;
    static constexpr float kMinSpread = 0.1f;
    static constexpr float kMaxSpread = 5.0f;
    static constexpr float kMaxBaseRadius = 1.0f;
    static constexpr float kMinStemRadius = 0.002f;
    static constexpr float kMaxStemRadius = 0.25f;
    static constexpr float kMaxDroop = 1.5f;
    static constexpr float kMinLeafDensity = 0.1f;
    static constexpr float kMaxLeafDensity = 3.0f;
    static constexpr float kMinLeafSize = 0.015f;
    static constexpr float kMaxLeafSize = 0.45f;
    static constexpr float kMinLeafAspect = 0.2f;
    static constexpr float kMaxLeafAspect = 1.5f;
};

inline constexpr const char* kShrubGeneratorVersion = "shrub-gen-v1";

// Ready-to-use shrub silhouettes matching common ground/understory habits.
ShrubParams shrubCompactBoxwoodPreset(uint64_t seed = 101);
ShrubParams shrubSpreadingJuniperPreset(uint64_t seed = 202);
ShrubParams shrubWildRosePreset(uint64_t seed = 303);
ShrubParams shrubTallPrivetPreset(uint64_t seed = 404);

// Validates finiteness and limits. Returns empty string on success, otherwise "field: reason".
std::string validateShrubParams(const ShrubParams& params);

// Builds a single shrub into BuildResult::parts:
//   parts[0] -> Slot::Bark (tapered multi-stem woody tubes)
//   parts[1] -> Slot::Leaf (angled leaf cards clustered along outer twigs)
// Pure and stateless: identical seed produces bit-identical output on any thread.
//
// Material limitation note: BuildResult::materials is left empty because the
// engine's vegetation material writer expects ProcThreeTree texture atlases.
// Callers should bind double-sided cutout or solid leaf/bark materials.
BuildResult buildShrub(const ShrubParams& params);

} // namespace Vegetation
