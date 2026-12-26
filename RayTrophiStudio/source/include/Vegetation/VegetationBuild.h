#pragma once
// Generator output contract (AJAN_KOORDINASYON.md section 4, "Opus plan incelemesi", E).
// Standard library only: no engine, Vulkan or three.js types. The asset writer converts
// this into an engine mesh and a library .glb; nothing else reads it.

#include "Vegetation/Recipe.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace Vegetation {

enum class Slot : uint8_t { Bark, Leaf }; // append new slots at the end

// At most one part per slot. Metres, +Y up, trunk base at the origin; roots may be below zero.
struct Part {
    Slot slot = Slot::Bark;
    std::vector<float> position;  // 3 per vertex
    std::vector<float> normal;    // 3
    std::vector<float> color;     // 3, linear, may exceed 1
    std::vector<float> uv;        // 2, upstream and glTF direction: v grows downwards
    std::vector<float> joint;     // 3, Bark only: parent bark u, v and blend weight; may be empty
    std::vector<float> youngSkin; // 1, Bark only; may be empty
    std::vector<uint32_t> indices;
};

// Square RGBA8. Row 0 is v = 0.
struct Image {
    uint32_t size = 0;
    std::vector<uint8_t> rgba;
};

struct Material {
    Slot slot = Slot::Bark;
    Image albedo;             // sRGB; leaf alpha as upstream, not rescaled
    Image normal;             // linear
    Image orm;                // linear: occlusion, roughness, metalness, height
    float alphaCutoff = 0.0f; // Leaf: 0.43. The writer rescales alpha to the engine's fixed 0.5
    float translucent = 0.0f;
    float undersideMix = 0.0f;
    std::array<float, 3> underside{1.0f, 1.0f, 1.0f}; // linear
    bool repeat = false;      // Bark tiles
};

// One entry per trunk, root, branch, fork and shoot, parents first.
struct LimbInfo {
    std::string id;            // stable production path, for example "t/b3/f2/s5"; see PttGrow.h
    int32_t parent = -1;       // index into BuildResult::limbs
    double attach = 0.0;       // position along the parent axis, 0..1
    int32_t level = 0;         // 0 trunk, 1 branch or root, 2 fork, 3 shoot
    double radius = 0.0;       // metres, at the base
    double length = 0.0;       // metres, along the axis
    uint32_t firstWoodVertex = 0;
    uint32_t woodVertices = 0; // without the cut tip face
};

struct GrowthReport {
    std::string stage;
    double height = 0, radius = 0, vigour = 0, increment = 0, stress = 0;
    std::vector<double> annualHeight;
};

struct BuildResult {
    std::string error; // empty on success
    std::vector<Part> parts;
    std::vector<Material> materials;
    std::vector<LimbInfo> limbs;
    std::vector<uint32_t> treeLod; // portable grid and shoot ranges, revision 1
    uint32_t leaves = 0;
    std::string recipeJson;
    std::string generatorVersion;
    std::string growthForm;
    GrowthReport growth;

    bool ok() const { return error.empty(); }
};

// Typed parameters captured by value. Preview workers never read mutable UI state.
struct NativePlant {
    std::string json;
    std::string form;
    std::function<BuildResult()> generate;
};

inline constexpr const char* kUpstreamRevision = "3f0e5cf63ac037567bad71b8d886efa21f92c377";

// Pure and free of global state; safe to call from several threads. A cancelled build reports an error.
// A recipe without leaves gives only the Bark part and material.
BuildResult build(const Recipe& recipe, const std::atomic<bool>* cancel = nullptr);

// Empty when every feature of the recipe is ported, otherwise "field: reason".
std::string unportedFeature(const Recipe& recipe);

} // namespace Vegetation
