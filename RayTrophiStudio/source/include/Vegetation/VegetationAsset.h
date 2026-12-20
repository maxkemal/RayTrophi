#pragma once
// Writes a generated plant as a library asset: <stem>.glb, <stem>.asset.json, <stem>.recipe.json, <stem>.jpg.
// The GLB is the only shared surface with the renderer side (AJAN_KOORDINASYON.md section 4):
// one node with an identity transform, primitive 0 Bark (OPAQUE), primitive 1 Leaf (MASK 0.5),
// linear COLOR_0, metres, +Y up, trunk base at the origin.

#include "Vegetation/VegetationBuild.h"

#include <filesystem>

namespace Vegetation {

// One owner at a time. Camera changes reuse the last fully generated plant.
struct PreviewCache {
    BuildResult plant;
    std::array<float, 3> boundsMin{}, boundsMax{};
    uint64_t triangles = 0;
    uint64_t vertices = 0;
    std::vector<uint8_t> rgb;
    static constexpr int size = 320; // JPEG thumbnail
    static constexpr int rasterSize = size * 2; // Raw editor preview
    float span() const;
    float orbitSpan = 0.0f;
    float cardSpan = 0.0f;
    float cameraSpan(float pitch, bool perspective) const;
    static constexpr int directions = 8;
    std::array<Image, directions> views;
    int viewIndex = 0;
    std::vector<uint8_t> viewPng() const;

    // An unsuccessful request leaves the previous plant and its metrics intact.
    std::string prepare(const Recipe& recipe, const std::atomic<bool>* cancel);
    std::vector<uint8_t> render(float degrees, float zoom, bool jpeg,
                                const std::atomic<bool>* cancel, float pitch = 0.0f,
                                bool perspective = false, bool impostor = false);
};

struct AssetRequest {
    std::filesystem::path directory;
    std::string name;       // display name and object name, UTF-8
    std::string stem;       // file name without extension; see assetStem()
    bool overwrite = false; // only ever replaces an asset that has a .recipe.json
};

struct AssetInfo {
    std::string error; // empty on success
    std::filesystem::path path; // the .glb
    std::array<float, 3> boundsMin{}, boundsMax{};
    uint64_t vertices = 0, triangles = 0, bytes = 0;
    std::string materialKey; // changes with the recipe, part of the material names

    bool ok() const { return error.empty(); }
};

// A safe file name: ASCII letters, digits, '_' and '-'; "Plant" when nothing is left.
std::string assetStem(const std::string& name);

// Thread-safe; touches no engine state.
AssetInfo writeAsset(const BuildResult& build, const AssetRequest& request);

} // namespace Vegetation
