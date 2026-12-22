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
    bool reused = false;
    BuildResult plant;
    std::array<float, 3> boundsMin{}, boundsMax{};
    uint64_t triangles = 0;
    uint64_t vertices = 0;
    std::vector<uint8_t> rgb;
    struct Surface {
        float u = -1.f;
        float v = -1.f;
        Slot slot = Slot::Bark;
    };
    std::vector<Surface> surface;
    const Surface* hit(float x, float y) const;
    static constexpr int size = 320; // JPEG thumbnail
    static constexpr int rasterSize = size * 2; // Raw editor preview
    float span() const;
    float orbitSpan = 0.0f;
    float cardSpan = 0.0f;
    float cameraSpan(float pitch, bool perspective) const;
    static constexpr int directions = 8;
    static constexpr int atlasColumns = 4;
    static constexpr int atlasRows = directions / atlasColumns;
    static constexpr int tileSize = rasterSize / 4;
    static int directionIndex(float degrees);
    static constexpr float directionStep = 360.0f / directions;
    std::array<Image, directions> views;
    static constexpr int maxMip = 5; // 160, 80, 40, 20, 10, 5 px per view
    int viewMip = 0;
    std::array<Image, directions> reducedViews;
    const Image& card(int index) const {
        return viewMip == 0 ? views[index] : reducedViews[index];
    }
    int viewIndex = 0;
    std::vector<uint8_t> viewPng() const;
    std::vector<uint8_t> atlasPng() const;
    // Eight unlit 80 px views, with eight transparent pixels around each tile.
    static constexpr int cardPitch = 96;
    std::vector<uint8_t> runtimeAtlas;
    bool bakeRuntimeAtlas(const std::atomic<bool>* cancel);

    // An unsuccessful request leaves the previous plant and its metrics intact.
    std::string prepare(const Recipe& recipe, const std::atomic<bool>* cancel);
    std::vector<uint8_t> render(float degrees, float zoom, bool jpeg,
                                const std::atomic<bool>* cancel, float pitch = 0.0f,
                                bool perspective = false, bool impostor = false,
                                bool atlas = false, int mip = 0, bool captureSurface = false);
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
