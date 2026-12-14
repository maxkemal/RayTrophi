#pragma once

// ===========================================================================
// TextureMipStreamer: 64x64 base mip + screen-space priority high-mip
// streaming with watermark LRU VRAM budget management
// (docs/dev/MESHLET_STREAMING_ROADMAP.md, Faz 4A).
//
// DLL-ready PImpl boundary; platform-independent (Windows PC + Android).
// ===========================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct SceneData;

namespace Backend {

struct TextureMipStreamConfig {
    bool     enabled                 = false;
    uint32_t vram_budget_mb          = 512u;
    uint32_t base_mip_size           = 64u;
    float    high_watermark_pct      = 100.0f;
    float    low_watermark_pct       = 80.0f;
    uint32_t max_upload_mb_per_frame = 8u;
    float    lod_pixel_scale         = 480.0f;
};

struct TextureMipStreamStats {
    bool     enabled             = false;
    uint32_t vram_budget_mb      = 512u;
    uint32_t base_mip_size       = 64u;
    uint32_t total_textures      = 0u;
    uint32_t full_res_textures   = 0u;
    uint32_t base_mip_textures   = 0u;
    uint32_t pinned_textures     = 0u;
    float    resident_vram_mb    = 0.0f;
    float    full_vram_mb        = 0.0f;
    float    base_only_vram_mb   = 0.0f;
    float    saved_vram_mb       = 0.0f;
    uint64_t promotions          = 0u;
    uint64_t demotions           = 0u;
    uint32_t pending_promotions  = 0u;
};

struct TextureMipAction {
    uint64_t    textureKey = 0u;
    std::string textureName;
    uint32_t    fromDim    = 0u;
    uint32_t    toDim      = 0u;
    bool        promote    = false;
};

class TextureMipStreamer final {
public:
    TextureMipStreamer();
    ~TextureMipStreamer();
    TextureMipStreamer(const TextureMipStreamer&) = delete;
    TextureMipStreamer& operator=(const TextureMipStreamer&) = delete;

    static TextureMipStreamer& instance();

    void configure(const TextureMipStreamConfig& cfg);
    TextureMipStreamConfig config() const;

    // Scans active scene materials & flat TriangleMesh bounds, updates
    // screen-space desired mip dimensions, applies watermark LRU eviction
    // when resident VRAM exceeds the high watermark, and returns any
    // promote/demote actions scheduled this frame.
    std::vector<TextureMipAction> evaluate(const SceneData& scene,
                                           const float cameraPos[3],
                                           float lodPixelScale,
                                           uint64_t frameIndex);

    TextureMipStreamStats stats() const;
    void clear();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace Backend
