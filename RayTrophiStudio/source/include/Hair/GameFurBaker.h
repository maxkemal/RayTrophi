#pragma once

#include "Vec2.h"
#include "Vec3.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class TriangleMesh;
namespace DNA {
class GeometryDetail;
}

namespace Hair {

struct GameFurBakedSkin {
    std::shared_ptr<DNA::GeometryDetail> unwrappedGeometry;
    uint32_t width = 2048;
    uint32_t height = 2048;
    std::vector<uint8_t> albedoRgba;  // sRGB
    std::vector<uint8_t> normalRgba;  // tangent-space normal
    uint32_t vertexSplits = 0;
    std::vector<std::string> texturesUsed;
};

struct GameFurStripMesh {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<Vec2> uvs;
    std::vector<uint32_t> indices;
    std::vector<std::vector<std::pair<int, float>>> skinWeights;
    uint32_t stripCount = 0;
    uint32_t whiskerCount = 0;
};

struct GameFurStripTexture {
    uint32_t width = 256;
    uint32_t height = 256;
    std::vector<uint8_t> rgba;
    std::vector<std::string> texturesUsed;
};

/**
 * @brief Unwraps `bodyMesh` in bind space (preserving skin_weights and fur_* attributes)
 * and bakes 3D LIC albedo + normal skin textures (default 2048, optional 4096).
 */
bool bakeGameFurSkin(const TriangleMesh& bodyMesh,
                     uint32_t resolution,
                     GameFurBakedSkin& out,
                     std::string& error,
                     const std::string& rigTemplateId = "",
                     float bodyScale = 1.0f);

/**
 * @brief Generates overlapping skin-walking fringed fur strips + optional whiskers/brows
 * driven by `fur_length`, `fur_dir`, `coat_color`, and optional body JSON regions.
 * When `outLod1Mesh` is non-null and `maxTrianglesLod1 > 0`, populates LOD1 as a subset of
 * LOD0's strips sharing the exact same 2K strip atlas cells.
 */
bool buildGameFurStripsAndWhiskers(const DNA::GeometryDetail& bodyGeom,
                                   const std::string& rigTemplateId,
                                   float bodyScale,
                                   uint32_t maxTriangles,
                                   bool includeWhiskers,
                                   GameFurStripMesh& outMesh,
                                   GameFurStripTexture* outTex,
                                   std::string& error,
                                   GameFurStripMesh* outLod1Mesh = nullptr,
                                   uint32_t maxTrianglesLod1 = 0,
                                   const std::vector<std::string>* sceneBoneNames = nullptr,
                                   const std::string& characterName = {});

} // namespace Hair
