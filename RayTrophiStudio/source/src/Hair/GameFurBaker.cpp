#include "Hair/GameFurBaker.h"

#include "Animation/BodyCage.h"
#include "Animation/RigBodyMotion.h"
#include "Animation/RigMotionSolver.h"
#include "Animation/RigTemplates.h"
#include "DNA/GeometryDetail.h"
#include "DNA/GeometryRemap.h"
#include "TriangleMesh.h"
#include "UV/UvLayout.h"
#include "scene_ui.h"
#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <random>
#include <unordered_map>
#include <vector>

namespace Hair {
namespace {

struct TileFurTex {
    int w = 0, h = 0, ch = 0;
    std::vector<uint8_t> data;
    bool valid() const { return w >= 32 && h >= 32 && !data.empty(); }
    float sampleBilinear(float u, float v) const {
        if (!valid()) return 0.5f;
        const float fu = u - std::floor(u);
        const float fv = v - std::floor(v);
        const float fx = fu * static_cast<float>(w);
        const float fy = fv * static_cast<float>(h);
        const int x0 = static_cast<int>(std::floor(fx)) % w;
        const int y0 = static_cast<int>(std::floor(fy)) % h;
        const int x1 = (x0 + 1) % w;
        const int y1 = (y0 + 1) % h;
        const float tx = fx - std::floor(fx);
        const float ty = fy - std::floor(fy);
        auto at = [&](int x, int y) -> float {
            return static_cast<float>(data[(static_cast<size_t>(y) * w + x) * ch]) / 255.0f;
        };
        const float top = at(x0, y0) * (1.0f - tx) + at(x1, y0) * tx;
        const float bot = at(x0, y1) * (1.0f - tx) + at(x1, y1) * tx;
        return top * (1.0f - ty) + bot * ty;
    }
};

bool loadCharTextureAsset(const char* filename, int& w, int& h, int& ch, std::vector<uint8_t>& outData,
                          std::vector<std::string>& usedLog, const char* callerTag) {
    for (const char* pfx : {"RayTrophiStudio/assets/characters/textures/",
                            "assets/characters/textures/"}) {
        const std::string path = std::string(pfx) + filename;
        std::error_code ec;
        if (!std::filesystem::exists(path, ec)) continue;
        if (uint8_t* raw = stbi_load(path.c_str(), &w, &h, &ch, 0)) {
            outData.assign(raw, raw + size_t(w) * size_t(h) * size_t(ch));
            stbi_image_free(raw);
            usedLog.emplace_back(filename);
            return true;
        }
        SCENE_LOG_WARN(std::string("[") + callerTag + "] Failed to decode character texture: " + path);
        usedLog.emplace_back(std::string(filename) + ":decode_failed_fallback");
        return false;
    }
    SCENE_LOG_WARN(std::string("[") + callerTag + "] Character texture not found: " + filename + " (using procedural fallback)");
    usedLog.emplace_back(std::string(filename) + ":missing_fallback");
    return false;
}

float evalTileDetail(const TileFurTex& shortTex, const TileFurTex& longTex,
                     const Vec3& pos, const Vec3& b, const Vec3& d, float furLen) {
    if (!shortTex.valid() && !longTex.valid()) return 0.0f;
    // Physical metric repeat: 12 cm per tile, flowing along fur_dir (d).
    constexpr float kInvTileMeters = 1.0f / 0.12f;
    const float u = Vec3::dot(pos, b) * kInvTileMeters;
    const float v = -Vec3::dot(pos, d) * kInvTileMeters;
    const float sVal = shortTex.valid() ? shortTex.sampleBilinear(u, v) : 0.5f;
    const float lVal = longTex.valid() ? longTex.sampleBilinear(u, v) : sVal;
    const float longWeight = std::clamp((furLen - 0.015f) / 0.035f, 0.0f, 1.0f);
    const float blended = shortTex.valid()
        ? (sVal * (1.0f - longWeight) + lVal * longWeight)
        : lVal;
    return (blended - 0.5f) * 0.45f;
}

uint8_t toSrgbByte(float v) {
    v = std::clamp(v, 0.0f, 1.0f);
    const float s = v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    return static_cast<uint8_t>(std::lround(std::clamp(s, 0.0f, 1.0f) * 255.0f));
}

float srgbByteToLinear(uint8_t b) {
    const float s = static_cast<float>(b) / 255.0f;
    return s <= 0.04045f ? (s / 12.92f) : std::pow((s + 0.055f) / 1.055f, 2.4f);
}

float smoothstep01(float e0, float e1, float x) {
    const float t = std::clamp((x - e0) / (std::max)(1e-6f, e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

bool tryLoadCharTexSilent(const std::string& filename, int& w, int& h, int& ch,
                          std::vector<uint8_t>& outData) {
    if (filename.empty()) return false;
    for (const char* pfx : {"RayTrophiStudio/assets/characters/textures/",
                            "assets/characters/textures/"}) {
        const std::string path = std::string(pfx) + filename;
        std::error_code ec;
        if (!std::filesystem::exists(path, ec)) continue;
        if (uint8_t* raw = stbi_load(path.c_str(), &w, &h, &ch, 4)) {
            outData.assign(raw, raw + size_t(w) * size_t(h) * 4u);
            stbi_image_free(raw);
            ch = 4;
            return true;
        }
    }
    return false;
}

float hashGrid(int64_t ix, int64_t iy, int64_t iz, int64_t seed) {
    uint64_t x = (static_cast<uint64_t>(ix) * 73856093ull)
               ^ (static_cast<uint64_t>(iy) * 19349663ull)
               ^ (static_cast<uint64_t>(iz) * 83492791ull)
               ^ static_cast<uint64_t>(seed);
    x = (x ^ (x >> 13)) * 1274126177ull;
    return static_cast<float>(((x ^ (x >> 16)) & 0xFFFFu)) / 65535.0f;
}

float valueNoise3D(const Vec3& q, int64_t seed) {
    const float fx = std::floor(q.x), fy = std::floor(q.y), fz = std::floor(q.z);
    const int64_t ix = static_cast<int64_t>(fx);
    const int64_t iy = static_cast<int64_t>(fy);
    const int64_t iz = static_cast<int64_t>(fz);
    auto smooth = [](float t) { return t * t * (3.0f - 2.0f * t); };
    const float tx = smooth(q.x - fx), ty = smooth(q.y - fy), tz = smooth(q.z - fz);
    float sum = 0.0f;
    for (int c = 0; c < 8; ++c) {
        const int dx = c & 1, dy = (c >> 1) & 1, dz = (c >> 2) & 1;
        const float wx = dx ? tx : (1.0f - tx);
        const float wy = dy ? ty : (1.0f - ty);
        const float wz = dz ? tz : (1.0f - tz);
        sum += hashGrid(ix + dx, iy + dy, iz + dz, seed) * wx * wy * wz;
    }
    return sum;
}

// Port of scripts/character/fur_texture_reference.py::lic
float evalLic3D(const Vec3& p, const Vec3& dir, float cell, float len, int64_t seed, int steps) {
    if (steps < 2 || cell <= 1e-6f) return 0.5f;
    const float invCell = 1.0f / cell;
    float sum = 0.0f, wsum = 0.0f;
    for (int k = 0; k < steps; ++k) {
        const float a = static_cast<float>(k) / static_cast<float>(steps - 1) - 0.5f;
        const float q = 1.0f - std::abs(a) * 1.2f;
        const Vec3 sample = (p + dir * (a * len)) * invCell;
        sum += valueNoise3D(sample, seed) * q;
        wsum += q;
    }
    return wsum > 1e-6f ? (sum / wsum) : 0.5f;
}

float evalFurHeight(const Vec3& p, const Vec3& dir, float furLen) {
    const float c1 = std::clamp(furLen * 0.030f, 0.0007f, 0.0014f);
    const float fineLen = std::clamp(furLen * 0.9f, 0.003f, 0.05f);
    const float clumpLen = std::clamp(furLen * 1.3f, 0.006f, 0.07f);
    const float fine = evalLic3D(p, dir, c1, fineLen, 1, 36);
    const float clump = evalLic3D(p, dir, c1 * 4.5f, clumpLen, 2, 16);
    const float fTerm = std::clamp((fine - 0.5f) * 3.2f, -1.0f, 1.0f) * 0.5f;
    const float cTerm = std::clamp((clump - 0.5f) * 3.0f, -1.0f, 1.0f) * 0.5f;
    return fTerm + cTerm;
}

float hash01(uint32_t s) {
    s ^= s >> 16;
    s *= 0x85ebca6bu;
    s ^= s >> 13;
    s *= 0xc2b2ae35u;
    s ^= s >> 16;
    return static_cast<float>(s & 0xFFFFFFu) / 16777216.0f;
}

Vec3 safeNorm(const Vec3& v, const Vec3& fallback) {
    const float l = v.length();
    return l > 1e-6f ? (v / l) : fallback;
}

} // namespace

bool bakeGameFurSkin(const TriangleMesh& bodyMesh,
                     uint32_t resolution,
                     GameFurBakedSkin& out,
                     std::string& error,
                     const std::string& rigTemplateId,
                     float bodyScale) {
    if (!bodyMesh.geometry) {
        error = "game_fur_missing_geometry";
        return false;
    }
    if (resolution < 256u || resolution > 4096u) {
        error = "game_fur_invalid_resolution";
        return false;
    }

    const DNA::GeometryDetail& src = *bodyMesh.geometry;
    const size_t vCount = src.get_vertex_count();
    const Vec3* P0 = src.get_attribute_data<Vec3>("P_orig");
    if (!P0) P0 = src.get_attribute_data<Vec3>("P");
    const Vec3* N0 = src.get_attribute_data<Vec3>("N_orig");
    if (!N0) N0 = src.get_attribute_data<Vec3>("N");
    if (!P0 || !N0 || vCount == 0 || src.indices.size() < 3) {
        error = "game_fur_missing_mesh_attributes";
        return false;
    }

    // 1. UV unwrap & pack via UV::atlas (xatlas), remapping skin_weights + fur_* on splits.
    UV::Layout layout;
    layout.positions.assign(P0, P0 + vCount);
    // Collapsed faces keep their input UVs. Give them none: the coat UVs would stretch such a face
    // across the atlas and paint over other charts.
    layout.coordinates.assign(vCount, Vec2(0.0f, 0.0f));
    layout.indices.assign(src.indices.begin(), src.indices.end());

    const uint32_t padding = (std::max)(4u, resolution / 256u);
    if (!UV::atlas(layout, true, resolution, padding, error)) {
        return false;
    }

    const bool indicesChanged = layout.indices.size() != src.indices.size() ||
        !std::equal(layout.indices.begin(), layout.indices.end(), src.indices.begin());
    std::shared_ptr<DNA::GeometryDetail> candidate;
    if (indicesChanged || layout.source_vertices.size() != vCount) {
        candidate = DNA::remapGeometry(src, layout.source_vertices, layout.indices, error);
        if (!candidate) return false;
        out.vertexSplits = static_cast<uint32_t>(layout.coordinates.size() - vCount);
    } else {
        candidate = std::make_shared<DNA::GeometryDetail>(src);
        out.vertexSplits = 0;
    }
    Vec2* dstUv = candidate->get_uvs_mut();
    if (!dstUv || layout.coordinates.size() != candidate->get_vertex_count()) {
        error = "game_fur_uv_write_failed";
        return false;
    }
    std::copy(layout.coordinates.begin(), layout.coordinates.end(), dstUv);
    out.unwrappedGeometry = candidate;

    // 2. Rasterize unwrapped triangles and evaluate 3D LIC skin albedo + normal.
    const Vec3* P = candidate->get_attribute_data<Vec3>("P_orig");
    if (!P) P = candidate->get_attribute_data<Vec3>("P");
    const Vec3* N = candidate->get_attribute_data<Vec3>("N_orig");
    if (!N) N = candidate->get_attribute_data<Vec3>("N");
    const float* furLen = candidate->get_attribute_data<float>("fur_length");
    const Vec3* furDir = candidate->get_attribute_data<Vec3>("fur_dir");
    const Vec3* coatCol = candidate->get_attribute_data<Vec3>("coat_color");
    const Vec2* uv = candidate->get_attribute_data<Vec2>("uv");
    const auto& idx = candidate->indices;

    out.width = resolution;
    out.height = resolution;
    const size_t pxCount = static_cast<size_t>(resolution) * resolution;
    // Initialize normalRgba to flat tangent-space (0, 0, 1) -> (128, 128, 255, 255)
    // and albedoRgba to mean coat_color so UV seams never sample white/zero-normal borders.
    Vec3 meanCoat(0.45f, 0.30f, 0.18f);
    if (coatCol && vCount > 0) {
        Vec3 sum(0.0f, 0.0f, 0.0f);
        for (size_t v = 0; v < vCount; ++v) sum = sum + coatCol[v];
        meanCoat = sum / static_cast<float>(vCount);
    }
    const uint8_t bgR = toSrgbByte(meanCoat.x);
    const uint8_t bgG = toSrgbByte(meanCoat.y);
    const uint8_t bgB = toSrgbByte(meanCoat.z);
    out.albedoRgba.resize(pxCount * 4u);
    out.normalRgba.resize(pxCount * 4u);
    for (size_t p = 0; p < pxCount; ++p) {
        out.albedoRgba[p * 4 + 0] = bgR;
        out.albedoRgba[p * 4 + 1] = bgG;
        out.albedoRgba[p * 4 + 2] = bgB;
        out.albedoRgba[p * 4 + 3] = 255u;
        out.normalRgba[p * 4 + 0] = 128u;
        out.normalRgba[p * 4 + 1] = 128u;
        out.normalRgba[p * 4 + 2] = 255u;
        out.normalRgba[p * 4 + 3] = 255u;
    }
    for (size_t i = 0; i < pxCount; ++i) {
        out.normalRgba[i * 4 + 2] = 255u;
        out.normalRgba[i * 4 + 3] = 255u;
    }

    // Per-texel triangle hit buffer (tri index, b0, b1).
    std::vector<int32_t> hitTri(pxCount, -1);
    std::vector<float> hitB0(pxCount, 0.0f), hitB1(pxCount, 0.0f);

    const size_t triCount = idx.size() / 3;
    const float fRes = static_cast<float>(resolution);
    for (size_t t = 0; t < triCount; ++t) {
        const uint32_t i0 = idx[t * 3 + 0], i1 = idx[t * 3 + 1], i2 = idx[t * 3 + 2];
        // Match RayTrophi V-convention (image row 0 = v = 1).
        const float u0 = uv[i0].x * fRes, v0 = (1.0f - uv[i0].y) * fRes;
        const float u1 = uv[i1].x * fRes, v1 = (1.0f - uv[i1].y) * fRes;
        const float u2 = uv[i2].x * fRes, v2 = (1.0f - uv[i2].y) * fRes;
        const float area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
        if (std::abs(area) < 1e-6f) continue;
        const float invArea = 1.0f / area;

        const int minX = (std::max)(0, static_cast<int>(std::floor((std::min)({u0, u1, u2}))));
        const int maxX = (std::min)(int(resolution) - 1, static_cast<int>(std::ceil((std::max)({u0, u1, u2}))));
        const int minY = (std::max)(0, static_cast<int>(std::floor((std::min)({v0, v1, v2}))));
        const int maxY = (std::min)(int(resolution) - 1, static_cast<int>(std::ceil((std::max)({v0, v1, v2}))));

        for (int y = minY; y <= maxY; ++y) {
            const float py = static_cast<float>(y) + 0.5f;
            for (int x = minX; x <= maxX; ++x) {
                const float px = static_cast<float>(x) + 0.5f;
                const float w0 = ((u1 - px) * (v2 - py) - (u2 - px) * (v1 - py)) * invArea;
                const float w1 = ((u2 - px) * (v0 - py) - (u0 - px) * (v2 - py)) * invArea;
                const float w2 = 1.0f - w0 - w1;
                if (w0 >= -0.002f && w1 >= -0.002f && w2 >= -0.002f) {
                    const size_t pIdx = static_cast<size_t>(y) * resolution + x;
                    hitTri[pIdx] = static_cast<int32_t>(t);
                    hitB0[pIdx] = w0;
                    hitB1[pIdx] = w1;
                }
            }
        }
    }

    out.texturesUsed.clear();
    TileFurTex shortTile, longTile;
    loadCharTextureAsset("fur_tile_short.png", shortTile.w, shortTile.h, shortTile.ch,
                         shortTile.data, out.texturesUsed, "GameFurBaker");
    loadCharTextureAsset("fur_tile_long.png", longTile.w, longTile.h, longTile.ch,
                         longTile.data, out.texturesUsed, "GameFurBaker");

    // Optional side-projected paint layers from body definition ("paint").
    constexpr uint32_t kPaintDepthRes = 256u;
    struct PaintLayer {
        TileFurTex colorTex;
        TileFurTex heightTex;
        float zMin = 0.0f, zMax = 1.0f, yMin = 0.0f, yMax = 1.0f;
        float reliefMeters = 0.0015f;
        float strength = 1.0f;
        float bodyFade = 0.03f; // blend width toward the body (rear and lower edge), metres
        std::vector<float> frontXPos; // max +x per (z,y) cell
        std::vector<float> frontXNeg; // max -x per (z,y) cell
        std::vector<Vec3> soft;       // blurred paint, extended past the painted outline
        int softW = 0, softH = 0;

        // Marks usable pixels in alpha (white page and its antialiased rim are not) and builds `soft`.
        void prepare() {
            constexpr int kRim = 4, kCell = 16;
            const int w = colorTex.w, h = colorTex.h;
            std::vector<uint8_t> page(size_t(w) * h), wide(size_t(w) * h);
            for (size_t i = 0; i < page.size(); ++i) {
                const uint8_t* px = &colorTex.data[i * 4u];
                page[i] = (std::min)({px[0], px[1], px[2]}) > 230u;
            }
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    for (int k = (std::max)(0, x - kRim); k <= (std::min)(w - 1, x + kRim); ++k)
                        wide[size_t(y) * w + x] |= page[size_t(y) * w + k];
            softW = (w + kCell - 1) / kCell;
            softH = (h + kCell - 1) / kCell;
            soft.assign(size_t(softW) * softH, Vec3(0.0f, 0.0f, 0.0f));
            std::vector<float> weight(soft.size(), 0.0f);
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    uint8_t outside = 0;
                    for (int k = (std::max)(0, y - kRim); k <= (std::min)(h - 1, y + kRim); ++k)
                        outside |= wide[size_t(k) * w + x];
                    uint8_t* px = &colorTex.data[(size_t(y) * w + x) * 4u];
                    px[3] = outside ? 0u : 255u;
                    if (outside) continue;
                    const size_t c = size_t(y / kCell) * softW + x / kCell;
                    soft[c] = soft[c] + Vec3(srgbByteToLinear(px[0]), srgbByteToLinear(px[1]), srgbByteToLinear(px[2]));
                    weight[c] += 1.0f;
                }
            for (size_t c = 0; c < soft.size(); ++c)
                if (weight[c] > 0.0f) soft[c] = soft[c] * (1.0f / weight[c]), weight[c] = 1.0f;
            // Grow into empty cells until full, then smooth twice.
            bool empty = true;
            for (int pass = 0, smooth = 0; smooth < 2 && pass < softW + softH + 2; ++pass) {
                if (!empty) ++smooth;
                const auto src = soft;
                const auto had = weight;
                empty = false;
                for (int y = 0; y < softH; ++y)
                    for (int x = 0; x < softW; ++x) {
                        const size_t c = size_t(y) * softW + x;
                        if (smooth == 0 && had[c] > 0.0f) continue;
                        Vec3 sum(0.0f, 0.0f, 0.0f);
                        float n = 0.0f;
                        for (int j = (std::max)(0, y - 1); j <= (std::min)(softH - 1, y + 1); ++j)
                            for (int i = (std::max)(0, x - 1); i <= (std::min)(softW - 1, x + 1); ++i)
                                if (had[size_t(j) * softW + i] > 0.0f) sum = sum + src[size_t(j) * softW + i], n += 1.0f;
                        if (n > 0.0f) soft[c] = sum * (1.0f / n), weight[c] = 1.0f;
                        else empty = true;
                    }
            }
        }

        Vec3 sampleSoftLinear(float u, float v) const {
            const float fx = std::clamp(u * colorTex.w / 16.0f - 0.5f, 0.0f, static_cast<float>(softW - 1));
            const float fy = std::clamp(v * colorTex.h / 16.0f - 0.5f, 0.0f, static_cast<float>(softH - 1));
            const int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
            const int x1 = (std::min)(x0 + 1, softW - 1), y1 = (std::min)(y0 + 1, softH - 1);
            const float tx = fx - x0, ty = fy - y0;
            const auto at = [&](int x, int y) { return soft[size_t(y) * softW + x]; };
            return (at(x0, y0) * (1.0f - tx) + at(x1, y0) * tx) * (1.0f - ty) +
                   (at(x0, y1) * (1.0f - tx) + at(x1, y1) * tx) * ty;
        }

        Vec3 sampleColorLinear(float u, float v, float& outInside) const {
            const float fx = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(colorTex.w - 1);
            const float fy = std::clamp(v, 0.0f, 1.0f) * static_cast<float>(colorTex.h - 1);
            const int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
            const int x1 = (std::min)(x0 + 1, colorTex.w - 1);
            const int y1 = (std::min)(y0 + 1, colorTex.h - 1);
            const float tx = fx - static_cast<float>(x0), ty = fy - static_cast<float>(y0);
            auto readPx = [&](int x, int y, float& inside) -> Vec3 {
                const size_t o = (static_cast<size_t>(y) * colorTex.w + x) * 4u;
                const uint8_t r = colorTex.data[o + 0], g = colorTex.data[o + 1], b = colorTex.data[o + 2];
                inside = colorTex.data[o + 3] ? 1.0f : 0.0f;
                return Vec3(srgbByteToLinear(r), srgbByteToLinear(g), srgbByteToLinear(b));
            };
            float m00 = 0.0f, m10 = 0.0f, m01 = 0.0f, m11 = 0.0f;
            const Vec3 c00 = readPx(x0, y0, m00), c10 = readPx(x1, y0, m10);
            const Vec3 c01 = readPx(x0, y1, m01), c11 = readPx(x1, y1, m11);
            const Vec3 cTop = c00 * (1.0f - tx) + c10 * tx;
            const Vec3 cBot = c01 * (1.0f - tx) + c11 * tx;
            const float mTop = m00 * (1.0f - tx) + m10 * tx;
            const float mBot = m01 * (1.0f - tx) + m11 * tx;
            outInside = smoothstep01(0.5f, 1.0f, mTop * (1.0f - ty) + mBot * ty);
            return cTop * (1.0f - ty) + cBot * ty;
        }
        float sampleHeightMeters(float u, float v) const {
            if (!heightTex.valid()) return 0.0f;
            const float h = heightTex.sampleBilinear(std::clamp(u, 0.0f, 1.0f), std::clamp(v, 0.0f, 1.0f));
            return (h - 0.5f) * reliefMeters;
        }
    };
    std::vector<PaintLayer> paintLayers;
    if (!rigTemplateId.empty()) {
        for (const auto& def : RigBody::definitions()) {
            if (def.value("rig", std::string()) != rigTemplateId) continue;
            if (!def.contains("paint") || !def["paint"].is_array()) break;
            for (const auto& pDoc : def["paint"]) {
                if (!pDoc.is_object() || !pDoc.contains("rect")) continue;
                const auto& rect = pDoc["rect"];
                if (!rect.contains("z") || !rect.contains("y")) continue;
                const std::string cFile = pDoc.value("color", std::string());
                PaintLayer layer;
                if (!tryLoadCharTexSilent(cFile, layer.colorTex.w, layer.colorTex.h, layer.colorTex.ch,
                                          layer.colorTex.data)) {
                    continue; // Silently skip missing paint image without adding to texturesUsed.
                }
                layer.prepare();
                out.texturesUsed.push_back(cFile);
                const std::string hFile = pDoc.value("height", std::string());
                if (tryLoadCharTexSilent(hFile, layer.heightTex.w, layer.heightTex.h, layer.heightTex.ch,
                                         layer.heightTex.data)) {
                    out.texturesUsed.push_back(hFile);
                }
                layer.zMin = rect["z"][0].get<float>() * bodyScale;
                layer.zMax = rect["z"][1].get<float>() * bodyScale;
                layer.yMin = rect["y"][0].get<float>() * bodyScale;
                layer.yMax = rect["y"][1].get<float>() * bodyScale;
                layer.reliefMeters = pDoc.value("relief_mm", 1.5f) * 0.001f * bodyScale;
                layer.strength = pDoc.value("strength", 1.0f);
                layer.bodyFade = (std::max)(0.001f, pDoc.value("body_fade", 0.03f)) * bodyScale;
                if (layer.zMax <= layer.zMin + 1e-4f || layer.yMax <= layer.yMin + 1e-4f) continue;

                const uint32_t DR = kPaintDepthRes;
                layer.frontXPos.assign(size_t(DR) * DR, 0.0f);
                layer.frontXNeg.assign(size_t(DR) * DR, 0.0f);
                const float invZ = 1.0f / (layer.zMax - layer.zMin);
                const float invY = 1.0f / (layer.yMax - layer.yMin);
                for (size_t t = 0; t < triCount; ++t) {
                    const uint32_t a = idx[t * 3 + 0], b3 = idx[t * 3 + 1], c3 = idx[t * 3 + 2];
                    for (int s = 0; s < 4; ++s) {
                        const Vec3 q = (s == 0) ? P[a] : (s == 1 ? P[b3] : (s == 2 ? P[c3] : (P[a] + P[b3] + P[c3]) * (1.0f / 3.0f)));
                        const float u = (layer.zMax - q.z) * invZ;
                        const float v = (layer.yMax - q.y) * invY;
                        if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) continue;
                        const uint32_t ix = (std::min)(DR - 1u, static_cast<uint32_t>(u * float(DR - 1)));
                        const uint32_t iy = (std::min)(DR - 1u, static_cast<uint32_t>(v * float(DR - 1)));
                        const size_t di = size_t(iy) * DR + ix;
                        if (q.x >= 0.0f) layer.frontXPos[di] = (std::max)(layer.frontXPos[di], q.x);
                        else             layer.frontXNeg[di] = (std::max)(layer.frontXNeg[di], -q.x);
                    }
                }
                paintLayers.push_back(std::move(layer));
            }
            break;
        }
    }

    #pragma omp parallel for schedule(dynamic, 32)
    for (int y = 0; y < static_cast<int>(resolution); ++y) {
        for (uint32_t x = 0; x < resolution; ++x) {
            const size_t pIdx = static_cast<size_t>(y) * resolution + x;
            const int32_t t = hitTri[pIdx];
            if (t < 0) continue;

            const uint32_t i0 = idx[size_t(t) * 3 + 0];
            const uint32_t i1 = idx[size_t(t) * 3 + 1];
            const uint32_t i2 = idx[size_t(t) * 3 + 2];
            const float w0 = hitB0[pIdx], w1 = hitB1[pIdx], w2 = 1.0f - w0 - w1;

            const Vec3 pos = P[i0] * w0 + P[i1] * w1 + P[i2] * w2;
            const Vec3 nn = safeNorm(N[i0] * w0 + N[i1] * w1 + N[i2] * w2, Vec3(0.0f, 1.0f, 0.0f));
            const float ln = furLen ? (furLen[i0] * w0 + furLen[i1] * w1 + furLen[i2] * w2) : 0.02f;
            Vec3 col = coatCol ? (coatCol[i0] * w0 + coatCol[i1] * w1 + coatCol[i2] * w2) : Vec3(0.45f, 0.30f, 0.18f);
            Vec3 d = furDir ? (furDir[i0] * w0 + furDir[i1] * w1 + furDir[i2] * w2) : Vec3(0.0f, 0.0f, -1.0f);
            d = safeNorm(d - nn * Vec3::dot(d, nn), Vec3(0.0f, 0.0f, -1.0f));
            const Vec3 b = safeNorm(Vec3::cross(nn, d), Vec3(1.0f, 0.0f, 0.0f));

            const float tileDet = ln > 0.001f ? evalTileDetail(shortTile, longTile, pos, b, d, ln) : 0.0f;
            const float hh = ln > 0.001f ? (evalFurHeight(pos, d, ln) + tileDet) : 0.0f;
            const float eps = std::clamp(ln * 0.025f, 0.0005f, 0.0015f);
            const float hD = ln > 0.001f ? (evalFurHeight(pos + d * eps, d, ln) + evalTileDetail(shortTile, longTile, pos + d * eps, b, d, ln)) : 0.0f;
            const float hB = ln > 0.001f ? (evalFurHeight(pos + b * eps, d, ln) + evalTileDetail(shortTile, longTile, pos + b * eps, b, d, ln)) : 0.0f;
            const float dH_d = (hD - hh) * 0.45f;
            const float dH_b = (hB - hh) * 1.15f;
            Vec3 nWorld = safeNorm(nn - b * dH_b - d * dH_d, nn);

            // Apply side-projected paint color & relief height over skin (LIC stays on top).
            for (const auto& layer : paintLayers) {
                const float spanZ = layer.zMax - layer.zMin;
                const float spanY = layer.yMax - layer.yMin;
                const float u = (layer.zMax - pos.z) / spanZ;
                const float v = (layer.yMax - pos.y) / spanY;
                if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) continue;

                const uint32_t DR = kPaintDepthRes;
                const uint32_t ix = (std::min)(DR - 1u, static_cast<uint32_t>(u * float(DR - 1)));
                const uint32_t iy = (std::min)(DR - 1u, static_cast<uint32_t>(v * float(DR - 1)));
                const float frontDepth = (pos.x >= 0.0f)
                    ? layer.frontXPos[size_t(iy) * DR + ix]
                    : layer.frontXNeg[size_t(iy) * DR + ix];
                const float hidden = smoothstep01(0.01f * bodyScale, 0.03f * bodyScale, frontDepth - std::abs(pos.x));

                const float margin = 0.03f * bodyScale;
                const float edgeFade =
                    smoothstep01(0.0f, margin, (std::min)(layer.zMax - pos.z, layer.yMax - pos.y)) *
                    smoothstep01(0.0f, layer.bodyFade, pos.z - layer.zMin) *
                    smoothstep01(0.0f, layer.bodyFade, pos.y - layer.yMin);
                const float angleFade = smoothstep01(0.25f, 0.60f, std::abs(nn.x));
                float inside = 1.0f;
                const Vec3 paintLin = layer.sampleColorLinear(u, v, inside);
                const float cover = std::clamp(edgeFade * layer.strength, 0.0f, 1.0f);
                if (cover <= 1e-4f) continue;
                // Surfaces the side view cannot show (bridge of the nose, forehead, under the jaw)
                // continue in the blurred paint colour instead of falling back to the coat colour.
                const float detail = angleFade * inside * (1.0f - hidden);
                const float w = cover * detail;
                const Vec3 softLin = layer.sampleSoftLinear(u, v);
                col = col * (1.0f - cover) + (softLin * (1.0f - detail) + paintLin * detail) * cover;
                if (layer.heightTex.valid()) {
                    const float stepU = 1.0f / static_cast<float>(layer.heightTex.w);
                    const float stepV = 1.0f / static_cast<float>(layer.heightTex.h);
                    const float hc = layer.sampleHeightMeters(u, v);
                    const float hu = layer.sampleHeightMeters(u + stepU, v);
                    const float hv = layer.sampleHeightMeters(u, v + stepV);
                    const float dHz = (hu - hc) / (-stepU * spanZ);
                    const float dHy = (hv - hc) / (-stepV * spanY);
                    nWorld = safeNorm(nWorld - Vec3(0.0f, dHy, dHz) * w, nWorld);
                }
            }

            // Project world-space perturbed normal onto triangle UV tangent/bitangent
            // matching closesthit.rchit::buildSurfaceTBN.
            const Vec2 dUV1 = uv[i1] - uv[i0];
            const Vec2 dUV2 = uv[i2] - uv[i0];
            const float detUV = dUV1.x * dUV2.y - dUV2.x * dUV1.y;
            Vec3 T = d;
            Vec3 B = b;
            if (std::abs(detUV) > 1e-8f) {
                const float invDet = 1.0f / detUV;
                const Vec3 e1 = P[i1] - P[i0];
                const Vec3 e2 = P[i2] - P[i0];
                Vec3 rawT = (e1 * dUV2.y - e2 * dUV1.y) * invDet;
                rawT = rawT - nn * Vec3::dot(nn, rawT);
                if (Vec3::dot(rawT, rawT) > 1e-8f) {
                    T = rawT.normalize();
                    const float sigmaUV = (detUV < 0.0f) ? -1.0f : 1.0f;
                    B = safeNorm(Vec3::cross(nn, T), b) * sigmaUV;
                }
            }
            const Vec3 nTs = safeNorm(
                Vec3(Vec3::dot(nWorld, T), Vec3::dot(nWorld, B), Vec3::dot(nWorld, nn)),
                Vec3(0.0f, 0.0f, 1.0f));

            const float gain = 1.0f + 0.45f * hh;
            out.albedoRgba[pIdx * 4 + 0] = toSrgbByte(col.x * gain);
            out.albedoRgba[pIdx * 4 + 1] = toSrgbByte(col.y * gain);
            out.albedoRgba[pIdx * 4 + 2] = toSrgbByte(col.z * gain);
            out.albedoRgba[pIdx * 4 + 3] = 255u;

            out.normalRgba[pIdx * 4 + 0] = static_cast<uint8_t>(std::lround(std::clamp(nTs.x * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
            out.normalRgba[pIdx * 4 + 1] = static_cast<uint8_t>(std::lround(std::clamp(nTs.y * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
            out.normalRgba[pIdx * 4 + 2] = static_cast<uint8_t>(std::lround(std::clamp(nTs.z * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
            out.normalRgba[pIdx * 4 + 3] = 255u;
        }
    }

    // 3. 8-pixel gutter dilation around UV islands so mipmaps never bleed across seams.
    std::vector<int32_t> filled = hitTri;
    for (int pass = 0; pass < 8; ++pass) {
        std::vector<int32_t> nextFilled = filled;
        for (uint32_t y = 0; y < resolution; ++y) {
            for (uint32_t x = 0; x < resolution; ++x) {
                const size_t pIdx = static_cast<size_t>(y) * resolution + x;
                if (filled[pIdx] >= 0) continue;
                int sumA[3] = {0, 0, 0}, sumN[3] = {0, 0, 0}, cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = static_cast<int>(y) + dy;
                    if (ny < 0 || ny >= static_cast<int>(resolution)) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = static_cast<int>(x) + dx;
                        if (nx < 0 || nx >= static_cast<int>(resolution)) continue;
                        const size_t nIdx = static_cast<size_t>(ny) * resolution + nx;
                        if (filled[nIdx] >= 0) {
                            for (int c = 0; c < 3; ++c) {
                                sumA[c] += out.albedoRgba[nIdx * 4 + c];
                                sumN[c] += out.normalRgba[nIdx * 4 + c];
                            }
                            ++cnt;
                        }
                    }
                }
                if (cnt > 0) {
                    for (int c = 0; c < 3; ++c) {
                        out.albedoRgba[pIdx * 4 + c] = static_cast<uint8_t>(sumA[c] / cnt);
                        out.normalRgba[pIdx * 4 + c] = static_cast<uint8_t>(sumN[c] / cnt);
                    }
                    out.albedoRgba[pIdx * 4 + 3] = 255u;
                    out.normalRgba[pIdx * 4 + 3] = 255u;
                    nextFilled[pIdx] = 0;
                }
            }
        }
        filled.swap(nextFilled);
    }

    return true;
}

bool buildGameFurStripsAndWhiskers(const DNA::GeometryDetail& bodyGeom,
                                   const std::string& rigTemplateId,
                                   float bodyScale,
                                   uint32_t maxTriangles,
                                   bool includeWhiskers,
                                   GameFurStripMesh& outMesh,
                                   GameFurStripTexture* outTex,
                                   std::string& error,
                                   GameFurStripMesh* outLod1Mesh,
                                   uint32_t maxTrianglesLod1,
                                   const std::vector<std::string>* sceneBoneNames,
                                   const std::string& characterName) {
    outMesh = GameFurStripMesh{};
    if (outLod1Mesh) *outLod1Mesh = GameFurStripMesh{};

    const size_t vCount = bodyGeom.get_vertex_count();
    const Vec3* P = bodyGeom.get_attribute_data<Vec3>("P_orig");
    if (!P) P = bodyGeom.get_attribute_data<Vec3>("P");
    const Vec3* N = bodyGeom.get_attribute_data<Vec3>("N_orig");
    if (!N) N = bodyGeom.get_attribute_data<Vec3>("N");
    const Vec2* UV = bodyGeom.get_attribute_data<Vec2>("uv");
    const float* furLen = bodyGeom.get_attribute_data<float>("fur_length");
    const Vec3* furDir = bodyGeom.get_attribute_data<Vec3>("fur_dir");
    const Vec3* coatCol = bodyGeom.get_attribute_data<Vec3>("coat_color");
    if (!P || !N || !UV || vCount == 0 || bodyGeom.indices.size() < 3) {
        error = "game_fur_strip_missing_body_data";
        return false;
    }

    // Spatial hash grid for O(1) nearest-skin-vertex queries during strip walking.
    const float cellSize = (std::max)(0.015f, 0.035f * bodyScale);
    const float invCell = 1.0f / cellSize;
    auto packCell = [](int64_t ix, int64_t iy, int64_t iz) -> uint64_t {
        const uint64_t ux = static_cast<uint64_t>(ix & 0x1FFFFFLL);
        const uint64_t uy = static_cast<uint64_t>(iy & 0x1FFFFFLL);
        const uint64_t uz = static_cast<uint64_t>(iz & 0x1FFFFFLL);
        return (ux << 42) | (uy << 21) | uz;
    };
    std::unordered_map<uint64_t, std::vector<uint32_t>> spatialGrid;
    spatialGrid.reserve(vCount);
    for (size_t v = 0; v < vCount; ++v) {
        const int64_t ix = static_cast<int64_t>(std::floor(P[v].x * invCell));
        const int64_t iy = static_cast<int64_t>(std::floor(P[v].y * invCell));
        const int64_t iz = static_cast<int64_t>(std::floor(P[v].z * invCell));
        spatialGrid[packCell(ix, iy, iz)].push_back(static_cast<uint32_t>(v));
    }

    auto nearestBodyVertex = [&](const Vec3& q, uint32_t fallback = 0u) -> uint32_t {
        const int64_t cx = static_cast<int64_t>(std::floor(q.x * invCell));
        const int64_t cy = static_cast<int64_t>(std::floor(q.y * invCell));
        const int64_t cz = static_cast<int64_t>(std::floor(q.z * invCell));
        uint32_t best = fallback;
        float bestD2 = std::numeric_limits<float>::max();
        for (int radius = 1; radius <= 2; ++radius) {
            for (int dz = -radius; dz <= radius; ++dz) {
                for (int dy = -radius; dy <= radius; ++dy) {
                    for (int dx = -radius; dx <= radius; ++dx) {
                        const auto it = spatialGrid.find(packCell(cx + dx, cy + dy, cz + dz));
                        if (it == spatialGrid.end()) continue;
                        for (uint32_t v : it->second) {
                            const Vec3 diff = P[v] - q;
                            const float d2 = Vec3::dot(diff, diff);
                            if (d2 < bestD2) {
                                bestD2 = d2;
                                best = v;
                            }
                        }
                    }
                }
            }
            if (bestD2 < std::numeric_limits<float>::max()) break;
        }
        return best;
    };

    const nlohmann::json* bodyDef = nullptr;
    for (const auto& def : RigBody::definitions()) {
        if (def.value("rig", std::string()) == rigTemplateId) {
            bodyDef = &def;
            break;
        }
    }

    const bool hasSkins = bodyGeom.skin_weights.size() == vCount;
    auto pushVertTo = [&](GameFurStripMesh& dst, const Vec3& pos, const Vec3& norm,
                          const Vec2& uvCoord, uint32_t ownerV) {
        dst.positions.push_back(pos);
        dst.normals.push_back(norm);
        dst.uvs.push_back(uvCoord);
        if (hasSkins) dst.skinWeights.push_back(bodyGeom.skin_weights[ownerV]);
    };

    // 1. Whiskers and eyebrows (3 segments = 6 triangles each, ~168 tris total).
    uint32_t reservedWhiskerTris = 0;
    if (includeWhiskers && bodyDef && bodyDef->contains("eye") && bodyDef->contains("trunk")) {
        const auto& eye = (*bodyDef)["eye"];
        const auto& trunk = (*bodyDef)["trunk"];
        if (eye.contains("center") && trunk.contains("nose")) {
            const Vec3 eyeC(eye["center"][0].get<float>() * bodyScale,
                            eye["center"][1].get<float>() * bodyScale,
                            eye["center"][2].get<float>() * bodyScale);
            const float eyeR = eye.value("radius", 0.012f) * bodyScale;
            const auto& noseArr = trunk["nose"];
            const float noseZ = noseArr[0].get<float>() * bodyScale;
            const float noseY = noseArr[1].get<float>() * bodyScale;
            const float noseX = (noseArr.size() >= 5 ? noseArr[4].get<float>() : 0.025f) * bodyScale;

            const float whiskerScale = std::clamp(eyeR / 0.0112f, 0.45f, 1.5f);
            auto emitStrand = [&](const Vec3& root, const Vec3& dir, float len, float r0, uint32_t ownerV) {
                const int segs = 3;
                const uint32_t base = static_cast<uint32_t>(outMesh.positions.size());
                const Vec3 side = safeNorm(Vec3::cross(dir, Vec3(0.0f, 1.0f, 0.0f)), Vec3(0.0f, 0.0f, 1.0f));
                const Vec3 nrm = safeNorm(Vec3::cross(side, dir), Vec3(0.0f, 1.0f, 0.0f));
                for (int j = 0; j <= segs; ++j) {
                    const float t = static_cast<float>(j) / static_cast<float>(segs);
                    const Vec3 c = root + dir * (len * t) + Vec3(0.0f, -0.22f * len * t * t, 0.0f);
                    const float hw = r0 * (1.0f - 0.75f * t);
                    pushVertTo(outMesh, c - side * hw, nrm, Vec2(0.5f / 2048.0f, 1.0f - 0.5f / 2048.0f), ownerV);
                    pushVertTo(outMesh, c + side * hw, nrm, Vec2(0.5f / 2048.0f, 1.0f - 0.5f / 2048.0f), ownerV);
                    if (j > 0) {
                        const uint32_t a = base + uint32_t(j - 1) * 2u;
                        outMesh.indices.insert(outMesh.indices.end(), {a, a + 1, a + 2, a + 1, a + 3, a + 2});
                    }
                }
                ++outMesh.whiskerCount;
            };

            for (int sideSign : {1, -1}) {
                for (int w = 0; w < 10; ++w) {
                    const float row = static_cast<float>(w / 5);
                    const float col = static_cast<float>(w % 5) / 4.0f;
                    const Vec3 root(sideSign * (noseX * (0.9f + 0.35f * col)),
                                    noseY - (0.012f + 0.010f * row) * whiskerScale,
                                    noseZ - (0.015f + 0.025f * col) * whiskerScale);
                    const Vec3 dir = safeNorm(Vec3(sideSign * 0.85f, -0.15f - 0.12f * row, 0.25f - 0.35f * col),
                                              Vec3(float(sideSign), 0.0f, 0.0f));
                    const uint32_t ov = nearestBodyVertex(root);
                    emitStrand(P[ov], dir, (0.045f + 0.018f * col) * whiskerScale, 0.0007f * whiskerScale, ov);
                }
                for (int b = 0; b < 4; ++b) {
                    const float u = static_cast<float>(b) / 3.0f;
                    const Vec3 root(sideSign * (eyeC.x * 0.88f),
                                    eyeC.y + eyeR * 1.45f,
                                    eyeC.z + (u - 0.3f) * eyeR * 1.6f);
                    const Vec3 dir = safeNorm(Vec3(sideSign * 0.45f, 0.65f, -0.45f), Vec3(0.0f, 1.0f, 0.0f));
                    const uint32_t ov = nearestBodyVertex(root);
                    emitStrand(P[ov], dir, 0.028f * whiskerScale, 0.0006f * whiskerScale, ov);
                }
            }
            reservedWhiskerTris = static_cast<uint32_t>(outMesh.indices.size() / 3);
        }
    }

    auto fillFallbackWhiskerTex = [&]() {
        if (!outTex) return;
        outTex->width = 16u;
        outTex->height = 16u;
        outTex->rgba.resize(16u * 16u * 4u);
        for (size_t p = 0; p < 16u * 16u; ++p) {
            outTex->rgba[p * 4 + 0] = 72u;
            outTex->rgba[p * 4 + 1] = 56u;
            outTex->rgba[p * 4 + 2] = 44u;
            outTex->rgba[p * 4 + 3] = 255u;
        }
    };

    if (maxTriangles <= reservedWhiskerTris) {
        fillFallbackWhiskerTex();
        return true;
    }

    // 2. Body regions (`fur_strips`): if missing or empty, emit no body strips (whiskers only).
    if (!bodyDef || !bodyDef->contains("fur_strips") ||
        !(*bodyDef)["fur_strips"].is_array() || (*bodyDef)["fur_strips"].empty()) {
        fillFallbackWhiskerTex();
        return true;
    }

    std::vector<std::string> boneNames;
    for (const auto& rdoc : RigAuthoring::characterRigDefinitions()) {
        if (rdoc.value("id", std::string()) != rigTemplateId) continue;
        RigMotion::Rig rig;
        std::string rerr;
        if (RigMotion::readRig(rdoc, rig, rerr)) {
            boneNames = std::move(rig.names);
        }
        break;
    }

    struct StripRegionRule {
        std::vector<std::string> bones;
        float normalYMax = 2.0f;
        float normalZMax = 2.0f;
        float density = 1.0f;
    };
    std::vector<StripRegionRule> regionRules;
    for (const auto& item : (*bodyDef)["fur_strips"]) {
        StripRegionRule rule;
        if (item.contains("bones") && item["bones"].is_array()) {
            for (const auto& b : item["bones"]) {
                if (b.is_string()) rule.bones.push_back(b.get<std::string>());
            }
        }
        if (item.contains("normal_y_max")) rule.normalYMax = item["normal_y_max"].get<float>();
        if (item.contains("normal_z_max")) rule.normalZMax = item["normal_z_max"].get<float>();
        rule.density = std::clamp(item.value("density", 1.0f), 0.0f, 1.0f);
        if (!rule.bones.empty() && rule.density > 0.0f) regionRules.push_back(std::move(rule));
    }
    if (regionRules.empty()) {
        fillFallbackWhiskerTex();
        return true;
    }

    const std::string charPrefix = characterName.empty() ? std::string() : (characterName + "_");
    auto vertexRegionDensity = [&](size_t v) -> float {
        if (!hasSkins || bodyGeom.skin_weights[v].empty()) return 0.0f;
        int bestBone = -1;
        float bestW = -1.0f;
        for (const auto& [bIdx, bw] : bodyGeom.skin_weights[v]) {
            if (bw > bestW) { bestW = bw; bestBone = bIdx; }
        }
        if (bestBone < 0) return 0.0f;
        std::string bName;
        const size_t bi = static_cast<size_t>(bestBone);
        if (sceneBoneNames && bi < sceneBoneNames->size() && !(*sceneBoneNames)[bi].empty()) {
            bName = (*sceneBoneNames)[bi];
            if (!charPrefix.empty() && bName.size() > charPrefix.size() &&
                bName.compare(0, charPrefix.size(), charPrefix) == 0) {
                bName.erase(0, charPrefix.size());
            }
        } else if (bi < boneNames.size()) {
            bName = boneNames[bi];
        } else {
            return 0.0f;
        }
        const Vec3 nv = safeNorm(N[v], Vec3(0.0f, 1.0f, 0.0f));
        for (const auto& rule : regionRules) {
            if (nv.y > rule.normalYMax || nv.z > rule.normalZMax) continue;
            for (const auto& rb : rule.bones) {
                if (bName == rb) return rule.density;
            }
        }
        return 0.0f;
    };

    const float minSeedFur = 0.020f * bodyScale;
    const float minWalkFur = 0.012f * bodyScale;
    std::vector<uint32_t> leftSeeds, rightSeeds;
    for (size_t v = 0; v < vCount; ++v) {
        const float ln = furLen ? furLen[v] : 0.0f;
        if (ln < minSeedFur) continue;
        const float dens = vertexRegionDensity(v);
        if (dens <= 0.0f || hash01(static_cast<uint32_t>(v) * 4099u + 13u) > dens) continue;
        if (P[v].x >= 0.0f) leftSeeds.push_back(static_cast<uint32_t>(v));
        else rightSeeds.push_back(static_cast<uint32_t>(v));
    }
    if (leftSeeds.empty() && rightSeeds.empty()) {
        fillFallbackWhiskerTex();
        return true;
    }

    std::mt19937 rng(133742u);
    std::shuffle(leftSeeds.begin(), leftSeeds.end(), rng);
    std::shuffle(rightSeeds.begin(), rightSeeds.end(), rng);

    std::vector<uint32_t> interleavedSeeds;
    interleavedSeeds.reserve(leftSeeds.size() + rightSeeds.size());
    const size_t maxLR = (std::max)(leftSeeds.size(), rightSeeds.size());
    for (size_t i = 0; i < maxLR; ++i) {
        if (i < leftSeeds.size()) interleavedSeeds.push_back(leftSeeds[i]);
        if (i < rightSeeds.size()) interleavedSeeds.push_back(rightSeeds[i]);
    }

    // Budget strips (up to 256 cells in 2K atlas -> 16x16 max).
    const uint32_t lengthSegs = 3u;
    const uint32_t avgTrisPerStrip = 10u * lengthSegs * 2u;
    const uint32_t maxStrips = (std::min)(256u, (std::max)(1u, (maxTriangles - reservedWhiskerTris) / avgTrisPerStrip));

    struct StripVertex {
        Vec3 pos;
        Vec3 nrm;
        Vec3 surfPos;
        Vec3 furD;
        Vec3 col;
        float furL;
        uint32_t ownerV;
    };
    struct BuiltStrip {
        uint32_t cols = 0;
        std::vector<StripVertex> verts; // size = (lengthSegs + 1) * cols
    };
    std::vector<BuiltStrip> strips;
    strips.reserve(maxStrips);

    const float stepW = std::clamp(0.020f * bodyScale, 0.015f * bodyScale, 0.025f * bodyScale);
    const uint32_t maxSideSteps = 7u;
    const float cosMaxTurn = 0.5f; // 60 degrees

    // Shingle spacing: 55-65% of strip length along fur_dir, wider laterally.
    std::vector<Vec3> acceptedSeedPos;
    std::vector<Vec3> acceptedSeedDir;
    const float minLateralSq = (0.065f * bodyScale) * (0.065f * bodyScale);

    uint32_t accumTris = reservedWhiskerTris;
    for (uint32_t seedV : interleavedSeeds) {
        if (strips.size() >= maxStrips) break;
        const Vec3 seedPos = P[seedV];
        const Vec3 seedN = safeNorm(N[seedV], Vec3(0.0f, 1.0f, 0.0f));
        Vec3 seedD = furDir ? furDir[seedV] : Vec3(0.0f, 0.0f, -1.0f);
        seedD = safeNorm(seedD - seedN * Vec3::dot(seedD, seedN), Vec3(0.0f, 0.0f, -1.0f));
        const float seedL = furLen ? furLen[seedV] : minSeedFur;
        const float approxStripLen = (std::max)(0.045f * bodyScale, seedL * 1.15f);
        const float shingleAdvance = approxStripLen * 0.60f;

        bool tooClose = false;
        for (size_t k = 0; k < acceptedSeedPos.size(); ++k) {
            const Vec3 delta = seedPos - acceptedSeedPos[k];
            const float along = std::abs(Vec3::dot(delta, seedD));
            const Vec3 lat = delta - seedD * Vec3::dot(delta, seedD);
            if (along < shingleAdvance && Vec3::dot(lat, lat) < minLateralSq) {
                tooClose = true;
                break;
            }
        }
        if (tooClose) continue;

        struct ColAnchor {
            Vec3 pos;
            uint32_t v;
        };
        auto walkSide = [&](float sign) -> std::vector<ColAnchor> {
            std::vector<ColAnchor> outCols;
            Vec3 curPos = seedPos;
            uint32_t curV = seedV;
            Vec3 curN = seedN;
            Vec3 curD = seedD;
            Vec3 curB = safeNorm(Vec3::cross(curN, curD), Vec3(1.0f, 0.0f, 0.0f)) * sign;
            for (uint32_t s = 0; s < maxSideSteps; ++s) {
                const Vec3 cand = curPos + curB * stepW;
                const uint32_t nvIdx = nearestBodyVertex(cand, curV);
                const Vec3 nv = safeNorm(N[nvIdx], curN);
                const float nLen = furLen ? furLen[nvIdx] : 0.0f;
                if (nLen < minWalkFur || Vec3::dot(nv, seedN) < cosMaxTurn) break;
                const Vec3 diff = cand - P[nvIdx];
                curPos = P[nvIdx] + diff - nv * Vec3::dot(diff, nv);
                curV = nvIdx;
                curN = nv;
                Vec3 nd = furDir ? furDir[nvIdx] : curD;
                nd = safeNorm(nd - curN * Vec3::dot(nd, curN), curD);
                Vec3 nb = safeNorm(Vec3::cross(curN, nd), curB);
                if (Vec3::dot(nb, curB) < 0.0f) nb = nb * -1.0f;
                curD = nd;
                curB = nb;
                outCols.push_back({curPos, curV});
            }
            return outCols;
        };

        std::vector<ColAnchor> negCols = walkSide(-1.0f);
        std::vector<ColAnchor> posCols = walkSide(+1.0f);
        std::vector<ColAnchor> allCols;
        allCols.reserve(negCols.size() + 1u + posCols.size());
        for (auto it = negCols.rbegin(); it != negCols.rend(); ++it) allCols.push_back(*it);
        allCols.push_back({seedPos, seedV});
        for (const auto& c : posCols) allCols.push_back(c);

        if (allCols.size() < 3u) continue;
        const uint32_t stripTris = static_cast<uint32_t>(allCols.size() - 1u) * lengthSegs * 2u;
        if (accumTris + stripTris > maxTriangles) continue;

        BuiltStrip strip;
        strip.cols = static_cast<uint32_t>(allCols.size());
        strip.verts.resize(size_t(lengthSegs + 1u) * strip.cols);

        for (uint32_t c = 0; c < strip.cols; ++c) {
            Vec3 surfP = allCols[c].pos;
            uint32_t surfV = allCols[c].v;
            Vec3 surfN = safeNorm(N[surfV], seedN);
            Vec3 surfD = furDir ? furDir[surfV] : seedD;
            surfD = safeNorm(surfD - surfN * Vec3::dot(surfD, surfN), seedD);
            const float colLen = furLen ? (std::max)(furLen[surfV], minWalkFur) : minSeedFur;
            const float stepL = (std::max)(0.018f * bodyScale, colLen * 0.35f);

            for (uint32_t r = 0; r <= lengthSegs; ++r) {
                if (r > 0) {
                    const Vec3 cand = surfP + surfD * stepL;
                    surfV = nearestBodyVertex(cand, surfV);
                    surfN = safeNorm(N[surfV], surfN);
                    const Vec3 diff = cand - P[surfV];
                    surfP = P[surfV] + diff - surfN * Vec3::dot(diff, surfN);
                    Vec3 nd = furDir ? furDir[surfV] : surfD;
                    nd = safeNorm(nd - surfN * Vec3::dot(nd, surfN), surfD);
                    surfD = nd;
                }
                const float tv = static_cast<float>(r) / static_cast<float>(lengthSegs);
                // Root sits 1 mm under skin (avoids self-shadow dark line); tip lifts max 12% of fur_length.
                const float rootSubmerge = -0.001f * bodyScale * (std::max)(0.0f, 1.0f - 3.0f * tv);
                const float lift = rootSubmerge + (colLen * 0.12f * tv * tv);
                const float rLen = furLen ? furLen[surfV] : colLen;
                const Vec3 rCol = coatCol ? coatCol[surfV] : Vec3(0.45f, 0.30f, 0.18f);

                StripVertex sv;
                sv.pos = surfP + surfN * lift;
                sv.nrm = surfN;
                sv.surfPos = surfP;
                sv.furD = surfD;
                sv.col = rCol;
                sv.furL = rLen;
                sv.ownerV = surfV;
                strip.verts[size_t(r) * strip.cols + c] = sv;
            }
        }

        strips.push_back(std::move(strip));
        acceptedSeedPos.push_back(seedPos);
        acceptedSeedDir.push_back(seedD);
        accumTris += stripTris;
    }

    if (strips.empty()) {
        fillFallbackWhiskerTex();
        return true;
    }

    // 3. Per-strip 2K atlas: each cell evaluates exact evalFurHeight & coat_color at projected skin pos.
    uint32_t gridDim = 1u;
    while (gridDim * gridDim < static_cast<uint32_t>(strips.size())) ++gridDim;

    if (outTex) {
        outTex->width = 2048u;
        outTex->height = 2048u;
        outTex->rgba.assign(size_t(outTex->width) * outTex->height * 4u, 0u);
        outTex->texturesUsed.clear();
        const uint32_t cellW = outTex->width / gridDim;
        const uint32_t cellH = outTex->height / gridDim;
        const uint32_t pad = 2u;

        TileFurTex shortTile, longTile;
        loadCharTextureAsset("fur_tile_short.png", shortTile.w, shortTile.h, shortTile.ch,
                             shortTile.data, outTex->texturesUsed, "GameFurBaker");
        loadCharTextureAsset("fur_tile_long.png", longTile.w, longTile.h, longTile.ch,
                             longTile.data, outTex->texturesUsed, "GameFurBaker");

        // Optional external strip sheet (4 columns, grayscale/alpha on black); falls back to procedural fringe.
        struct StripMaskSheet {
            int w = 0, h = 0, ch = 0;
            std::vector<uint8_t> data;
            bool valid() const { return w >= 64 && h >= 64 && !data.empty(); }
            float sampleAlpha(uint32_t variant, float u, float v) const {
                // Skip column 1 (scale/feather-like); use only columns 0, 2, 3.
                static constexpr uint32_t kAllowedCols[3] = {0u, 2u, 3u};
                const uint32_t col = kAllowedCols[variant % 3u];
                const float colW = static_cast<float>(w) * 0.25f;
                const int px = std::clamp(static_cast<int>(col * colW + u * colW), 0, w - 1);
                const int py = std::clamp(static_cast<int>(v * static_cast<float>(h - 1)), 0, h - 1);
                const size_t idx = (static_cast<size_t>(py) * w + px) * ch;
                const float luma = static_cast<float>(data[idx]) / 255.0f;
                const float a = (ch == 4) ? (static_cast<float>(data[idx + 3]) / 255.0f) : 1.0f;
                // Soften straight-cut side edges by ~12% with irregular hair-edge jitter.
                const float sideDist = (std::min)(u, 1.0f - u);
                const uint32_t rowSeed = static_cast<uint32_t>(v * 96.0f) * 2654435761u + variant * 97u;
                const float sideJitter = 0.055f * hash01(rowSeed);
                const float sideMask = std::clamp((sideDist - sideJitter) / 0.12f, 0.0f, 1.0f);
                return std::clamp(luma * a * 1.35f * sideMask, 0.0f, 1.0f);
            }
        } extSheet;
        loadCharTextureAsset("strip_medium.png", extSheet.w, extSheet.h, extSheet.ch,
                             extSheet.data, outTex->texturesUsed, "GameFurBaker");

        #pragma omp parallel for schedule(dynamic, 4)
        for (int sIdx = 0; sIdx < static_cast<int>(strips.size()); ++sIdx) {
            const BuiltStrip& st = strips[static_cast<size_t>(sIdx)];
            const uint32_t gx = static_cast<uint32_t>(sIdx) % gridDim;
            const uint32_t gy = static_cast<uint32_t>(sIdx) / gridDim;
            const uint32_t x0 = gx * cellW;
            const uint32_t y0 = gy * cellH;
            const float innerW = static_cast<float>((std::max)(1u, cellW - 2u * pad));
            const float innerH = static_cast<float>((std::max)(1u, cellH - 2u * pad));

            for (uint32_t ly = 0; ly < cellH; ++ly) {
                const float tv = std::clamp((static_cast<float>(ly) - float(pad) + 0.5f) / innerH, 0.0f, 1.0f);
                const float fy = tv * static_cast<float>(lengthSegs);
                const uint32_t r0 = (std::min)(lengthSegs - 1u, static_cast<uint32_t>(fy));
                const uint32_t r1 = r0 + 1u;
                const float tr = fy - static_cast<float>(r0);

                for (uint32_t lx = 0; lx < cellW; ++lx) {
                    const float tu = std::clamp((static_cast<float>(lx) - float(pad) + 0.5f) / innerW, 0.0f, 1.0f);
                    const float fx = tu * static_cast<float>(st.cols - 1u);
                    const uint32_t c0 = (std::min)(st.cols - 2u, static_cast<uint32_t>(fx));
                    const uint32_t c1 = c0 + 1u;
                    const float tc = fx - static_cast<float>(c0);

                    const auto& v00 = st.verts[size_t(r0) * st.cols + c0];
                    const auto& v10 = st.verts[size_t(r0) * st.cols + c1];
                    const auto& v01 = st.verts[size_t(r1) * st.cols + c0];
                    const auto& v11 = st.verts[size_t(r1) * st.cols + c1];

                    auto bilerp3 = [&](const Vec3& a, const Vec3& b3, const Vec3& c3, const Vec3& d3) -> Vec3 {
                        const Vec3 top = a * (1.0f - tc) + b3 * tc;
                        const Vec3 bot = c3 * (1.0f - tc) + d3 * tc;
                        return top * (1.0f - tr) + bot * tr;
                    };
                    const Vec3 sPos = bilerp3(v00.surfPos, v10.surfPos, v01.surfPos, v11.surfPos);
                    const Vec3 sDir = safeNorm(bilerp3(v00.furD, v10.furD, v01.furD, v11.furD), v00.furD);
                    const Vec3 sCol = bilerp3(v00.col, v10.col, v01.col, v11.col);
                    const float topL = v00.furL * (1.0f - tc) + v10.furL * tc;
                    const float botL = v01.furL * (1.0f - tc) + v11.furL * tc;
                    const float sLen = topL * (1.0f - tr) + botL * tr;

                    // Exact same evalFurHeight + tileDetail & gain formula as bakeGameFurSkin!
                    const Vec3 sNrm = safeNorm(bilerp3(v00.nrm, v10.nrm, v01.nrm, v11.nrm), v00.nrm);
                    const Vec3 sB = safeNorm(Vec3::cross(sNrm, sDir), Vec3(1.0f, 0.0f, 0.0f));
                    const float tileDet = sLen > 0.001f ? evalTileDetail(shortTile, longTile, sPos, sB, sDir, sLen) : 0.0f;
                    const float hh = sLen > 0.001f ? (evalFurHeight(sPos, sDir, sLen) + tileDet) : 0.0f;
                    const float gain = 1.0f + 0.45f * hh;

                    // Blend root (first 20%, starting at 0), sides (20% each, hair-by-hair), and tips (last 40%).
                    float alpha = 1.0f;
                    const uint32_t strandIdx = static_cast<uint32_t>(tu * 28.0f + static_cast<float>(sIdx) * 0.37f);
                    if (tv < 0.20f) {
                        const float rootLimit = 0.08f + 0.12f * hash01(strandIdx * 3571u + 19u);
                        alpha = (tv <= 1e-4f) ? 0.0f : std::clamp(tv / rootLimit, 0.0f, 1.0f);
                    }
                    const float sideDist = (std::min)(tu, 1.0f - tu);
                    if (sideDist < 0.20f) {
                        const uint32_t rowSeed = static_cast<uint32_t>(tv * 96.0f) * 2654435761u + static_cast<uint32_t>(sIdx) * 97u;
                        const float sideLimit = 0.07f + 0.13f * hash01(rowSeed);
                        alpha *= std::clamp(sideDist / sideLimit, 0.0f, 1.0f);
                    }
                    if (tv > 0.60f) {
                        if (extSheet.valid()) {
                            alpha *= extSheet.sampleAlpha(static_cast<uint32_t>(sIdx), tu, tv);
                        } else {
                            const float tipT = (tv - 0.60f) / 0.40f;
                            const float strandPhase = tu * 28.0f + static_cast<float>(sIdx) * 0.37f;
                            const uint32_t sid = static_cast<uint32_t>(strandPhase);
                            const float frac = strandPhase - static_cast<float>(sid);
                            const float reach = 0.25f + 0.72f * hash01(sid * 7919u + 17u);
                            const float w = 0.48f * (1.0f - 0.78f * tipT);
                            const float across = std::clamp(1.0f - std::abs(frac - 0.5f) / (std::max)(w, 0.04f), 0.0f, 1.0f);
                            const float reachMask = tipT < reach ? 1.0f : std::clamp(1.0f - (tipT - reach) / 0.12f, 0.0f, 1.0f);
                            alpha *= std::clamp(across * reachMask, 0.0f, 1.0f);
                        }
                    }

                    const size_t o = (static_cast<size_t>(y0 + ly) * outTex->width + (x0 + lx)) * 4u;
                    outTex->rgba[o + 0] = toSrgbByte(sCol.x * gain);
                    outTex->rgba[o + 1] = toSrgbByte(sCol.y * gain);
                    outTex->rgba[o + 2] = toSrgbByte(sCol.z * gain);
                    outTex->rgba[o + 3] = static_cast<uint8_t>(std::lround(alpha * 255.0f));
                }
            }
        }
        // Dedicated opaque dark whisker texel in unused top-left pad corner (0,0)..(1,1).
        for (uint32_t wy = 0u; wy < 2u; ++wy) {
            for (uint32_t wx = 0u; wx < 2u; ++wx) {
                const size_t wo = (static_cast<size_t>(wy) * outTex->width + wx) * 4u;
                outTex->rgba[wo + 0] = 48u;
                outTex->rgba[wo + 1] = 42u;
                outTex->rgba[wo + 2] = 38u;
                outTex->rgba[wo + 3] = 255u;
            }
        }
    }

    // 4. Emit strip geometry with per-vertex nearest skin_weights and cell UVs.
    const uint32_t cellW = 2048u / gridDim;
    const uint32_t cellH = 2048u / gridDim;
    const float uPad = 2.0f / 2048.0f;
    const float vPad = 2.0f / 2048.0f;
    const float uCellSpan = static_cast<float>(cellW) / 2048.0f;
    const float vCellSpan = static_cast<float>(cellH) / 2048.0f;

    auto emitStripInto = [&](GameFurStripMesh& dst, size_t sIdx) {
        const BuiltStrip& st = strips[sIdx];
        const uint32_t gx = static_cast<uint32_t>(sIdx) % gridDim;
        const uint32_t gy = static_cast<uint32_t>(sIdx) / gridDim;
        const float uBase = static_cast<float>(gx) * uCellSpan + uPad;
        const float uSpan = (std::max)(1e-4f, uCellSpan - 2.0f * uPad);
        const float vBase = static_cast<float>(gy) * vCellSpan + vPad;
        const float vSpan = (std::max)(1e-4f, vCellSpan - 2.0f * vPad);

        const uint32_t base = static_cast<uint32_t>(dst.positions.size());
        for (uint32_t r = 0; r <= lengthSegs; ++r) {
            const float tv = static_cast<float>(r) / static_cast<float>(lengthSegs);
            for (uint32_t c = 0; c < st.cols; ++c) {
                const float tu = static_cast<float>(c) / static_cast<float>(st.cols - 1u);
                const StripVertex& sv = st.verts[size_t(r) * st.cols + c];
                const float uAtlas = uBase + tu * uSpan;
                const float vAtlas = 1.0f - (vBase + tv * vSpan); // image row 0 = v = 1
                pushVertTo(dst, sv.pos, sv.nrm, Vec2(uAtlas, vAtlas), sv.ownerV);
            }
        }
        for (uint32_t r = 0; r < lengthSegs; ++r) {
            for (uint32_t c = 0; c + 1u < st.cols; ++c) {
                const uint32_t a = base + r * st.cols + c;
                const uint32_t b = a + st.cols;
                dst.indices.insert(dst.indices.end(), {a, a + 1u, b + 1u, a, b + 1u, b});
            }
        }
        ++dst.stripCount;
    };

    for (size_t s = 0; s < strips.size(); ++s) {
        emitStripInto(outMesh, s);
    }

    if (outLod1Mesh && maxTrianglesLod1 > 0u) {
        const uint32_t stride = (std::max)(2u, static_cast<uint32_t>(strips.size() * avgTrisPerStrip / (std::max)(1u, maxTrianglesLod1)));
        uint32_t lod1Tris = 0u;
        for (size_t s = 0; s < strips.size(); s += stride) {
            const uint32_t sTris = (strips[s].cols - 1u) * lengthSegs * 2u;
            if (lod1Tris + sTris > maxTrianglesLod1 && outLod1Mesh->stripCount > 0u) break;
            emitStripInto(*outLod1Mesh, s);
            lod1Tris += sTris;
        }
    }

    return true;
}

} // namespace Hair
