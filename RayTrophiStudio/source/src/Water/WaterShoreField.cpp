#include "Water/WaterShoreField.h"
#include "Water/WaterShoreline.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace Water {

bool ShoreFieldData::valid() const {
    const size_t expected = static_cast<size_t>(desc.width) * static_cast<size_t>(desc.height);
    return expected > 0 &&
           depth.size() == expected &&
           signedDistance.size() == expected &&
           shoreNormalX.size() == expected &&
           shoreNormalZ.size() == expected &&
           wetness.size() == expected;
}

std::vector<float> ShoreFieldData::packRgba32f() const {
    if (!valid()) {
        return {};
    }
    const size_t count = depth.size();
    std::vector<float> out(count * 4u);
    for (size_t i = 0; i < count; ++i) {
        out[i * 4u + 0u] = depth[i];
        out[i * 4u + 1u] = signedDistance[i];
        out[i * 4u + 2u] = shoreNormalX[i];
        out[i * 4u + 3u] = shoreNormalZ[i];
    }
    return out;
}

ShoreFieldSample ShoreFieldData::sampleWorld(float worldX, float worldZ) const {
    ShoreFieldSample s;
    if (!valid() || desc.worldSizeX <= 1e-4f || desc.worldSizeZ <= 1e-4f) {
        return s;
    }

    const float u = std::clamp((worldX - desc.worldOriginX) / desc.worldSizeX, 0.0f, 1.0f);
    const float v = std::clamp((worldZ - desc.worldOriginZ) / desc.worldSizeZ, 0.0f, 1.0f);

    const float fx = u * static_cast<float>(desc.width - 1u);
    const float fz = v * static_cast<float>(desc.height - 1u);
    const uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
    const uint32_t z0 = static_cast<uint32_t>(std::floor(fz));
    const uint32_t x1 = (std::min)(x0 + 1u, desc.width - 1u);
    const uint32_t z1 = (std::min)(z0 + 1u, desc.height - 1u);
    const float tx = fx - static_cast<float>(x0);
    const float tz = fz - static_cast<float>(z0);

    const auto bilerp = [&](const std::vector<float>& arr) {
        const float a = arr[static_cast<size_t>(z0) * desc.width + x0];
        const float b = arr[static_cast<size_t>(z0) * desc.width + x1];
        const float c = arr[static_cast<size_t>(z1) * desc.width + x0];
        const float d = arr[static_cast<size_t>(z1) * desc.width + x1];
        const float top = a + (b - a) * tx;
        const float bot = c + (d - c) * tx;
        return top + (bot - top) * tz;
    };

    s.depth = bilerp(depth);
    s.signedDistance = bilerp(signedDistance);
    s.shoreNormalX = bilerp(shoreNormalX);
    s.shoreNormalZ = bilerp(shoreNormalZ);
    s.wetness = bilerp(wetness);

    const float nLen = std::sqrt(s.shoreNormalX * s.shoreNormalX + s.shoreNormalZ * s.shoreNormalZ);
    if (nLen > 1e-5f) {
        s.shoreNormalX /= nLen;
        s.shoreNormalZ /= nLen;
    }
    return s;
}

ShoreFieldData buildShoreFieldFromHeightmap(const float* terrainHeights,
                                            const ShoreFieldDesc& desc) {
    ShoreFieldData out;
    out.desc = desc;
    if (!terrainHeights || desc.width < 2u || desc.height < 2u) {
        return out;
    }

    const uint32_t w = desc.width;
    const uint32_t h = desc.height;
    const size_t count = static_cast<size_t>(w) * static_cast<size_t>(h);
    const float cellX = desc.worldSizeX / static_cast<float>(w - 1u);
    const float cellZ = desc.worldSizeZ / static_cast<float>(h - 1u);
    const float cellDiag = std::sqrt(cellX * cellX + cellZ * cellZ);
    const float maxDist = (std::max)(desc.maxDistanceMeters, cellDiag);

    out.depth.resize(count, 0.0f);
    out.signedDistance.resize(count, 0.0f);
    out.shoreNormalX.resize(count, 0.0f);
    out.shoreNormalZ.resize(count, 0.0f);
    out.wetness.resize(count, 0.0f);

    std::vector<float> distToLand(count, maxDist);
    std::vector<float> distToWater(count, maxDist);

    // 1. Seed water/land masks, exact vertical depth, and shoreline wetness.
    for (uint32_t z = 0; z < h; ++z) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(z) * w + x;
            const float terrainY = terrainHeights[idx];
            const float d = desc.waterElevation - terrainY;
            if (d > 0.0f) {
                out.depth[idx] = d;
                distToWater[idx] = 0.0f;
            } else {
                out.depth[idx] = 0.0f;
                distToLand[idx] = 0.0f;
            }
            const ShorelineWetnessSample wet = evaluateShorelineWetness(
                desc.waterElevation, desc.waveRunupMeters, terrainY, desc.wetBandHeightMeters);
            out.wetness[idx] = wet.wetness;
        }
    }

    // 2. Two-pass 3-4-5 / metric chamfer distance transform (fast, deterministic, portable).
    auto chamferPass = [&](std::vector<float>& dist) {
        // Forward sweep
        for (uint32_t z = 0; z < h; ++z) {
            for (uint32_t x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(z) * w + x;
                float best = dist[idx];
                if (x > 0u) best = (std::min)(best, dist[idx - 1u] + cellX);
                if (z > 0u) best = (std::min)(best, dist[idx - w] + cellZ);
                if (x > 0u && z > 0u) best = (std::min)(best, dist[idx - w - 1u] + cellDiag);
                if (x + 1u < w && z > 0u) best = (std::min)(best, dist[idx - w + 1u] + cellDiag);
                dist[idx] = best;
            }
        }
        // Backward sweep
        for (uint32_t zi = h; zi-- > 0u;) {
            for (uint32_t xi = w; xi-- > 0u;) {
                const size_t idx = static_cast<size_t>(zi) * w + xi;
                float best = dist[idx];
                if (xi + 1u < w) best = (std::min)(best, dist[idx + 1u] + cellX);
                if (zi + 1u < h) best = (std::min)(best, dist[idx + w] + cellZ);
                if (xi + 1u < w && zi + 1u < h) best = (std::min)(best, dist[idx + w + 1u] + cellDiag);
                if (xi > 0u && zi + 1u < h) best = (std::min)(best, dist[idx + w - 1u] + cellDiag);
                dist[idx] = (std::min)(best, maxDist);
            }
        }
    };

    chamferPass(distToLand);
    chamferPass(distToWater);

    for (size_t i = 0; i < count; ++i) {
        // Negative inside water, positive on land.
        out.signedDistance[i] = (out.depth[i] > 0.0f) ? -distToLand[i] : distToWater[i];
    }

    // 3. Central-difference shore normal pointing from land toward deeper water (-grad SDF).
    for (uint32_t z = 0; z < h; ++z) {
        const uint32_t zm = (z > 0u) ? (z - 1u) : z;
        const uint32_t zp = (z + 1u < h) ? (z + 1u) : z;
        const float dzSpan = (std::max)(static_cast<float>(zp - zm) * cellZ, 1e-4f);
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t xm = (x > 0u) ? (x - 1u) : x;
            const uint32_t xp = (x + 1u < w) ? (x + 1u) : x;
            const float dxSpan = (std::max)(static_cast<float>(xp - xm) * cellX, 1e-4f);

            const float gx = (out.signedDistance[static_cast<size_t>(z) * w + xp] -
                              out.signedDistance[static_cast<size_t>(z) * w + xm]) / dxSpan;
            const float gz = (out.signedDistance[static_cast<size_t>(zp) * w + x] -
                              out.signedDistance[static_cast<size_t>(zm) * w + x]) / dzSpan;

            float nx = -gx;
            float nz = -gz;
            const float len = std::sqrt(nx * nx + nz * nz);
            const size_t idx = static_cast<size_t>(z) * w + x;
            if (len > 1e-5f) {
                out.shoreNormalX[idx] = nx / len;
                out.shoreNormalZ[idx] = nz / len;
            } else {
                out.shoreNormalX[idx] = 0.0f;
                out.shoreNormalZ[idx] = 0.0f;
            }
        }
    }

    return out;
}

} // namespace Water
