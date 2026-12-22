#include "Water/WaterDetailTexture.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace Water {

namespace {

constexpr uint32_t kN = kWaterDetailRes;
constexpr float kTau = 6.28318531f;

float hash01(uint32_t x, uint32_t y, uint32_t seed) {
    uint32_t h = x * 374761393u + y * 668265263u + seed * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return static_cast<float>((h ^ (h >> 16)) & 0xffffffu) / 16777215.0f;
}

// Value noise with `cells` cells per tile, wraps.
float tileNoise(float u, float v, uint32_t cells, uint32_t seed) {
    const float x = (u - std::floor(u)) * static_cast<float>(cells);
    const float y = (v - std::floor(v)) * static_cast<float>(cells);
    const uint32_t i = static_cast<uint32_t>(x) % cells, j = static_cast<uint32_t>(y) % cells;
    float fx = x - std::floor(x), fy = y - std::floor(y);
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    const uint32_t i1 = (i + 1u) % cells, j1 = (j + 1u) % cells;
    const float a = hash01(i, j, seed), b = hash01(i1, j, seed);
    const float c = hash01(i, j1, seed), d = hash01(i1, j1, seed);
    return (a + (b - a) * fx) * (1.0f - fy) + (c + (d - c) * fx) * fy;
}

// Distance to the border between the two nearest bubbles, in cells; wraps.
float bubbleBorder(float u, float v, uint32_t cells, uint32_t seed) {
    const float x = (u - std::floor(u)) * static_cast<float>(cells);
    const float y = (v - std::floor(v)) * static_cast<float>(cells);
    const int i = static_cast<int>(x), j = static_cast<int>(y);
    const int n = static_cast<int>(cells);
    float f1 = 9.0f, f2 = 9.0f;
    for (int dj = -1; dj <= 1; ++dj) {
        for (int di = -1; di <= 1; ++di) {
            const uint32_t ci = static_cast<uint32_t>((i + di + n) % n);
            const uint32_t cj = static_cast<uint32_t>((j + dj + n) % n);
            const float px = static_cast<float>(i + di) + hash01(ci, cj, seed) - x;
            const float py = static_cast<float>(j + dj) + hash01(ci, cj, seed + 1u) - y;
            const float d = px * px + py * py;
            if (d < f1) { f2 = f1; f1 = d; } else if (d < f2) { f2 = d; }
        }
    }
    return std::sqrt(f2) - std::sqrt(f1);
}

uint8_t toByte(float v) {
    return static_cast<uint8_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
}

} // namespace

WaterDetailTexture buildWaterDetailTexture() {
    const size_t count = static_cast<size_t>(kN) * kN;
    std::vector<float> foam(count), bubbles(count), slopeX(count, 0.0f), slopeY(count, 0.0f);

    for (uint32_t y = 0; y < kN; ++y) {
        for (uint32_t x = 0; x < kN; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / kN, v = (static_cast<float>(y) + 0.5f) / kN;
            // The warp bends the cell borders: straight ones read as a net.
            const float wu = u + 0.085f * (tileNoise(u, v, 7u, 11u) - 0.5f) + 0.018f * (tileNoise(u, v, 23u, 12u) - 0.5f);
            const float wv = v + 0.085f * (tileNoise(u, v, 7u, 13u) - 0.5f) + 0.018f * (tileNoise(u, v, 23u, 14u) - 0.5f);
            const float clumps = 0.6f * tileNoise(wu, wv, 5u, 21u) + 0.4f * tileNoise(wu, wv, 13u, 22u);
            const float big = 1.0f - (std::min)(bubbleBorder(wu, wv, 11u, 31u) * 1.6f, 1.0f);
            const float mid = 1.0f - (std::min)(bubbleBorder(wu, wv, 29u, 41u) * 1.5f, 1.0f);
            const float fine = 1.0f - (std::min)(bubbleBorder(u, v, 83u, 51u) * 1.4f, 1.0f);
            const size_t i = static_cast<size_t>(y) * kN + x;
            foam[i] = 0.50f * clumps + 0.24f * big * big + 0.18f * mid + 0.10f * fine;
            bubbles[i] = 0.55f * fine + 0.30f * mid + 0.15f * tileNoise(u, v, 128u, 61u);
        }
    }

    // Equalise: a texel's height becomes the share of texels below it.
    std::vector<uint32_t> order(count);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return foam[a] < foam[b]; });
    for (size_t k = 0; k < count; ++k) foam[order[k]] = static_cast<float>(k) / static_cast<float>(count - 1u);

    // Ripples: many small waves of random heading with whole periods per tile.
    std::vector<float> cosTable(kN);
    for (uint32_t i = 0; i < kN; ++i) cosTable[i] = std::cos(kTau * static_cast<float>(i) / kN);
    double energy = 0.0;
    constexpr uint32_t kWaves = 56u;
    for (uint32_t w = 0; w < kWaves; ++w) {
        const float heading = kTau * hash01(w, 1u, 71u);
        const float k = 3.0f * std::pow(11.0f, (static_cast<float>(w) + hash01(w, 2u, 71u)) / kWaves);
        const int kx = static_cast<int>(std::lround(k * std::cos(heading)));
        const int ky = static_cast<int>(std::lround(k * std::sin(heading)));
        const float len = std::sqrt(static_cast<float>(kx * kx + ky * ky));
        if (len < 1.0f) continue;
        const float slope = std::pow(len, -0.45f); // slope amplitude; shorter waves are flatter
        const float ax = slope * static_cast<float>(kx) / len, ay = slope * static_cast<float>(ky) / len;
        const uint32_t phase = static_cast<uint32_t>(hash01(w, 3u, 71u) * kN);
        energy += 0.5 * static_cast<double>(slope) * slope;
        for (uint32_t y = 0; y < kN; ++y) {
            const uint32_t base = static_cast<uint32_t>(ky * static_cast<int>(y)) + phase;
            for (uint32_t x = 0; x < kN; ++x) {
                // Unsigned wrap-around is exact because kN is a power of two.
                const float c = cosTable[(base + static_cast<uint32_t>(kx) * x) & (kN - 1u)];
                const size_t i = static_cast<size_t>(y) * kN + x;
                slopeX[i] += ax * c;
                slopeY[i] += ay * c;
            }
        }
    }
    const float toUnit = energy > 0.0 ? static_cast<float>(1.0 / std::sqrt(energy)) : 0.0f;

    WaterDetailTexture out;
    size_t bytes = 0;
    for (uint32_t m = 0; m < kWaterDetailMips; ++m) {
        out.mipOffset[m] = static_cast<uint32_t>(bytes);
        bytes += static_cast<size_t>(kN >> m) * (kN >> m) * 4u;
    }
    out.texels.resize(bytes);
    for (size_t i = 0; i < count; ++i) {
        out.texels[i * 4u + 0u] = toByte(foam[i]);
        out.texels[i * 4u + 1u] = toByte(bubbles[i]);
        out.texels[i * 4u + 2u] = toByte(0.5f + 0.5f * slopeX[i] * toUnit / kWaterDetailSlopeScale);
        out.texels[i * 4u + 3u] = toByte(0.5f + 0.5f * slopeY[i] * toUnit / kWaterDetailSlopeScale);
    }
    for (uint32_t m = 1; m < kWaterDetailMips; ++m) {
        const uint32_t n = kN >> m;
        const uint8_t* src = out.texels.data() + out.mipOffset[m - 1u];
        uint8_t* dst = out.texels.data() + out.mipOffset[m];
        for (uint32_t y = 0; y < n; ++y) {
            for (uint32_t x = 0; x < n; ++x) {
                for (uint32_t c = 0; c < 4u; ++c) {
                    const size_t a = (static_cast<size_t>(2u * y) * 2u * n + 2u * x) * 4u + c;
                    const size_t b = a + static_cast<size_t>(2u * n) * 4u;
                    dst[(static_cast<size_t>(y) * n + x) * 4u + c] =
                        static_cast<uint8_t>((src[a] + src[a + 4u] + src[b] + src[b + 4u] + 2u) / 4u);
                }
            }
        }
    }
    return out;
}

} // namespace Water
