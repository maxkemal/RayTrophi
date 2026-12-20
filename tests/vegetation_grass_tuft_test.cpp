// Standalone unit test for Vegetation::buildGrassTuft.
// Build & run independently (no Studio build required):
//   cl /std:c++20 /EHsc /I RayTrophiStudio/source/include
//      RayTrophiStudio/source/src/Vegetation/GrassTuft.cpp
//      tests/vegetation_grass_tuft_test.cpp

#include "Vegetation/GrassTuft.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

namespace {

int gFailures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++gFailures;
    }
}

void validateMesh(const Vegetation::BuildResult& res,
                  const Vegetation::GrassTuftParams& params,
                  const std::string& label) {
    check(res.ok(), label + ": expected ok, got error: " + res.error);
    check(res.parts.size() == 1u, label + ": expected exactly 1 part");
    if (res.parts.empty()) {
        return;
    }

    const Vegetation::Part& part = res.parts[0];
    check(part.slot == Vegetation::Slot::Leaf, label + ": expected Slot::Leaf");
    check(res.leaves == params.bladeCount, label + ": leaves count mismatch");

    const size_t vertCount = part.position.size() / 3u;
    check(part.position.size() == vertCount * 3u, label + ": position size multiple of 3");
    check(part.normal.size() == vertCount * 3u, label + ": normal size mismatch");
    check(part.color.size() == vertCount * 3u, label + ": color size mismatch");
    check(part.uv.size() == vertCount * 2u, label + ": uv size mismatch");
    check(part.indices.size() % 3u == 0u, label + ": index count multiple of 3");

    const uint32_t segments = params.detail == Vegetation::GrassTuftDetail::Low ? 2u : 5u;
    const size_t expectedVerts = static_cast<size_t>(params.bladeCount) * (segments * 2u + 1u);
    const size_t expectedTris = static_cast<size_t>(params.bladeCount) * (segments * 2u - 1u);
    check(vertCount == expectedVerts, label + ": vertex count mismatch");
    check(part.indices.size() / 3u == expectedTris, label + ": triangle count mismatch");

    float minY = std::numeric_limits<float>::infinity();
    float maxY = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < vertCount; ++i) {
        const float px = part.position[i * 3u + 0u];
        const float py = part.position[i * 3u + 1u];
        const float pz = part.position[i * 3u + 2u];
        check(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz),
              label + ": non-finite position");
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;

        const float nx = part.normal[i * 3u + 0u];
        const float ny = part.normal[i * 3u + 1u];
        const float nz = part.normal[i * 3u + 2u];
        const float nLen = std::sqrt(nx * nx + ny * ny + nz * nz);
        check(std::isfinite(nLen) && std::fabs(nLen - 1.0f) < 1.0e-3f,
              label + ": non-unit normal");

        const float u = part.uv[i * 2u + 0u];
        const float v = part.uv[i * 2u + 1u];
        check(std::isfinite(u) && u >= -1.0e-5f && u <= 1.0f + 1.0e-5f, label + ": UV u out of [0,1]");
        check(std::isfinite(v) && v >= -1.0e-5f && v <= 1.0f + 1.0e-5f, label + ": UV v out of [0,1]");
    }

    // Root base must sit at origin y = 0.
    check(std::fabs(minY) < 1.0e-5f, label + ": root minY must be 0");
    check(maxY > 0.01f, label + ": tuft maxY must be positive");

    // Index bounds and non-degenerate triangles.
    for (size_t i = 0; i < part.indices.size(); i += 3u) {
        const uint32_t i0 = part.indices[i + 0u];
        const uint32_t i1 = part.indices[i + 1u];
        const uint32_t i2 = part.indices[i + 2u];
        check(i0 < vertCount && i1 < vertCount && i2 < vertCount,
              label + ": index out of bounds");
        if (i0 >= vertCount || i1 >= vertCount || i2 >= vertCount) {
            continue;
        }
        const float ax = part.position[i1 * 3u + 0u] - part.position[i0 * 3u + 0u];
        const float ay = part.position[i1 * 3u + 1u] - part.position[i0 * 3u + 1u];
        const float az = part.position[i1 * 3u + 2u] - part.position[i0 * 3u + 2u];
        const float bx = part.position[i2 * 3u + 0u] - part.position[i0 * 3u + 0u];
        const float by = part.position[i2 * 3u + 1u] - part.position[i0 * 3u + 1u];
        const float bz = part.position[i2 * 3u + 2u] - part.position[i0 * 3u + 2u];
        const float cx = ay * bz - az * by;
        const float cy = az * bx - ax * bz;
        const float cz = ax * by - ay * bx;
        const float twiceArea = std::sqrt(cx * cx + cy * cy + cz * cz);
        check(std::isfinite(twiceArea) && twiceArea > 1.0e-8f,
              label + ": degenerate triangle detected");
    }
}

} // namespace

int main() {
    // 1. Seed repeatability (bit-identical output).
    const auto meadowA = Vegetation::grassTuftShortMeadowPreset(42);
    const auto meadowB = Vegetation::grassTuftShortMeadowPreset(42);
    const auto resA = Vegetation::buildGrassTuft(meadowA);
    const auto resB = Vegetation::buildGrassTuft(meadowB);
    validateMesh(resA, meadowA, "meadow_seed42");
    check(resA.parts[0].position == resB.parts[0].position, "seed repeat: positions match");
    check(resA.parts[0].normal == resB.parts[0].normal, "seed repeat: normals match");
    check(resA.parts[0].uv == resB.parts[0].uv, "seed repeat: uvs match");
    check(resA.parts[0].color == resB.parts[0].color, "seed repeat: colors match");
    check(resA.parts[0].indices == resB.parts[0].indices, "seed repeat: indices match");

    // 2. Different seed produces different geometry.
    const auto meadowC = Vegetation::grassTuftShortMeadowPreset(43);
    const auto resC = Vegetation::buildGrassTuft(meadowC);
    validateMesh(resC, meadowC, "meadow_seed43");
    check(resA.parts[0].position != resC.parts[0].position, "different seed: positions differ");

    // 3. All three presets & Low vs High triangle counts.
    const auto flat = Vegetation::grassTuftFlatLawnPreset(11);
    const auto tall = Vegetation::grassTuftSparseTallPreset(99);
    validateMesh(Vegetation::buildGrassTuft(flat), flat, "flat_lawn_low");
    validateMesh(Vegetation::buildGrassTuft(tall), tall, "sparse_tall_high");

    auto meadowLow = meadowA;
    meadowLow.detail = Vegetation::GrassTuftDetail::Low;
    const auto resLow = Vegetation::buildGrassTuft(meadowLow);
    validateMesh(resLow, meadowLow, "meadow_low");
    check(resLow.parts[0].indices.size() < resA.parts[0].indices.size(),
          "Low detail must have fewer triangles than High detail");

    // 4. Validation errors (limits and NaN).
    auto badCount = meadowA;
    badCount.bladeCount = Vegetation::GrassTuftLimits::kMaxBlades + 1u;
    check(!Vegetation::buildGrassTuft(badCount).ok(), "bladeCount upper limit rejected");

    auto badNan = meadowA;
    badNan.bladeHeight = std::numeric_limits<float>::quiet_NaN();
    check(!Vegetation::buildGrassTuft(badNan).ok(), "NaN bladeHeight rejected");

    auto badWidth = meadowA;
    badWidth.bladeWidth = 0.0f;
    check(!Vegetation::buildGrassTuft(badWidth).ok(), "zero bladeWidth rejected");

    if (gFailures != 0) {
        std::cerr << gFailures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "GRASS TUFT TEST PASSED\n";
    return EXIT_SUCCESS;
}
