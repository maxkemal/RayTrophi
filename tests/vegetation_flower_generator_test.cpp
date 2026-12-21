// Standalone unit test for Vegetation::buildFlower.
// Build & run independently (no Studio build required):
//   cl /std:c++20 /EHsc /I RayTrophiStudio/source/include
//      RayTrophiStudio/source/src/Vegetation/FlowerGenerator.cpp
//      tests/vegetation_flower_generator_test.cpp

#include "Vegetation/FlowerGenerator.h"

#include <algorithm>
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

void validatePart(const Vegetation::Part& part, const std::string& label) {
    const size_t vertCount = part.position.size() / 3u;
    check(vertCount > 0u, label + ": non-empty vertices");
    check(part.position.size() == vertCount * 3u, label + ": position multiple of 3");
    check(part.normal.size() == vertCount * 3u, label + ": normal size mismatch");
    check(part.color.size() == vertCount * 3u, label + ": color size mismatch");
    check(part.uv.size() == vertCount * 2u, label + ": uv size mismatch");
    check(part.indices.size() >= 3u && part.indices.size() % 3u == 0u, label + ": valid indices");

    for (size_t i = 0; i < vertCount; ++i) {
        const float px = part.position[i * 3u + 0u];
        const float py = part.position[i * 3u + 1u];
        const float pz = part.position[i * 3u + 2u];
        check(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz), label + ": finite pos");
        const float nx = part.normal[i * 3u + 0u];
        const float ny = part.normal[i * 3u + 1u];
        const float nz = part.normal[i * 3u + 2u];
        const float nLen = std::sqrt(nx * nx + ny * ny + nz * nz);
        check(std::isfinite(nLen) && std::fabs(nLen - 1.0f) < 1.0e-3f, label + ": unit normal");
        const float u = part.uv[i * 2u + 0u];
        const float v = part.uv[i * 2u + 1u];
        check(std::isfinite(u) && u >= -1.0e-5f && u <= 1.0f + 1.0e-5f, label + ": UV u range");
        check(std::isfinite(v) && v >= -1.0e-5f && v <= 1.0f + 1.0e-5f, label + ": UV v range");
    }

    for (size_t i = 0; i < part.indices.size(); i += 3u) {
        const uint32_t i0 = part.indices[i + 0u];
        const uint32_t i1 = part.indices[i + 1u];
        const uint32_t i2 = part.indices[i + 2u];
        check(i0 < vertCount && i1 < vertCount && i2 < vertCount, label + ": index bounds");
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
        check(std::isfinite(twiceArea) && twiceArea > 1.0e-9f, label + ": non-degenerate tri");
    }
}

void validateFlower(const Vegetation::BuildResult& res, const std::string& label) {
    check(res.ok(), label + ": expected ok, got error: " + res.error);
    check(res.parts.size() == 2u, label + ": expected Bark and Leaf parts");
    if (res.parts.size() != 2u) {
        return;
    }
    check(res.parts[0].slot == Vegetation::Slot::Bark, label + ": part 0 Bark");
    check(res.parts[1].slot == Vegetation::Slot::Leaf, label + ": part 1 Leaf");
    check(res.leaves > 0u, label + ": leaves > 0");
    validatePart(res.parts[0], label + ".bark");
    validatePart(res.parts[1], label + ".leaf");

    float minY = std::numeric_limits<float>::infinity();
    for (size_t i = 1; i < res.parts[0].position.size(); i += 3u) {
        minY = std::min(minY, res.parts[0].position[i]);
    }
    check(minY >= -0.02f && minY <= 0.02f, label + ": stem base near y = 0");
}

} // namespace

int main() {
    // 1. Seed repeatability (bit-identical output).
    const auto pA = Vegetation::flowerDaisyPreset(42);
    const auto pB = Vegetation::flowerDaisyPreset(42);
    const auto rA = Vegetation::buildFlower(pA);
    const auto rB = Vegetation::buildFlower(pB);
    validateFlower(rA, "daisy_42");
    check(rA.parts[0].position == rB.parts[0].position, "seed repeat: stem positions match");
    check(rA.parts[1].position == rB.parts[1].position, "seed repeat: leaf/petal positions match");
    check(rA.parts[0].indices == rB.parts[0].indices, "seed repeat: stem indices match");
    check(rA.parts[1].indices == rB.parts[1].indices, "seed repeat: leaf/petal indices match");

    // 2. Different seed produces different geometry.
    const auto rC = Vegetation::buildFlower(Vegetation::flowerDaisyPreset(43));
    validateFlower(rC, "daisy_43");
    check(rA.parts[0].position != rC.parts[0].position, "different seed: stems differ");

    // 3. All 4 presets valid.
    validateFlower(Vegetation::buildFlower(Vegetation::flowerPoppyPreset(7)), "poppy");
    validateFlower(Vegetation::buildFlower(Vegetation::flowerLavenderPreset(19)), "lavender");
    validateFlower(Vegetation::buildFlower(Vegetation::flowerButtercupPreset(88)), "buttercup");

    // 4. Low detail has fewer triangles than High detail.
    auto pLow = pA;
    pLow.detail = Vegetation::FlowerDetail::Low;
    const auto rLow = Vegetation::buildFlower(pLow);
    validateFlower(rLow, "daisy_low");
    check(rLow.parts[0].indices.size() < rA.parts[0].indices.size(), "Low stem tris < High");
    check(rLow.parts[1].indices.size() < rA.parts[1].indices.size(), "Low petal tris < High");

    // 5. Validation errors.
    auto badStems = pA;
    badStems.stemCount = Vegetation::FlowerLimits::kMaxStems + 1u;
    check(!Vegetation::buildFlower(badStems).ok(), "stemCount upper limit rejected");

    auto badNan = pA;
    badNan.stemHeight = std::numeric_limits<float>::quiet_NaN();
    check(!Vegetation::buildFlower(badNan).ok(), "NaN stemHeight rejected");

    auto badPetals = pA;
    badPetals.petalsPerHead = 2u;
    check(!Vegetation::buildFlower(badPetals).ok(), "petalsPerHead lower limit rejected");

    if (gFailures != 0) {
        std::cerr << gFailures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "FLOWER GENERATOR TEST PASSED\n";
    return EXIT_SUCCESS;
}
