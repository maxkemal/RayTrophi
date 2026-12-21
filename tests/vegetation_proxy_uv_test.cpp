#include "../RayTrophiStudio/source/src/Viewport/ScatterProxyUV.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void checkNear(float actual, float expected, const char* message) {
    check(std::abs(actual - expected) <= 1e-5f, message);
}

} // namespace

int main() {
    constexpr std::uint32_t kImpostorBit = 0x80000000u;

    // Three source bands carry two materials. The proxy has one triangle per
    // material, with the high bit marking its distant proxy material IDs.
    const std::vector<float> sourcePositions = {
        0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.0f,
        1.0f, 0.5f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f,
    };
    const std::vector<float> sourceUvs = {
        0.10f, 0.20f, 0.20f, 0.30f, 0.30f, 0.40f,
        0.40f, 0.50f, 0.50f, 0.60f, 0.60f, 0.70f,
    };
    const std::vector<std::uint32_t> sourceMaterials = {1u, 2u, 1u, 2u, 1u, 2u};

    const std::vector<float> proxyPositions = {
        0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 1.0f, 0.5f, 1.0f, 0.0f, 1.0f, 1.0f,
    };
    const std::vector<std::uint32_t> proxyMaterials = {
        kImpostorBit | 1u, kImpostorBit | 1u, kImpostorBit | 1u,
        kImpostorBit | 2u, kImpostorBit | 2u, kImpostorBit | 2u,
    };
    std::vector<float> proxyUvs(proxyPositions.size() / 3u * 2u, -1.0f);

    ScatterProxy::resolveUVs<7>(
        &sourcePositions, &sourceUvs, &sourceMaterials, 0.0f, 1.0f,
        proxyPositions, proxyMaterials, proxyUvs);

    // Material 1 samples only its own source vertices. Material 2 must not
    // average across the same height bands with material 1.
    checkNear(proxyUvs[0], 0.10f, "material 1 lower U");
    checkNear(proxyUvs[1], 0.20f, "material 1 lower V");
    checkNear(proxyUvs[2], 0.30f, "material 1 middle U");
    checkNear(proxyUvs[3], 0.40f, "material 1 middle V");
    checkNear(proxyUvs[4], 0.50f, "material 1 upper U");
    checkNear(proxyUvs[5], 0.60f, "material 1 upper V");
    checkNear(proxyUvs[6], 0.20f, "material 2 lower U");
    checkNear(proxyUvs[7], 0.30f, "material 2 lower V");
    checkNear(proxyUvs[8], 0.40f, "material 2 middle U");
    checkNear(proxyUvs[9], 0.50f, "material 2 middle V");
    checkNear(proxyUvs[10], 0.60f, "material 2 upper U");
    checkNear(proxyUvs[11], 0.70f, "material 2 upper V");

    const std::vector<std::uint32_t> sparse = {1u, 1u, 1u, 2u, 2u, 2u};
    ScatterProxy::resolveUVs<7>(&sourcePositions, &sourceUvs, &sparse, 0.f, 1.f,
                                proxyPositions, proxyMaterials, proxyUvs);
    checkNear(proxyUvs[0], 0.15f, "average only this material");
    checkNear(proxyUvs[4], 0.30f, "upper edge uses nearest material 1 sample");
    checkNear(proxyUvs[6], 0.40f, "lower edge uses nearest material 2 sample");

    const std::vector<float> petals = {
        0.1f, 11.f / 64, 0.2f, 0.5f, 0.3f, 11.f / 64,
        0.4f, 0.5f, 0.5f, 53.f / 64, 0.6f, 0.5f,
    };
    ScatterProxy::resolveUVs<7>(&sourcePositions, &petals, &sourceMaterials, 0.f, 1.f,
                                proxyPositions, proxyMaterials, proxyUvs);
    checkNear(proxyUvs[5], 11.f / 64, "do not cross flower atlas bands");

    // Missing source attributes must be a no-op. A caller can then fall back
    // to the existing unshaded proxy path without receiving bogus UVs.
    std::vector<float> unchanged(proxyUvs.size(), 0.375f);
    ScatterProxy::resolveUVs<7>(
        nullptr, nullptr, nullptr, 0.0f, 1.0f,
        proxyPositions, proxyMaterials, unchanged);
    check(std::all_of(unchanged.begin(), unchanged.end(),
                      [](float value) { return value == 0.375f; }),
          "missing source attributes changed UVs");

    return 0;
}
