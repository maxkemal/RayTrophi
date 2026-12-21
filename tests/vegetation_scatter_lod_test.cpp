#include "../RayTrophiStudio/source/include/Viewport/ScatterLod.h"
#include "../RayTrophiStudio/source/src/Viewport/ScatterLodBounds.h"

#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void checkNear(float actual, float expected, const char* message) {
    check(std::fabs(actual - expected) <= 1e-6f, message);
}

} // namespace

int main() {
    struct Point {
        float x, y, z;
        Point operator-(const Point& p) const {
            return {x - p.x, y - p.y, z - p.z};
        }
    };
    struct Box {
        Point min, max;
        bool is_valid() const {
            return max.x >= min.x;
        }
    };
    const std::unordered_map<int, Box> boxes{{1, {{2, 0, 0}, {8, 8, 0}}},
                                              {2, {{2, 0, 0}, {1, 1, 1}}}};
    float half[4]{};
    ScatterLod::readHalfExtent(boxes, 1, half);
    check(half[3] == 0, "custom policy must not enable fitted bounds");
    checkNear(ScatterLod::enableAutoFit(half), 5, "auto radius");
    check(half[3] == 1, "valid bounds must enable auto fit");
    for (int key : {2, 3}) {
        ScatterLod::readHalfExtent(boxes, key, half);
        check(ScatterLod::enableAutoFit(half) == 0 && half[3] == 0, "invalid or absent box");
    }

    using ScatterLod::Mode;
    using ScatterLod::Settings;

    // With LOD2 disabled, the proxy must not start nearer than LOD1. The
    // cull threshold is then capped by the same effective proxy boundary.
    Settings lod2Disabled{};
    lod2Disabled.mode = static_cast<unsigned char>(Mode::Custom);
    lod2Disabled.lod1_px = 96.0f;
    lod2Disabled.lod2_px = 0.0f;
    lod2Disabled.proxy_px = 180.0f;
    lod2Disabled.cull_px = 160.0f;
    const auto noLod2 = ScatterLod::resolve(lod2Disabled, true);
    check(noLod2.enabled, "LOD1 plus proxy should enable custom LOD");
    checkNear(noLod2.lod1_px, 96.0f, "LOD1 threshold changed");
    checkNear(noLod2.lod2_px, 0.0f, "disabled LOD2 became enabled");
    checkNear(noLod2.proxy_px, 96.0f, "proxy was not capped to LOD1");
    checkNear(noLod2.cull_px, 96.0f, "cull threshold exceeded effective proxy cap");

    // Disabling LOD1 must not discard a valid LOD2. The proxy remains the
    // next coarser level and culling is still limited by that proxy boundary.
    Settings lod1Disabled{};
    lod1Disabled.mode = static_cast<unsigned char>(Mode::Custom);
    lod1Disabled.lod1_px = 0.0f;
    lod1Disabled.lod2_px = 48.0f;
    lod1Disabled.proxy_px = 16.0f;
    lod1Disabled.cull_px = 32.0f;
    const auto noLod1 = ScatterLod::resolve(lod1Disabled, true);
    check(noLod1.enabled, "LOD2 plus proxy should enable custom LOD");
    checkNear(noLod1.lod1_px, 0.0f, "disabled LOD1 became enabled");
    checkNear(noLod1.lod2_px, 48.0f, "enabled LOD2 was lost");
    checkNear(noLod1.proxy_px, 16.0f, "proxy threshold changed with LOD1 disabled");
    checkNear(noLod1.cull_px, 16.0f, "cull threshold was not capped by proxy");

    // Explicitly turning every threshold off must leave the chain disabled,
    // while still preserving bounded keep fractions for a later re-enable.
    Settings allOff{};
    allOff.mode = static_cast<unsigned char>(Mode::Custom);
    allOff.lod1_px = 0.0f;
    allOff.lod2_px = 0.0f;
    allOff.proxy_px = 0.0f;
    allOff.cull_px = 0.0f;
    allOff.lod1_keep = 0.01f;
    allOff.lod2_keep = 1.2f;
    const auto disabled = ScatterLod::resolve(allOff, true);
    check(!disabled.enabled, "all-off custom LOD remained enabled");
    checkNear(disabled.lod1_px, 0.0f, "all-off LOD1 threshold is nonzero");
    checkNear(disabled.lod2_px, 0.0f, "all-off LOD2 threshold is nonzero");
    checkNear(disabled.proxy_px, 0.0f, "all-off proxy threshold is nonzero");
    checkNear(disabled.cull_px, 0.0f, "all-off cull threshold is nonzero");
    checkNear(disabled.lod1_keep, 0.02f, "LOD1 keep lower limit not enforced");
    checkNear(disabled.lod2_keep, 0.02f, "LOD2 keep ordering not enforced");

    // Keep fractions are bounded independently, then LOD2 is never allowed
    // to retain more geometry than LOD1.
    Settings keepLimits{};
    keepLimits.mode = static_cast<unsigned char>(Mode::Custom);
    keepLimits.lod1_px = 100.0f;
    keepLimits.lod2_px = 50.0f;
    keepLimits.proxy_px = 20.0f;
    keepLimits.lod1_keep = 1.5f;
    keepLimits.lod2_keep = 0.8f;
    const auto boundedKeeps = ScatterLod::resolve(keepLimits, true);
    checkNear(boundedKeeps.lod1_keep, 0.95f, "LOD1 keep upper limit not enforced");
    checkNear(boundedKeeps.lod2_keep, 0.8f, "LOD2 keep unexpectedly changed");

    return 0;
}
