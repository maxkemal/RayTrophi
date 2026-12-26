#pragma once
// Single-pass drawing (docs/dev/VISIBILITY_RENDER_PLAN.md). Covered meshes are
// rasterised once, into {draw, instance, triangle} ids plus depth; one fullscreen
// pass then shades each pixel from those ids. Meshes that cannot prove their
// coverage (glass, blended, material graphs), snow, spheres and water keep the
// forward path. No Vulkan types here: the API layer includes this header.
#include <cstdint>
#include <string>

namespace VisibilityRaster {
struct State {
    bool requested = true;
    bool active = false;          // the last recorded frame really used it
    uint32_t meshes = 0;          // meshes drawn through ids
    uint32_t draws = 0;           // draw table entries used
    uint32_t cutoutMeshes = 0;    // of those, meshes with an alpha test
    uint32_t forwardMeshes = 0;   // material meshes left to the forward path
    bool skipHidden = true;       // instances without pixels are drawn every few frames
    double buildMs = 0.0;         // last shading pipeline build
    std::string reason;           // why it is not active
};
void request(bool enabled);
bool requested();
void setSkipHidden(bool enabled);
bool skipHidden();
const State& state();
} // namespace VisibilityRaster
