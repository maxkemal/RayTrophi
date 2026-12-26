#pragma once

#include <cstdint>
#include <string>

// What the last raster frame drew. Apart from InsectRender.h, so that readers need no Vulkan.
namespace Fauna::Render {

struct Stats {
    uint32_t alive = 0;   // insect poses the core published
    uint32_t drawn = 0;   // after culling
    uint32_t dropped = 0; // over the buffer; never silent
    uint32_t animals_alive = 0, animals_drawn = 0; // Light and Full
    uint64_t vertices = 0;
    double cpu_us = 0.0;
    std::string reason; // why nothing is drawn although insects live
};

struct RtStats {
    uint64_t sequence = 0, sample = 0;
    const char* sunVisibility = "inactive";
    uint32_t drawn = 0;
    uint32_t measured = 0;
    double gpuUs = -1.0;
    const char* measuredVisibility = "inactive";
};

inline RtStats& lastRtFrame() {
    static RtStats stats;
    return stats;
}

// The creatures as geometry of the ray traced scene.
struct RtSceneStats {
    uint32_t creatures = 0, triangles = 0;
    uint32_t dropped = 0;       // over the vertex buffer; never silent
    uint64_t frames = 0;        // how often the geometry was rebuilt
    uint32_t tlas_rebuilds = 0; // the hitch when the first creature appears
    double gpu_us = -1.0;       // vertices and acceleration structure
    std::string issue;
};

inline RtSceneStats& lastRtScene() {
    static RtSceneStats stats;
    return stats;
}

inline Stats& lastFrame() { // main thread only
    static Stats stats;
    return stats;
}

} // namespace Fauna::Render
