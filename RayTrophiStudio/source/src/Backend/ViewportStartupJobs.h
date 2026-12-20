#pragma once

#include "PerfProfile.h"
#include <vulkan/vulkan.h>
#include <future>
#include <system_error>
#include <thread>
#include <utility>

namespace Backend::ViewportStartup {

inline unsigned workers() {
#if defined(RT_PLAYER) && !defined(__ANDROID__)
    static const unsigned cores = std::thread::hardware_concurrency();
    return cores >= 8 ? 3u : cores >= 4 ? 1u : 0u;
#else
    return 0;
#endif
}

// All jobs finish while the create info, shader modules, specialization constants
// and render pass are alive. Vulkan internally synchronizes this pipeline cache.
template<class Base, class Covered, class Snow, class Cleanup>
VkResult buildMaterials(Base base, Covered covered, Snow snow, Cleanup cleanup) {
    RTPERF_FRAME_SCOPE("startup.material.group");
    const auto compileCovered = [&] {
        RTPERF_FRAME_SCOPE("startup.material.covered");
        covered();
    };
    const auto compileSnow = [&] {
        RTPERF_FRAME_SCOPE("startup.material.snow");
        snow();
    };
    std::future<void> coverage;
    std::future<void> patch;
    if (workers() >= 3) {
        RTPERF_FRAME_SCOPE("startup.material.launch");
        try {
            coverage = std::async(std::launch::async, compileCovered);
            patch = std::async(std::launch::async, compileSnow);
        } catch (const std::system_error&) {
            // Already launched jobs still get joined below.
        }
    }
    VkResult result;
    {
        RTPERF_FRAME_SCOPE("startup.material.opaque");
        result = base();
    }
    if (coverage.valid()) {
        coverage.get();
    } else if (result == VK_SUCCESS) {
        compileCovered();
    }
    if (patch.valid()) {
        patch.get();
    } else if (result == VK_SUCCESS) {
        compileSnow();
    }
    if (result != VK_SUCCESS) {
        cleanup();
    }
    return result;
}

} // namespace Backend::ViewportStartup
