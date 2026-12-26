#pragma once

#include "Viewport/RasterControls.h"
#include "Viewport/RasterGpuTimers.h"
#include "Viewport/RasterViewportFrameRing.h"
#include "Viewport/VisibilityRaster.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

namespace Backend {

// Render thread only. A second frame may never reach the normal timer collector.
class RasterStartupTrace {
public:
    explicit RasterStartupTrace(const RasterGpuTimers& timers) {
        static unsigned remaining = [] {
            const char* value = std::getenv("RAYTROPHI_RASTER_TRACE");
            return value && std::strcmp(value, "1") == 0 ? 8u : 0u;
        }();
        if (!remaining) {
            return;
        }
        frame = 9u - remaining--;
        expectedSerial = timers.lastRecordedSerial() + 1;
        const auto& state = VisibilityRaster::state();
        write(std::string("recorded path=") + (state.active ? "visibility" : "forward")
              + " reason=" + state.reason);
    }

    void finish(RasterGpuTimers& timers, VulkanRT::VulkanDevice& device,
                RasterViewportFrameRing* ring, bool submitted) const {
        if (!frame) {
            return;
        }
        if (ring) {
            if (submitted) {
                write("submitted, waiting for fence");
                ring->waitAll(false, "raster startup trace");
            }
            if (!submitted || ring->lastResult() != VK_SUCCESS) {
                write(std::string(submitted ? "wait" : "submit") + " VkResult="
                      + std::to_string(ring->lastResult()));
                return;
            }
        }
        if (!(RasterControls::read() & RasterControls::timing)) {
            write("timestamps disabled");
            return;
        }
        if (!timers.supported()) {
            write(timers.unsupportedReason());
            return;
        }
        const auto gpu = timers.collect(device);
        if (!gpu.available || gpu.frameSerial != expectedSerial) {
            write("GPU timestamps unavailable");
            return;
        }
        write("total_gpu_ms=" + std::to_string(gpu.totalMs));
        for (std::size_t i = 0; i < gpu.stageRan.size(); ++i) {
            if (gpu.stageRan[i]) {
                const char* name = rasterStageName(static_cast<RasterStage>(i));
                write(std::string(name) + " gpu_ms=" + std::to_string(gpu.stageMs[i]));
            }
        }
    }

private:
    unsigned frame = 0;
    std::uint64_t expectedSerial = 0;

    void write(const std::string& message) const {
        static std::ofstream log("raster_startup.log", std::ios::app);
        const auto line = "[raster frame=" + std::to_string(frame) + "] " + message;
        log << line << std::endl;
        if (!log) {
            std::fprintf(stderr, "%s\n", line.c_str());
            std::fflush(stderr);
        }
    }
};

} // namespace Backend
