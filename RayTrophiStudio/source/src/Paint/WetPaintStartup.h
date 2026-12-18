#pragma once

#include "PerfProfile.h"
#include "SimulationCompute.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace Paint::WetPaintStartup {

// Impact pages own one surface. Keep large multi-surface canvas staging bounded.
inline bool compactPage(std::size_t surfaces, std::size_t texels) {
    return surfaces == 1 && texels <= 512u * 512u;
}

inline void finishGeometry(RayTrophiSim::SimulationComputeContext& compute,
                           std::size_t surfaces, std::size_t texels, bool& ok) {
    ok = compute.endTransferBatch() && ok;
    if (!ok || !compactPage(surfaces, texels)) {
        compute.synchronize();
    }
    // For a small page the following tile metadata submit also fences geometry.
}

inline bool uploadChannels(RayTrophiSim::SimulationComputeContext& compute,
                           RayTrophiSim::ComputeBufferHandle base,
                           RayTrophiSim::ComputeBufferHandle output,
                           const std::vector<uint32_t>& original,
                           std::size_t count, bool reveal, std::size_t surfaces) {
    RTPERF_FRAME_SCOPE("paint.wet.channel_upload");
    // Output starts as the first four source planes. The optional fifth
    // output is white opacity, whereas the fifth source contains UV metrics.
    std::vector<uint32_t> opacity;
    if (reveal) {
        opacity.assign(count, 0xffffffffu);
    }
    const auto bytes = count * sizeof(uint32_t);
    const bool batch = compactPage(surfaces, count);
    compute.synchronize();
    if (batch) {
        compute.beginTransferBatch();
    }
    bool ok = compute.uploadBuffer(base, original.data(), original.size() * sizeof(uint32_t)) &&
              compute.uploadBuffer(output, original.data(), 4 * bytes);
    if (ok && reveal) {
        ok = compute.uploadBuffer(output, opacity.data(), bytes, 4 * bytes);
    }
    if (batch) {
        ok = compute.endTransferBatch() && ok;
    }
    // Complete pending copies before the caller may replace or release buffers.
    compute.synchronize();
    return ok;
}

} // namespace Paint::WetPaintStartup
