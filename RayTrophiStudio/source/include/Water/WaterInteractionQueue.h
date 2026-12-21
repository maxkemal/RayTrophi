#pragma once

#include "Water/WaterPhysicsBridge.h"
#include "Water/WaterShoreField.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace Water {

struct ShoreFieldStatus {
    bool hasField = false;
    uint64_t version = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    float worldOriginX = 0.0f;
    float worldOriginZ = 0.0f;
    float worldSizeX = 0.0f;
    float worldSizeZ = 0.0f;
    float waterElevation = 0.0f;
};

// Thread-safe runtime interaction hub shared by Physics, Terrain, VFX, Audio,
// Scripting/IPC, and WaterVulkanRenderer (platform-independent: PC + Android).
// Bounded queues prevent unbounded growth if consumers temporarily pause.
class WaterInteractionQueue {
public:
    static constexpr size_t kMaxPendingWakes = 256u;
    static constexpr size_t kMaxPendingSplashes = 64u;

    static WaterInteractionQueue& global();

    void pushWakeImpulse(const WaterWakeImpulse& impulse);
    size_t drainWakeImpulses(std::vector<WaterWakeImpulse>& out, size_t maxCount = kMaxPendingWakes);
    size_t pendingWakeCount() const;

    void pushSplashEvent(const WaterSplashEvent& event);
    size_t drainSplashEvents(std::vector<WaterSplashEvent>& out, size_t maxCount = kMaxPendingSplashes);
    size_t pendingSplashCount() const;

    // Publishes the active baked terrain-to-water Shore SDF / depth field.
    void setShoreField(ShoreFieldData field);
    void clearShoreField();
    uint64_t shoreFieldVersion() const;
    ShoreFieldStatus shoreFieldStatus() const;
    // Thread-safe copy of the current field if its version differs from lastSeenVersion.
    bool copyShoreFieldIfNewer(uint64_t lastSeenVersion,
                               ShoreFieldData& outField,
                               uint64_t& outVersion) const;

    // Clears queued impulses/splashes (used on scene reset or tests).
    void clearEvents();

    // Rasterizes dynamic wake impulses into a row-major R32F grid (e.g. for GPU upload
    // into water_swe_step.comp binding 2).
    static void rasterizeWakeImpulses(const WaterWakeImpulse* impulses,
                                      size_t count,
                                      float originX,
                                      float originZ,
                                      float spanMeters,
                                      uint32_t resolution,
                                      float* outGrid);

private:
    WaterInteractionQueue() = default;

    mutable std::mutex mutex_;
    std::vector<WaterWakeImpulse> wakes_;
    std::vector<WaterSplashEvent> splashes_;
    ShoreFieldData shoreField_;
    uint64_t shoreFieldVersion_ = 0;
};

// Statistics of one GPU wave buffer (the RGBA16F animatedWaves array), read
// back after its frame retired. This is the instrument for the W0 acceptance:
// measured 4 sigma(h) against the spectrum's Hm0, and a hash for "same water
// time -> bit-identical buffer".
struct WaterWaveProbeResult {
    bool valid = false;
    uint64_t serial = 0;           // increments per completed probe
    uint64_t recordedFrame = 0;
    double timeSeconds = 0.0;      // water time the buffer was built for
    float loopTimeSeconds = 0.0f;  // the wrapped, scaled time the GPU used
    uint64_t layoutVersion = 0;
    uint32_t resolution = 0;
    uint32_t cascades = 0;
    uint32_t waveSet = 0;                 // set whose layers were copied (W1)
    std::array<double, 4> heightSigma{};  // per cascade, metres
    std::array<double, 4> heightMin{};
    std::array<double, 4> heightMax{};
    std::array<double, 4> foamCoverage{}; // fraction of texels with foamGen > 0.3
    // Decoded RGBA of the copied layers (cascades x res x res x 4 floats:
    // dx, h, dz, foamGen) for point sampling by the API. Shared, immutable.
    std::shared_ptr<const std::vector<float>> texels;
    double hm0Measured = 0.0;             // 4 * sqrt(sum of cascade variances)
    uint64_t hash = 0;                    // FNV-1a 64 over the raw half-float bytes
    bool wavesComputedThisFrame = false;  // false = buffer reused (time unchanged)
};

// Request/response mailbox between the API (any thread) and the renderer
// (records on the frame thread). CPU-only on purpose: the API and the
// standalone core test link it without Vulkan.
class WaterWaveProbeMailbox {
public:
    static WaterWaveProbeMailbox& global();

    // Returns the request id; the next recorded wave pass copies the layers
    // of `waveSet` (W1: one set of cascades per distinct sea).
    uint64_t arm(uint32_t waveSet = 0);
    uint32_t requestedWaveSet() const;                 // renderer side
    bool takeRequest(uint64_t& outRequestId);          // renderer side
    void publish(const WaterWaveProbeResult& result);  // renderer side
    void fail(const std::string& reason);              // renderer side
    bool pending() const;
    // Latest completed result (valid=false if none yet) and the last failure.
    WaterWaveProbeResult latest(std::string* lastError = nullptr) const;
    uint64_t armedRequest() const;

private:
    WaterWaveProbeMailbox() = default;
    mutable std::mutex mutex_;
    uint64_t nextRequest_ = 1;
    uint64_t armed_ = 0;      // 0 = nothing requested
    uint32_t armedSet_ = 0;
    bool inFlight_ = false;   // copy recorded, waiting for its frame to retire
    WaterWaveProbeResult latest_;
    std::string lastError_;
};

} // namespace Water