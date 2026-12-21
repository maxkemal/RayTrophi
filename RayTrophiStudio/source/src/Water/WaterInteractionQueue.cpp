#include "Water/WaterInteractionQueue.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace Water {

WaterInteractionQueue& WaterInteractionQueue::global() {
    static WaterInteractionQueue instance;
    return instance;
}

void WaterInteractionQueue::pushWakeImpulse(const WaterWakeImpulse& impulse) {
    if (!std::isfinite(impulse.worldPos.x) ||
        !std::isfinite(impulse.worldPos.z) ||
        !std::isfinite(impulse.radiusMeters) ||
        !std::isfinite(impulse.strength) ||
        impulse.radiusMeters <= 0.0f ||
        std::abs(impulse.strength) <= 1e-6f) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (wakes_.size() >= kMaxPendingWakes) {
        wakes_.erase(wakes_.begin());
    }
    wakes_.push_back(impulse);
}

size_t WaterInteractionQueue::drainWakeImpulses(std::vector<WaterWakeImpulse>& out,
                                                size_t maxCount) {
    out.clear();
    if (maxCount == 0u) {
        return 0u;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t n = (std::min)(wakes_.size(), maxCount);
    if (n == 0u) {
        return 0u;
    }
    out.insert(out.end(), wakes_.begin(), wakes_.begin() + static_cast<ptrdiff_t>(n));
    wakes_.erase(wakes_.begin(), wakes_.begin() + static_cast<ptrdiff_t>(n));
    return n;
}

size_t WaterInteractionQueue::pendingWakeCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return wakes_.size();
}

void WaterInteractionQueue::pushSplashEvent(const WaterSplashEvent& event) {
    if (!std::isfinite(event.worldPos.x) ||
        !std::isfinite(event.worldPos.y) ||
        !std::isfinite(event.worldPos.z) ||
        !std::isfinite(event.intensity) ||
        event.intensity <= 0.0f) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (splashes_.size() >= kMaxPendingSplashes) {
        splashes_.erase(splashes_.begin());
    }
    splashes_.push_back(event);
}

size_t WaterInteractionQueue::drainSplashEvents(std::vector<WaterSplashEvent>& out,
                                                size_t maxCount) {
    out.clear();
    if (maxCount == 0u) {
        return 0u;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t n = (std::min)(splashes_.size(), maxCount);
    if (n == 0u) {
        return 0u;
    }
    out.insert(out.end(), splashes_.begin(), splashes_.begin() + static_cast<ptrdiff_t>(n));
    splashes_.erase(splashes_.begin(), splashes_.begin() + static_cast<ptrdiff_t>(n));
    return n;
}

size_t WaterInteractionQueue::pendingSplashCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return splashes_.size();
}

void WaterInteractionQueue::setShoreField(ShoreFieldData field) {
    if (!field.valid()) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    shoreField_ = std::move(field);
    ++shoreFieldVersion_;
}

void WaterInteractionQueue::clearShoreField() {
    std::lock_guard<std::mutex> lock(mutex_);
    shoreField_ = ShoreFieldData{};
    ++shoreFieldVersion_;
}

uint64_t WaterInteractionQueue::shoreFieldVersion() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return shoreFieldVersion_;
}

ShoreFieldStatus WaterInteractionQueue::shoreFieldStatus() const {
    std::lock_guard<std::mutex> lock(mutex_);
    ShoreFieldStatus st;
    st.hasField = shoreField_.valid();
    st.version = shoreFieldVersion_;
    if (st.hasField) {
        st.width = shoreField_.desc.width;
        st.height = shoreField_.desc.height;
        st.worldOriginX = shoreField_.desc.worldOriginX;
        st.worldOriginZ = shoreField_.desc.worldOriginZ;
        st.worldSizeX = shoreField_.desc.worldSizeX;
        st.worldSizeZ = shoreField_.desc.worldSizeZ;
        st.waterElevation = shoreField_.desc.waterElevation;
    }
    return st;
}

bool WaterInteractionQueue::copyShoreFieldIfNewer(uint64_t lastSeenVersion,
                                                  ShoreFieldData& outField,
                                                  uint64_t& outVersion) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (shoreFieldVersion_ == lastSeenVersion || !shoreField_.valid()) {
        return false;
    }
    outField = shoreField_;
    outVersion = shoreFieldVersion_;
    return true;
}

void WaterInteractionQueue::clearEvents() {
    std::lock_guard<std::mutex> lock(mutex_);
    wakes_.clear();
    splashes_.clear();
}

void WaterInteractionQueue::rasterizeWakeImpulses(const WaterWakeImpulse* impulses,
                                                  size_t count,
                                                  float originX,
                                                  float originZ,
                                                  float spanMeters,
                                                  uint32_t resolution,
                                                  float* outGrid) {
    if (!outGrid || resolution == 0u) {
        return;
    }
    const size_t total = static_cast<size_t>(resolution) * static_cast<size_t>(resolution);
    std::memset(outGrid, 0, total * sizeof(float));
    if (!impulses || count == 0u || spanMeters <= 1e-4f) {
        return;
    }

    const float cellSize = spanMeters / static_cast<float>(resolution);
    const float invCell = 1.0f / cellSize;
    const float halfSpan = spanMeters * 0.5f;
    const float minX = originX - halfSpan;
    const float minZ = originZ - halfSpan;

    for (size_t i = 0; i < count; ++i) {
        const WaterWakeImpulse& w = impulses[i];
        const float r = (std::max)(w.radiusMeters, cellSize * 0.75f);
        const float fx = (w.worldPos.x - minX) * invCell;
        const float fz = (w.worldPos.z - minZ) * invCell;
        const int radCells = static_cast<int>(std::ceil(r * invCell));

        const int x0 = (std::max)(0, static_cast<int>(std::floor(fx)) - radCells);
        const int x1 = (std::min)(static_cast<int>(resolution) - 1, static_cast<int>(std::ceil(fx)) + radCells);
        const int z0 = (std::max)(0, static_cast<int>(std::floor(fz)) - radCells);
        const int z1 = (std::min)(static_cast<int>(resolution) - 1, static_cast<int>(std::ceil(fz)) + radCells);

        const float r2 = r * r;
        for (int z = z0; z <= z1; ++z) {
            const float wz = minZ + (static_cast<float>(z) + 0.5f) * cellSize;
            const float dz = wz - w.worldPos.z;
            for (int x = x0; x <= x1; ++x) {
                const float wx = minX + (static_cast<float>(x) + 0.5f) * cellSize;
                const float dx = wx - w.worldPos.x;
                const float d2 = dx * dx + dz * dz;
                if (d2 >= r2) {
                    continue;
                }
                const float t = 1.0f - (d2 / r2);
                const float falloff = t * t;
                const size_t idx = static_cast<size_t>(z) * resolution + static_cast<size_t>(x);
                outGrid[idx] = std::clamp(outGrid[idx] + w.strength * falloff, -4.0f, 4.0f);
            }
        }
    }
}

// ------------------------------------------------------------ wave probe

WaterWaveProbeMailbox& WaterWaveProbeMailbox::global() {
    static WaterWaveProbeMailbox instance;
    return instance;
}

uint64_t WaterWaveProbeMailbox::arm(uint32_t waveSet) {
    std::lock_guard<std::mutex> lock(mutex_);
    // A request already copied keeps its id; a new arm only replaces one that
    // has not been recorded yet.
    if (armed_ != 0 && inFlight_) {
        return armed_;
    }
    armed_ = nextRequest_++;
    armedSet_ = waveSet;
    return armed_;
}

uint32_t WaterWaveProbeMailbox::requestedWaveSet() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return armedSet_;
}

bool WaterWaveProbeMailbox::takeRequest(uint64_t& outRequestId) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (armed_ == 0 || inFlight_) {
        return false;
    }
    inFlight_ = true;
    outRequestId = armed_;
    return true;
}

void WaterWaveProbeMailbox::publish(const WaterWaveProbeResult& result) {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_ = result;
    latest_.serial = armed_;
    armed_ = 0;
    inFlight_ = false;
    lastError_.clear();
}

void WaterWaveProbeMailbox::fail(const std::string& reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    lastError_ = reason;
    armed_ = 0;
    inFlight_ = false;
}

bool WaterWaveProbeMailbox::pending() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return armed_ != 0;
}

uint64_t WaterWaveProbeMailbox::armedRequest() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return armed_;
}

WaterWaveProbeResult WaterWaveProbeMailbox::latest(std::string* lastError) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (lastError) {
        *lastError = lastError_;
    }
    return latest_;
}

} // namespace Water