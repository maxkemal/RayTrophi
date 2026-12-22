#include "Water/WaterInteractionQueue.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace Water {

WaterInteractionQueue& WaterInteractionQueue::global() {
    static WaterInteractionQueue instance;
    return instance;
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