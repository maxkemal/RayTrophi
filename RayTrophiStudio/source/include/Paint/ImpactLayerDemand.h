#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <utility>

namespace Paint {

// Only dimensions and counts cross from simulation to the device owners.
// Never retain a surface, a material pointer or a GPU handle here.
class ImpactLayerDemand {
public:
    using Extent = std::pair<uint32_t, uint32_t>;
    using Counts = std::map<Extent, uint32_t>;

    static ImpactLayerDemand& instance() {
        static ImpactLayerDemand demand;
        return demand;
    }

    void publish(Counts counts) {
        std::lock_guard<std::mutex> lock(mutex_);
        counts_.swap(counts);
    }

    Counts snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return counts_;
    }

private:
    mutable std::mutex mutex_;
    Counts counts_;
};

} // namespace Paint
