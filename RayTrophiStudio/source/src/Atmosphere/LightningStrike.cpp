#include "Atmosphere/LightningStrike.h"

#include <array>
#include <mutex>

namespace atmosphere {
namespace {

struct CacheEntry {
    bool used = false;
    uint32_t key = 0;
    uint64_t generation = 0;
    bool found = false;
    LightningStrikeTarget target;
};

// Four lanes, each alive for under a second; a few spare slots cover the
// render, viewport and thunder-audio evaluations of neighbouring times.
constexpr int kCacheSize = 16;
constexpr int kLanes = 4;

std::mutex g_mutex;
LightningStrikeResolver g_resolver;
std::array<CacheEntry, kCacheSize> g_cache;
int g_next = 0;
std::array<LightningStrikeTarget, kLanes> g_lanes;
std::array<ForcedLightning, kLanes> g_forced;
int g_forcedNext = 0;
uint32_t g_forcedSerial = 0;

} // namespace

void setLightningStrikeResolver(LightningStrikeResolver resolver) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_resolver = std::move(resolver);
    g_cache = {};
}

bool resolveLightningStrike(uint32_t eventKey, float x, float z, float topY,
                            float strikingDistance, LightningStrikeTarget& out) {
    LightningStrikeResolver resolver;
    uint64_t generation = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (!g_resolver.query) return false;
        resolver = g_resolver;
    }
    if (resolver.generation) generation = resolver.generation();
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        for (const CacheEntry& e : g_cache) {
            if (e.used && e.key == eventKey && e.generation == generation) {
                out = e.target;
                return e.found;
            }
        }
    }
    LightningStrikeTarget target;
    target.striking_distance_m = strikingDistance;
    const bool found = resolver.query(x, z, topY, strikingDistance, target) && target.found;
    target.found = found;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        CacheEntry& e = g_cache[static_cast<size_t>(g_next)];
        g_next = (g_next + 1) % kCacheSize;
        e.used = true;
        e.key = eventKey;
        e.generation = generation;
        e.found = found;
        e.target = target;
    }
    out = target;
    return found;
}

void publishLightningStrike(int lane, const LightningStrikeTarget& target) {
    if (lane < 0 || lane >= kLanes) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    g_lanes[static_cast<size_t>(lane)] = target;
}

LightningStrikeTarget lightningStrikeForLane(int lane) {
    if (lane < 0 || lane >= kLanes) return {};
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_lanes[static_cast<size_t>(lane)];
}

int requestForcedLightning(double onset_s, bool has_position, float x, float z,
                           float intensity_scale) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const int lane = g_forcedNext;
    g_forcedNext = (g_forcedNext + 1) % kLanes;
    ForcedLightning& f = g_forced[static_cast<size_t>(lane)];
    f.used = true;
    f.serial = ++g_forcedSerial;
    f.onset_s = onset_s;
    f.has_position = has_position;
    f.x = x;
    f.z = z;
    f.intensity_scale = intensity_scale;
    return lane;
}

bool forcedLightningForLane(int lane, double time_s, ForcedLightning& out) {
    if (lane < 0 || lane >= kLanes) return false;
    std::lock_guard<std::mutex> lock(g_mutex);
    ForcedLightning& f = g_forced[static_cast<size_t>(lane)];
    if (!f.used) return false;
    if (time_s > f.onset_s + 30.0) {   // long past any flash duration
        f = ForcedLightning{};
        return false;
    }
    out = f;
    return true;
}

bool anyForcedLightning() {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (const ForcedLightning& f : g_forced) {
        if (f.used) return true;
    }
    return false;
}

} // namespace atmosphere
