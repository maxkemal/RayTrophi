#pragma once

#include <atomic>

namespace AppRuntime::PerfToggles {

inline std::atomic<bool>& surfacePaintComputeFlag() {
    static std::atomic<bool> flag{true};
    return flag;
}

inline std::atomic<bool>& surfacePaintPbrChannelsFlag() {
    static std::atomic<bool> flag{true};
    return flag;
}

inline std::atomic<bool>& particleCollisionFlag() {
    static std::atomic<bool> flag{true};
    return flag;
}

inline std::atomic<bool>& particleBillboardsFlag() {
    static std::atomic<bool> flag{true};
    return flag;
}

inline bool surfacePaintCompute() {
    return surfacePaintComputeFlag().load(std::memory_order_relaxed);
}

inline void setSurfacePaintCompute(bool enabled) {
    surfacePaintComputeFlag().store(enabled, std::memory_order_relaxed);
}

inline bool surfacePaintPbrChannels() {
    return surfacePaintPbrChannelsFlag().load(std::memory_order_relaxed);
}

inline void setSurfacePaintPbrChannels(bool enabled) {
    surfacePaintPbrChannelsFlag().store(enabled, std::memory_order_relaxed);
}

inline bool particleCollision() {
    return particleCollisionFlag().load(std::memory_order_relaxed);
}

inline void setParticleCollision(bool enabled) {
    particleCollisionFlag().store(enabled, std::memory_order_relaxed);
}

inline bool particleBillboards() {
    return particleBillboardsFlag().load(std::memory_order_relaxed);
}

inline void setParticleBillboards(bool enabled) {
    particleBillboardsFlag().store(enabled, std::memory_order_relaxed);
}

} // namespace AppRuntime::PerfToggles
