#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// HIZ-1: private CPU accumulation lifecycle, used by Renderer and standalone
// regression. This works with Renderer's existing validity flag, so no broad
// Renderer.h ABI/layout change or per-renderer side table is needed.
namespace CpuAccumulation {
template<class State>
inline void invalidate(State& s) {
    s.cpu_accumulated_samples = 0;
    s.cpu_accumulation_valid = false;
    s.cpu_last_camera_hash = 0;
    s.cpu_pixel_list_valid = false;
    s.invalidateCPUDenoisedBuffer();
    // These AOV arrays are shared with the GPU stylize readback. Never allow
    // another path to observe a previous scene merely because sizes still match.
    s.m_stylizeAOVValid = false;
}

template<class State>
inline bool needsClear(const State& s, std::size_t pixels, uint64_t cameraHash) {
    return !s.cpu_accumulation_valid || s.cpu_last_camera_hash != cameraHash ||
        s.cpu_accumulation_buffer.size() != pixels ||
        s.cpu_albedo_accumulation_buffer.size() != pixels ||
        s.cpu_normal_accumulation_buffer.size() != pixels ||
        s.cpu_world_position_accumulation_buffer.size() != pixels ||
        s.cpu_depth_accumulation_buffer.size() != pixels ||
        s.cpu_material_id_buffer.size() != pixels ||
        s.cpu_variance_buffer.size() != pixels;
}

template<class T>
inline void clearLane(std::vector<T>& lane, std::size_t pixels, const T& value) {
    if (lane.size() == pixels) std::fill(lane.begin(), lane.end(), value);
    else lane.assign(pixels, value); // size change: don't resize then clear twice
}

template<class State>
inline void clearForCPU(State& s, std::size_t pixels, uint64_t cameraHash) {
    invalidate(s);
    const typename State::Vec4 zero{0.f, 0.f, 0.f, 0.f};
    clearLane(s.cpu_accumulation_buffer, pixels, zero);
    clearLane(s.cpu_albedo_accumulation_buffer, pixels, zero);
    clearLane(s.cpu_normal_accumulation_buffer, pixels, zero);
    clearLane(s.cpu_world_position_accumulation_buffer, pixels, zero);
    clearLane(s.cpu_depth_accumulation_buffer, pixels, 0.f);
    clearLane(s.cpu_material_id_buffer, pixels, uint32_t{0xFFFFFFFFu});
    clearLane(s.cpu_variance_buffer, pixels, 0.f);
    // No stale photon contribution even when this pass has no eligible caster
    // lights, caustics were disabled, or the camera hash changed independently.
    if (s.cpu_photon_grid) {
        s.cpu_photon_grid->clear();
        s.cpu_photon_grid->frameSeed = 0;
        s.cpu_photon_grid->passCount = 0;
        s.cpu_photon_grid->stateHash = 0;
    }
    s.cpu_last_camera_hash = cameraHash;
    s.cpu_accumulation_valid = true;
}
}
