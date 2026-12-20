#pragma once

#include "Fluid/MatterGpuRuntime.h"
#include "Fluid/MatterSubstanceState.h"
#include "ParticleSimulation.h"
#include <chrono>
#include <mutex>
#include <memory>

// One-shot export. Capture on the solver thread while its buffer handles are valid.
// No handles, particle references or device addresses escape the step.
namespace RayTrophiSim::MatterBake {
using Clock = std::chrono::steady_clock;
struct Push {
    float center[3], half, radius, dt, foam;
    uint32_t count, edge, mode;
};
static_assert(sizeof(Push) == 40);

struct Request {
    uint64_t ticket = 0;
    Clock::time_point expires{};
    std::weak_ptr<ParticleSimulationSystem> owner;
    std::string domain;
    bool dem = false;
    bool mpm = false;

    const char* lane() const {
        return dem ? "dem" : (mpm ? "mpm" : "liquid");
    }
    bool isolated = false;
    bool started = false;
    bool done = false;
    Push push{};
    std::string error;
    std::vector<uint8_t> bytes;
    double ms = 0;
};
inline std::mutex mutex;
inline Request current;
inline uint64_t sequence = 0;

inline bool matches(const ParticleSimulationSystem* system, const std::string& name) {
    return current.ticket && !current.done && current.owner.lock().get() == system &&
           current.domain == name && Clock::now() < current.expires;
}

inline bool beginGrains(const ParticleSimulationSystem* system, const std::string& name) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!matches(system, name) || !current.dem || current.started) {
        return false;
    }
    current.started = true;
    return current.isolated;
}

struct Scratch {
    SimulationComputeContext& compute;
    ComputeBufferHandle handle;
    bool pending = true;
    ~Scratch() {
        if (pending) {
            compute.synchronize();
        }
        compute.destroyBuffer(handle);
    }
};

inline const char* encode(SimulationComputeContext& compute, ComputeBufferHandle position,
                          ComputeBufferHandle velocity, Request& job) {
    if (!position.valid() || !velocity.valid() ||
        compute.backendType() != ComputeBackendType::VulkanCompute) {
        return "vfx_matter_requires_vulkan_buffers";
    }
    auto pc = job.push;
    const bool surface = pc.mode == 1;
    if (!pc.count || pc.count > (surface ? 2000000u : pc.edge * pc.edge / 2)) {
        return "vfx_matter_particle_capacity";
    }
    constexpr uint32_t cells = 32 * 32 * 32;
    const size_t bytes = surface ? cells * 4 : pc.edge * pc.edge * 8;
    const size_t flagOffset = surface ? cells * 12 : bytes;
    const auto usage = ComputeBufferUsage::Storage | ComputeBufferUsage::ReadWrite |
                       ComputeBufferUsage::Upload | ComputeBufferUsage::Download;
    const auto buffer = compute.createBuffer({"VfxMatter", flagOffset + 4, usage});
    if (!buffer.valid()) {
        return "vfx_matter_allocation_failed";
    }
    Scratch scratch{compute, buffer};
    const ComputeBufferHandle bindings[] = {position, velocity, buffer};
    ComputeDispatch cmd{};
    cmd.kernel = "sim_vfx_matter";
    cmd.buffers = bindings;
    cmd.buffer_count = 3;
    cmd.constants = &pc;
    cmd.constants_size = sizeof(pc);
    // Clear the padding, accumulator and error word on the same queue.
    pc.mode = surface ? 4u : 3u;
    cmd.groups.groups_x = static_cast<uint32_t>(flagOffset / 4 / 128 + 1);
    if (!compute.dispatch(cmd)) {
        return "vfx_matter_clear_failed";
    }
    pc.mode = job.push.mode;
    cmd.groups.groups_x = (pc.count + 127) / 128;
    if (!compute.dispatch(cmd)) {
        return "vfx_matter_dispatch_failed";
    }
    if (surface) {
        pc.mode = 2;
        cmd.groups.groups_x = cells / 128;
        if (!compute.dispatch(cmd)) {
            return "vfx_surface_finalize_failed";
        }
    }
    job.bytes.resize(bytes);
    uint32_t invalid = 0;
    compute.beginTransferBatch();
    const bool payload = compute.downloadBuffer(buffer, job.bytes.data(), bytes);
    const bool flag = compute.downloadBuffer(buffer, &invalid, sizeof(invalid), flagOffset);
    if (!compute.endTransferBatch() || !payload || !flag) {
        return "vfx_matter_download_failed";
    }
    scratch.pending = false;
    return invalid ? "vfx_matter_nonfinite_or_outside_box" : nullptr;
}

inline void capture(const ParticleSimulationSystem* system, const SimulationGridDomainDesc& desc,
                    const SimulationGridDomainState& state, SimulationComputeContext* compute,
                    const SimulationGridDomainComputeBuffers& buffers, bool grainStep) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!matches(system, desc.name)) {
        return;
    }
    auto& job = current;
    job.done = true;
    const auto start = Clock::now();
    try {
        const auto owners = Fluid::inspectMatterDomainOwners(state.particles, desc);
        using Owner = Fluid::MatterTransportOwner;
        // Fluid and MPM share the device advect tail. Validate the actual owner
        // before reading its final positions, never accept mixed or host-only tails.
        const auto expected = job.dem ? Owner::Grain : (job.mpm ? Owner::Mpm : Owner::Fluid);
        const auto count = state.particles.size();
        if (!compute || job.dem != grainStep || !owners.ready || !count ||
            owners.particles[static_cast<size_t>(expected)] != count ||
            (!grainStep && buffers.fluid_particle_capacity < count) ||
            (grainStep && (!buffers.matter_runtime ||
                           buffers.matter_runtime->grain.published_ids.size() != count))) {
            job.error = "vfx_matter_requires_single_matching_gpu_lane";
            return;
        }
        job.push.count = static_cast<uint32_t>(count);
        const auto pos = grainStep ? buffers.matter_runtime->grain.positions :
                                     buffers.fluid_positions;
        const auto vel = grainStep ? buffers.matter_runtime->grain.velocities :
                                     buffers.fluid_velocities;
        if (const auto error = encode(*compute, pos, vel, job)) {
            job.error = error;
        }
    } catch (...) {
        job.error = "vfx_matter_capture_failed";
    }
    job.ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
} // namespace RayTrophiSim::MatterBake
