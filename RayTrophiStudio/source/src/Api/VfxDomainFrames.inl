// Included in the Studio game.effects translation unit.
#include "../Physics/Fluid/MatterOwnerList.h"
#include "Utils/Sha256.h"
#include "Game/VfxAsset.h"

namespace rtapi::domainfx {
using namespace RayTrophiSim;
using Json = nlohmann::json;
namespace Fx = Game::TransientVfx;
namespace fs = std::filesystem;

struct Track {
    const char* kind;
    uint32_t code, edge, format;
    std::vector<uint8_t> data;

    size_t stride() const {
        return size_t(edge) * edge * 8;
    }

    void append(int frame, const std::vector<uint8_t>& bytes) {
        if (bytes.size() != stride()) {
            throw std::runtime_error("vfx_capture_frame_size");
        }
        data.resize(frame * stride(), 0);
        data.insert(data.end(), bytes.begin(), bytes.end());
    }
};

struct Capture {
    ParticleSimulationSystem runtime;
    std::weak_ptr<ParticleSimulationSystem> source;
    ISimulationComputeBackend* backend = nullptr;
    std::string domain, project, name;
    int frames = 32, frame = 0;
    float dt = 1.f / 30.f;
    bool loop = false, gas = false, matter = false;
    Vec3 center{};
    float half = 0, radius = 0;
    Track volume{"fire", 0, 128, 0};
    Track water{"liquid", 8, 128, 3};
    Track grains{"dem", 9, 256, 2};
    uint64_t version = 0;

    void sampleGas(SimulationComputeContext& compute) {
        const auto view = runtime.gasGpuFieldView(0, compute);
        if (!view.valid() || !view.temperature_address || !view.flame_address ||
            (frame && view.version <= version) || view.resolution_x > 4096 ||
            view.resolution_y > 4096 || view.resolution_z > 4096 ||
            uint64_t(view.resolution_x) * view.resolution_y * view.resolution_z > UINT32_MAX) {
            throw std::runtime_error("Use a fixed Vulkan gas grid with active gas fields.");
        }
        version = view.version;
        const Vec3 extent = Vec3(float(view.resolution_x), float(view.resolution_y),
                                 float(view.resolution_z)) * (.5f * view.voxel_size);
        const auto origin = view.origin + extent;
        const float size = (std::max)({extent.x, extent.y, extent.z});
        if (frame && ((origin - center).length() > 1e-5f || std::abs(size - half) > 1e-5f)) {
            throw std::runtime_error("vfx_capture_use_fixed_domain_bounds");
        }
        center = origin;
        half = size;
        vfxbake::GasPush push{};
        const uint64_t addresses[] = {view.density_address, view.temperature_address,
                                      view.flame_address};
        std::memcpy(push.addresses, addresses, sizeof(addresses));
        push.nx = view.resolution_x;
        push.ny = view.resolution_y;
        push.nz = view.resolution_z;
        push.tile = volume.edge / 2;
        push.density = push.heat = push.emission = 1.f;
        std::vector<uint8_t> bytes;
        const auto result = vfxbake::encode(compute, push, false, bytes);
        if (!result.ok) {
            throw std::runtime_error(result.error);
        }
        volume.append(frame, bytes);
    }

    void pack(SimulationComputeContext& compute, Track& track,
              const std::vector<float>& positions, const std::vector<float>& velocities) {
        if (positions.empty()) {
            return;
        }
        const auto usage = ComputeBufferUsage::Storage | ComputeBufferUsage::Upload;
        const auto bytes = positions.size() * sizeof(float);
        MatterBake::Scratch pos{compute, compute.createBuffer({"VfxLocalPos", bytes, usage})};
        MatterBake::Scratch vel{compute, compute.createBuffer({"VfxLocalVel", bytes, usage})};
        if (!pos.handle.valid() || !vel.handle.valid() ||
            !compute.uploadBuffer(pos.handle, positions.data(), bytes) ||
            !compute.uploadBuffer(vel.handle, velocities.data(), bytes)) {
            throw std::runtime_error("vfx_capture_upload_failed");
        }
        MatterBake::Request request;
        request.push = {{center.x, center.y, center.z}, half, radius, dt, 1.f,
                        uint32_t(positions.size() / 3), track.edge,
                        track.format == 3 ? 1u : 0u};
        if (auto error = MatterBake::encode(compute, pos.handle, vel.handle, request)) {
            throw std::runtime_error(error);
        }
        pos.pending = vel.pending = false;
        track.append(frame, request.bytes);
    }

    void sampleMatter(SimulationComputeContext& compute) {
        if (!runtime.syncDomainParticlesToHost(0, &compute)) {
            throw std::runtime_error("vfx_capture_particle_readback_failed");
        }
        const auto& particles = runtime.gridDomainStates().front().particles;
        using Owner = Fluid::MatterTransportOwner;
        std::vector<Owner> owners;
        const auto summary = Fluid::listMatterOwners(particles, runtime.gridDomains().front(),
                                                     owners);
        if (!summary.ready || summary.particles[size_t(Owner::Mpm)] ||
            summary.particles[size_t(Owner::Obstacle)]) {
            throw std::runtime_error("Remove MPM or static particles before recording.");
        }
        for (auto lane : {Owner::Fluid, Owner::Grain}) {
            auto& track = lane == Owner::Fluid ? water : grains;
            const auto count = summary.particles[size_t(lane)];
            if (count > (lane == Owner::Fluid ? 2000000u : track.edge * track.edge / 2)) {
                throw std::runtime_error("vfx_capture_reduce_particle_count");
            }
            std::vector<float> pos, vel;
            pos.reserve(count * 3);
            vel.reserve(count * 3);
            for (size_t i = 0; i < owners.size(); ++i) {
                if (owners[i] == lane) {
                    const auto& p = particles.position[i];
                    const auto& v = particles.velocity[i];
                    pos.insert(pos.end(), {p.x, p.y, p.z});
                    vel.insert(vel.end(), {v.x, v.y, v.z});
                }
            }
            pack(compute, track, pos, vel);
        }
    }

    void advance(SceneData& scene) {
        auto& world = scene.simulation_world;
        auto& compute = world.compute();
        auto context = world.makeContext(dt, 0, 1);
        context.dt = context.fixed_dt = dt;
        context.mode = SimulationMode::Realtime;
        context.frame = context.timeline_frame = frame;
        context.time_seconds = frame * dt;
        context.compute = &compute;
        compute.beginFrame(frame);
        try {
            runtime.step(context);
        } catch (...) {
            compute.endFrame();
            throw;
        }
        compute.endFrame();
        const auto& state = runtime.gridDomainStates().at(0);
        if (!state.valid) {
            throw std::runtime_error("vfx_capture_invalid_domain");
        }
        if (state.fluid_stats.mixed_step_held) {
            throw std::runtime_error(state.fluid_stats.gpu_status);
        }
        if (!state.gas_inventory_error.empty()) {
            throw std::runtime_error(state.gas_inventory_error);
        }
        if (!gas && state.logical_bounds_valid) {
            const auto span = state.logical_bounds_max - state.logical_bounds_min;
            const float size = .5f * (std::max)({span.x, span.y, span.z});
            const auto origin = (state.logical_bounds_max + state.logical_bounds_min) * .5f;
            if (frame && ((origin - center).length() > 1e-5f || std::abs(size - half) > 1e-5f)) {
                throw std::runtime_error("Use fixed bounds for recording.");
            }
            center = origin;
            half = size;
        }
        if (gas) {
            sampleGas(compute);
        }
        if (!(half >= .05f && half <= 50.f && radius > 0.f && radius <= half * .25f)) {
            throw std::runtime_error("Check domain size and voxel spacing.");
        }
        if (matter) {
            sampleMatter(compute);
        }
        ++frame;
    }
};
} // namespace rtapi::domainfx
