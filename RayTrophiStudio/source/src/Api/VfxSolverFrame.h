#pragma once

#include "Api/RtApiResult.h"
#include "Fluid/MatterSubstanceState.h"
#include "ParticleSimulation.h"
#include "SimulationDomainLanes.h"
#include "scene_data.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace rtapi::vfxsolver {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

// One immutable Studio frame. Never retain a pointer to a live scene or a GPU buffer.
// Requests arrive through the same main-thread service as game.effects preview.
struct Frame {
    uint64_t id = 0;
    Clock::time_point touched;
    std::vector<float> density;
    std::vector<float> temperature;
    std::vector<float> particles;

    size_t count() const {
        return particles.empty() ? density.size() : particles.size() / 6;
    }
};

inline Result capture(SceneData& scene, const Json& input, Frame& frame, Json& output) {
    if (input.size() != 2 || !input.contains("domain") || !input["domain"].is_string() ||
        input["domain"].get_ref<const std::string&>().empty() || !input.contains("lane") ||
        !input["lane"].is_string()) {
        return Result::fail("vfx_solver_requires_domain_and_lane");
    }
    const auto& lane = input["lane"].get_ref<const std::string&>();
    if (lane != "gas" && lane != "liquid" && lane != "dem") {
        return Result::fail("vfx_solver_invalid_lane");
    }
    const auto system = scene.getParticleSimulationSystem();
    if (!system) {
        return Result::fail("vfx_solver_no_active_system");
    }
    const auto& domains = system->gridDomains();
    const auto& states = system->gridDomainStates();
    size_t index = domains.size();
    for (size_t i = 0; i < domains.size(); ++i) {
        if (domains[i].name == input["domain"].get_ref<const std::string&>()) {
            if (index != domains.size()) {
                return Result::fail("vfx_solver_ambiguous_domain");
            }
            index = i;
        }
    }
    if (index == domains.size()) {
        return Result::fail("vfx_solver_domain_not_found");
    }
    if (index >= states.size() || !states[index].valid) {
        return Result::fail("vfx_solver_no_live_state");
    }
    const auto& state = states[index];
    auto& compute = scene.simulation_world.compute();
    output = {{"domain", domains[index].name}, {"lane", lane}, {"version", state.version}};
    if (lane == "gas") {
        if (!RayTrophiSim::simulationDomainHasGas(state) ||
            !(state.gas_gpu_active || state.gas_gpu_partial)) {
            return Result::fail("vfx_solver_requires_gpu_gas_step");
        }
        const int x = state.resolution_x;
        const int y = state.resolution_y;
        const int z = state.resolution_z;
        const auto& origin = state.grid.origin;
        if (x < 1 || y < 1 || z < 1 || x > 4096 || y > 4096 || z > 4096 ||
            uint64_t(x) * y * z > 16777216 || !std::isfinite(state.voxel_size) ||
            state.voxel_size <= 0 || !std::isfinite(origin.x) || !std::isfinite(origin.y) ||
            !std::isfinite(origin.z) || state.matter_liquid_active) {
            return Result::fail("vfx_solver_invalid_gas_grid");
        }
        const size_t cells = size_t(x) * y * z;
        if (!system->downloadGasDenseFields(index, compute, frame.density, frame.temperature) ||
            frame.density.size() != cells || frame.temperature.size() != cells) {
            return Result::fail("vfx_solver_gpu_gas_fields_unavailable");
        }
        output["shape"] = {z, y, x};
        output["origin"] = {origin.x, origin.y, origin.z};
        output["voxel_m"] = state.voxel_size;
        output["channels"] = {"density", "temperature"};
        output["source"] = state.gas_gpu_partial ? "gpu_gas_partial" : "gpu_gas";
    } else {
        if (!RayTrophiSim::simulationDomainHasLiquid(state)) {
            return Result::fail("vfx_solver_no_particle_lane");
        }
        const auto& p = state.particles;
        const size_t count = p.size();
        if (count == 0 || count > 2000000) {
            return Result::fail("vfx_solver_requires_1_to_2M_particles");
        }
        const bool device = system->isDomainDeviceResident(index);
        // This explicit export can transfer ownership back to Host for the next step.
        if (device && !system->syncDomainParticlesToHost(index, &compute)) {
            return Result::fail("vfx_solver_particle_readback_failed");
        }
        if (p.size() != count || p.velocity.size() != count) {
            return Result::fail("vfx_solver_invalid_particle_channels");
        }
        using Owner = RayTrophiSim::Fluid::MatterTransportOwner;
        const auto owners = RayTrophiSim::Fluid::inspectMatterDomainOwners(p, domains[index]);
        const Owner expected = lane == "dem" ? Owner::Grain : Owner::Fluid;
        if (!owners.ready || owners.particles[static_cast<size_t>(expected)] != count) {
            return Result::fail("vfx_solver_requires_single_matching_particle_owner");
        }
        frame.particles.reserve(count * 6);
        for (size_t i = 0; i < count; ++i) {
            const auto& pos = p.position[i];
            const auto& vel = p.velocity[i];
            frame.particles.insert(frame.particles.end(),
                                   {pos.x, pos.y, pos.z, vel.x, vel.y, vel.z});
        }
        output["channels"] = {"x", "y", "z", "vx", "vy", "vz"};
        output["source"] = device ? "device_particles" : "host_particles";
    }
    output["count"] = frame.count();
    return Result::success();
}

inline Result read(const Frame& frame, const Json& input, Json& output) {
    if (input.size() != 2 || !input.contains("offset") ||
        !input["offset"].is_number_integer() || input["offset"] < 0 ||
        input["offset"] >= frame.count()) {
        return Result::fail("vfx_solver_invalid_offset");
    }
    const auto offset = input["offset"].get<size_t>();
    const size_t end = (std::min)(frame.count(), offset + 16384);
    std::string hex;
    hex.reserve((end - offset) * (frame.particles.empty() ? 16 : 48));
    const auto append = [&](float value) {
        if (!std::isfinite(value)) {
            return false;
        }
        uint32_t bits;
        static_assert(sizeof(bits) == sizeof(value));
        std::memcpy(&bits, &value, sizeof(bits));
        constexpr char digits[] = "0123456789abcdef";
        for (int i = 0; i < 4; ++i) {
            hex.push_back(digits[(bits >> 4) & 15]);
            hex.push_back(digits[bits & 15]);
            bits >>= 8;
        }
        return true;
    };
    for (size_t at = offset; at < end; ++at) {
        if (frame.particles.empty()) {
            if (!append(frame.density[at]) || !append(frame.temperature[at])) {
                return Result::fail("vfx_solver_nonfinite_channel");
            }
        } else {
            for (size_t c = 0; c < 6; ++c) {
                if (!append(frame.particles[at * 6 + c])) {
                    return Result::fail("vfx_solver_nonfinite_channel");
                }
            }
        }
    }
    output = {{"snapshot", frame.id}, {"offset", offset}, {"next", end},
              {"f32le_hex", std::move(hex)}};
    return Result::success();
}

inline Result command(SceneData& scene, const std::string& op, const Json& input, Json& output) {
    static std::mutex mutex;
    static Frame active;
    static uint64_t serial = 0;
    const std::lock_guard<std::mutex> lock(mutex);
    if (active.id && Clock::now() - active.touched > std::chrono::minutes(2)) {
        active = Frame{};
    }
    if (op == "solver_capture") {
        if (active.id) {
            return Result::fail("vfx_solver_snapshot_busy");
        }
        Frame next;
        const auto result = capture(scene, input, next, output);
        if (!result.ok) {
            return result;
        }
        next.id = ++serial;
        next.touched = Clock::now();
        output["snapshot"] = next.id;
        active = std::move(next);
        return Result::success();
    }
    if (!active.id || !input.contains("snapshot") || !input["snapshot"].is_number_integer() ||
        input["snapshot"] != active.id) {
        return Result::fail("vfx_solver_invalid_snapshot");
    }
    if (op == "solver_read") {
        const auto result = read(active, input, output);
        if (result.ok) {
            active.touched = Clock::now();
        }
        return result;
    }
    if (op != "solver_release" || input.size() != 1) {
        return Result::fail("vfx_solver_release_requires_snapshot");
    }
    active = Frame{};
    output = {{"released", true}};
    return Result::success();
}
} // namespace rtapi::vfxsolver
