#pragma once

#include "Api/RtApiResult.h"
#include "scene_data.h"
#include "ParticleSimulation.h"
#include "Fluid/MatterPhaseGrid.h"
#include "SimulationDomainLanes.h"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace rtapi {

// Read-only Studio capture. Return bounded slabs instead of exposing paths
// or writing a project file on the main thread. The client checks version.
inline Result readVfxGasFrame(SceneData& scene, const nlohmann::json& input,
                              nlohmann::json& output) {
    if (!input.contains("domain") || !input["domain"].is_string() ||
        input["domain"].get_ref<const std::string&>().empty() ||
        input.size() != (input.contains("offset") ? 2u : 1u)) {
        return Result::fail("vfx_gas_requires_domain_and_optional_offset");
    }
    if (input.contains("offset") && (!input["offset"].is_number_integer() ||
        input["offset"] < 0 || input["offset"] > 16777215)) {
        return Result::fail("vfx_gas_invalid_offset");
    }
    const auto offset = input.value("offset", size_t{0});
    auto& system = scene.ensureParticleSimulationSystem();
    const auto& domains = system.gridDomains();
    const auto& states = system.gridDomainStates();
    for (size_t n = 0; n < domains.size(); ++n) {
        if (domains[n].name != input["domain"].get_ref<const std::string&>()) {
            continue;
        }
        if (n >= states.size() || !states[n].valid ||
            !RayTrophiSim::simulationDomainHasGas(states[n])) {
            return Result::fail("vfx_gas_no_live_grid");
        }
        const auto& state = states[n];
        if (state.gas_gpu_active || state.gas_gpu_partial) {
            return Result::fail("vfx_gas_capture_requires_cpu_step");
        }
        const auto& g = RayTrophiSim::Fluid::gasGrid(state);
        if (g.nx < 1 || g.ny < 1 || g.nz < 1 || g.nx > 4096 || g.ny > 4096 ||
            g.nz > 4096 || !std::isfinite(g.voxel_size) || g.voxel_size <= 0.f) {
            return Result::fail("vfx_gas_invalid_dimensions");
        }
        const size_t cells = size_t(g.nx) * g.ny * g.nz;
        if (cells > 16777216 || g.density.size() != cells || g.temperature.size() != cells ||
            g.interaction.size() != cells || g.vel_x.size() != cells + size_t(g.ny) * g.nz ||
            g.vel_y.size() != cells + size_t(g.nx) * g.nz) {
            return Result::fail("vfx_gas_requires_dense_channels_up_to_16M_cells");
        }
        if (offset >= cells) {
            return Result::fail("vfx_gas_invalid_offset");
        }
        const size_t end = (std::min)(cells, offset + 32768);
        std::string data;
        data.reserve((end - offset) * 40);
        for (size_t at = offset; at < end; ++at) {
            const int x = int(at % g.nx);
            const int y = int((at / g.nx) % g.ny);
            const int z = int(at / (size_t(g.nx) * g.ny));
            const float vx = .5f * (g.vel_x[g.velXIndex(x, y, z)] +
                                     g.vel_x[g.velXIndex(x + 1, y, z)]);
            const float vy = .5f * (g.vel_y[g.velYIndex(x, y, z)] +
                                     g.vel_y[g.velYIndex(x, y + 1, z)]);
            for (float value : {g.density[at], g.temperature[at], g.interaction[at], vx, vy}) {
                if (!std::isfinite(value)) {
                    return Result::fail("vfx_gas_nonfinite_channel");
                }
                uint32_t bits = 0;
                static_assert(sizeof(bits) == sizeof(value));
                std::memcpy(&bits, &value, sizeof(bits));
                constexpr char hex[] = "0123456789abcdef";
                for (int byte = 0; byte < 4; ++byte) {
                    data.push_back(hex[(bits >> 4) & 15]);
                    data.push_back(hex[bits & 15]);
                    bits >>= 8;
                }
            }
        }
        output = {{"shape", {g.nz, g.ny, g.nx}}, {"version", state.version},
                  {"origin", {g.origin.x, g.origin.y, g.origin.z}},
                  {"voxel_m", g.voxel_size}, {"offset", offset}, {"next", end},
                  {"f32le_hex", std::move(data)}};
        return Result::success();
    }
    return Result::fail("vfx_gas_domain_not_found");
}
} // namespace rtapi
