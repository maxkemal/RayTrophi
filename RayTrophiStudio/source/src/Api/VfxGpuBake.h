#pragma once

#include "Api/RtApiResult.h"
#include "ParticleSimulation.h"
#include "SimulationDomainLanes.h"
#include "scene_data.h"
#include "json.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace rtapi::vfxbake {
using namespace RayTrophiSim;
using Json = nlohmann::json;

// Addresses stay inside this call. Use pairs of words to avoid trailing uint64_t padding.
struct GasPush {
    uint32_t addresses[6];
    uint32_t nx, ny, nz, tile;
    float density, heat, emission;
};
static_assert(sizeof(GasPush) == 52);

struct Scratch {
    SimulationComputeContext& compute;
    ComputeBufferHandle rgba{};
    ComputeBufferHandle blocks{};
    bool pending = false;

    ~Scratch() {
        if (pending) {
            compute.synchronize();
        }
        if (blocks.valid()) {
            compute.destroyBuffer(blocks);
        }
        if (rgba.valid()) {
            compute.destroyBuffer(rgba);
        }
    }
};

inline Result encode(SimulationComputeContext& compute, const GasPush& push, bool bc7,
                     std::vector<uint8_t>& bytes) {
    const uint32_t edge = 2 * push.tile;
    const size_t rgbaBytes = size_t(edge) * edge * 8;
    bytes.resize(bc7 ? rgbaBytes / 4 : rgbaBytes);
    const auto usage = ComputeBufferUsage::Storage | ComputeBufferUsage::ReadWrite |
                       ComputeBufferUsage::Download | ComputeBufferUsage::Upload;
    Scratch scratch{compute};
    scratch.rgba = compute.createBuffer({"VfxGasTiles", rgbaBytes + 4, usage});
    if (bc7) {
        scratch.blocks = compute.createBuffer({"VfxGasBC7", bytes.size(), usage});
    }
    if (!scratch.rgba.valid() || (bc7 && !scratch.blocks.valid())) {
        return Result::fail("vfx_bake_allocation_failed");
    }

    // The only upload is a validation flag after the packed image.
    uint32_t invalid = 0;
    scratch.pending = true;
    compute.beginTransferBatch();
    const bool cleared = compute.uploadBuffer(scratch.rgba, &invalid, sizeof(invalid), rgbaBytes);
    if (!compute.endTransferBatch() || !cleared) {
        return Result::fail("vfx_bake_clear_failed");
    }
    const ComputeBufferHandle bindings[] = {scratch.rgba, scratch.blocks};
    ComputeDispatch bake{};
    bake.kernel = "sim_vfx_gas_bake";
    bake.buffers = bindings;
    bake.buffer_count = 1;
    bake.constants = &push;
    bake.constants_size = sizeof(push);
    bake.groups.groups_x = (push.tile + 31) / 32;
    bake.groups.groups_y = 8;
    if (!compute.dispatch(bake)) {
        return Result::fail("vfx_bake_gas_dispatch_failed");
    }
    if (bc7) {
        // The Vulkan registry inserts a compute write -> read barrier after dispatch.
        ComputeDispatch compress{};
        compress.kernel = "sim_vfx_bc7";
        compress.buffers = bindings;
        compress.buffer_count = 2;
        compress.constants = &edge;
        compress.constants_size = sizeof(edge);
        const uint32_t blocks = 2 * (edge / 4) * (edge / 4);
        compress.groups.groups_x = (blocks + 63) / 64;
        if (!compute.dispatch(compress)) {
            return Result::fail("vfx_bake_bc7_dispatch_failed");
        }
    }

    compute.beginTransferBatch();
    const bool copied = compute.downloadBuffer(bc7 ? scratch.blocks : scratch.rgba,
                                               bytes.data(), bytes.size());
    const bool checked = compute.downloadBuffer(scratch.rgba, &invalid, sizeof(invalid), rgbaBytes);
    if (!compute.endTransferBatch() || !copied || !checked) {
        return Result::fail("vfx_bake_readback_failed");
    }
    scratch.pending = false;
    if (invalid) {
        return Result::fail("vfx_bake_nonfinite_sample");
    }
    return Result::success();
}

inline uint32_t payloadCrc(const std::vector<uint8_t>& data) {
    static const auto table = [] {
        std::array<uint32_t, 256> entries{};
        for (uint32_t i = 0; i < entries.size(); ++i) {
            uint32_t x = i;
            for (int b = 0; b < 8; ++b) {
                x = (x >> 1) ^ ((x & 1) ? 0xedb88320u : 0u);
            }
            entries[i] = x;
        }
        return entries;
    }();
    uint32_t crc = 0xffffffffu;
    for (const auto byte : data) {
        crc = table[(crc ^ byte) & 255u] ^ (crc >> 8);
    }
    return ~crc;
}

inline Result command(SceneData& scene, const Json& input, Json& output) {
    if (input.size() != 6 || !input.contains("domain") || !input["domain"].is_string() ||
        input["domain"].get_ref<const std::string&>().empty() || !input.contains("tile") ||
        !input["tile"].is_number_integer() || input["tile"] < 64 || input["tile"] > 128 ||
        input["tile"].get<uint32_t>() % 4 || !input.contains("format") ||
        (input["format"] != "bc7" && input["format"] != "rgba8")) {
        return Result::fail("vfx_bake_expected_domain_tile_format_and_three_scales");
    }
    for (const char* key : {"density_scale", "heat_scale", "emission_scale"}) {
        if (!input.contains(key) || !input[key].is_number() ||
            !std::isfinite(input[key].get<float>()) || input[key].get<float>() <= 0.f) {
            return Result::fail("vfx_bake_invalid_scale");
        }
    }
    auto& compute = scene.simulation_world.compute();
    if (compute.backendType() != ComputeBackendType::VulkanCompute ||
        !compute.supportsDispatch()) {
        return Result::fail("vfx_bake_requires_vulkan");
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
    if (index >= states.size() || !states[index].valid ||
        !simulationDomainHasGas(states[index]) || states[index].matter_liquid_active ||
        !(states[index].gas_gpu_active || states[index].gas_gpu_partial)) {
        return Result::fail("vfx_solver_requires_gpu_gas_step");
    }
    const auto view = system->gasGpuFieldView(index, compute);
    if (!view.valid() || !view.temperature_address || !view.flame_address ||
        view.resolution_x > 4096 || view.resolution_y > 4096 || view.resolution_z > 4096 ||
        uint64_t(view.resolution_x) * view.resolution_y * view.resolution_z > 0xffffffffu ||
        !std::isfinite(view.voxel_size) || view.voxel_size <= 0 ||
        !std::isfinite(view.origin.x) || !std::isfinite(view.origin.y) ||
        !std::isfinite(view.origin.z)) {
        return Result::fail("vfx_bake_unavailable_gpu_fields");
    }
    GasPush push{};
    const uint64_t addresses[] = {view.density_address, view.temperature_address,
                                  view.flame_address};
    std::memcpy(push.addresses, addresses, sizeof(addresses));
    push.nx = view.resolution_x;
    push.ny = view.resolution_y;
    push.nz = view.resolution_z;
    push.tile = input["tile"].get<uint32_t>();
    push.density = input["density_scale"].get<float>();
    push.heat = input["heat_scale"].get<float>();
    push.emission = input["emission_scale"].get<float>();
    const bool bc7 = input["format"] == "bc7";
    std::vector<uint8_t> bytes;
    const auto start = std::chrono::steady_clock::now();
    const auto result = encode(compute, push, bc7, bytes);
    if (!result.ok) {
        return result;
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    std::string hex;
    hex.reserve(bytes.size() * 2);
    constexpr char digits[] = "0123456789abcdef";
    for (auto byte : bytes) {
        hex.push_back(digits[byte >> 4]);
        hex.push_back(digits[byte & 15]);
    }
    output = {{"domain", domains[index].name}, {"tile", push.tile}, {"format", input["format"]},
              {"shape", {push.nz, push.ny, push.nx}}, {"voxel_m", view.voxel_size},
              {"origin", {view.origin.x, view.origin.y, view.origin.z}}, {"version", view.version},
              {"source", states[index].gas_gpu_partial ? "gpu_gas_partial" : "gpu_gas"},
              {"bytes", bytes.size()}, {"crc32", payloadCrc(bytes)},
              {"dispatch_readback_ms", std::chrono::duration<double, std::milli>(elapsed).count()},
              {"payload_hex", std::move(hex)}};
    return Result::success();
}
} // namespace rtapi::vfxbake
