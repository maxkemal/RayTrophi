#include "Api/RtApiAuthoringGraph.h"

#include "Fluid/FluidDomainSubstance.h"
#include "MaterialStateField.h"
#include "ProjectManager.h"
#include "Renderer.h"
#include "RtApiInternal.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include "Api/RtApiRender.h"

namespace rtapi {
namespace {

using json = nlohmann::json;
using namespace RayTrophiSim;

float finiteNumber(const json& value) {
    if (!value.is_number()) {
        throw std::invalid_argument("expected a number");
    }
    const auto number = value.get<float>();
    if (!std::isfinite(number)) {
        throw std::invalid_argument("expected a finite number in float range");
    }
    return number;
}

Vec3 parseBounds(const json& value) {
    if (!value.is_array() || value.size() != 3) {
        throw std::invalid_argument("bounds must be arrays of three numbers");
    }
    return Vec3(finiteNumber(value[0]), finiteNumber(value[1]), finiteNumber(value[2]));
}

const char* backendName(SimulationDomainBackend backend) {
    switch (backend) {
    case SimulationDomainBackend::GPU_Vulkan: return "vulkan";
    case SimulationDomainBackend::GPU_Compute: return "gpu";
    case SimulationDomainBackend::CPU_SparseVDB: return "cpu_sparse";
    case SimulationDomainBackend::CPU_Dense: return "cpu";
    }
    return "cpu";
}

bool domainExists(const std::string& name) {
    if (g_ctx->scene.findFluidObjectByName(name)) {
        return true;
    }
    for (const auto& system : g_ctx->scene.particle_systems) {
        if (!system.runtime) {
            continue;
        }
        const auto& domains = system.runtime->gridDomains();
        if (std::any_of(domains.begin(), domains.end(), [&](const auto& domain) {
                return domain.name == name;
            })) {
            return true;
        }
    }
    return false;
}

} // namespace

Result createUnifiedDomain(const json& options, json& output) {
    output = nullptr;
    if (!g_ctx) {
        return notBound();
    }
    if (renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    try {
        if (!options.is_object()) {
            return Result::fail("unified domain options must be an object");
        }
        for (const auto& item : options.items()) {
            const auto& key = item.key();
            if (key != "name" && key != "bounds_min" && key != "bounds_max" &&
                key != "voxel_size" && key != "gas_enabled" && key != "liquid_enabled" &&
                key != "default_substance") {
                return Result::fail("unknown unified domain option: " + key);
            }
        }

        SimulationGridDomainDesc descriptor;
        descriptor.name = options.at("name").get<std::string>();
        if (descriptor.name.empty() || descriptor.name.find('\0') != std::string::npos) {
            return Result::fail("domain name must be nonempty and contain no NUL characters");
        }
        if (domainExists(descriptor.name)) {
            return Result::fail("domain already exists: " + descriptor.name);
        }
        descriptor.bounds_min = parseBounds(options.at("bounds_min"));
        descriptor.bounds_max = parseBounds(options.at("bounds_max"));
        if (options.contains("voxel_size")) {
            descriptor.voxel_size = finiteNumber(options.at("voxel_size"));
        }
        if (descriptor.voxel_size <= 0.001f) {
            return Result::fail("voxel_size must be greater than 0.001");
        }
        const Vec3 extent = descriptor.bounds_max - descriptor.bounds_min;
        for (const float length : {extent.x, extent.y, extent.z}) {
            const double cells = static_cast<double>(length) / descriptor.voxel_size;
            if (!std::isfinite(length) || length <= 0.0f ||
                cells >= (std::numeric_limits<int>::max)() - 1.0) {
                return Result::fail("domain bounds must be ordered and fit the grid index range");
            }
        }

        descriptor.gas_lane_enabled = options.value("gas_enabled", true);
        descriptor.liquid_lane_enabled = options.value("liquid_enabled", true);
        if (!descriptor.gas_lane_enabled && !descriptor.liquid_lane_enabled) {
            return Result::fail("at least one Matter lane must remain enabled");
        }
        descriptor.backend = defaultSimulationDomainBackend();
        const auto substanceName =
            options.value("default_substance", descriptor.fluid_params.default_substance);
        const auto* substance = tryFindSubstance(substanceName);
        if (!substance) {
            return Result::fail("unknown substance: " + substanceName);
        }
        const auto* active = g_ctx->scene.activeParticleSystemObject();
        const auto scale = active && active->runtime
            ? active->runtime->worldThermal().scale() : WorldThermalState{}.scale();
        auto& params = descriptor.fluid_params;
        params.default_substance = substance->name;
        params.liquid_physics_substance = substance->name;
        Fluid::applySubstanceSolverHints(params, *substance);
        std::string error;
        if (!Fluid::resolveGridDomainSubstancePhysics(descriptor, descriptor.voxel_size,
                                                     scale, error)) {
            return Result::fail(error);
        }

        json result = {
            {"name", descriptor.name},
            {"type", "matter"},
            {"gas_enabled", descriptor.gas_lane_enabled},
            {"liquid_enabled", descriptor.liquid_lane_enabled},
            {"default_substance", params.default_substance},
            {"bounds_min", {descriptor.bounds_min.x, descriptor.bounds_min.y,
                            descriptor.bounds_min.z}},
            {"bounds_max", {descriptor.bounds_max.x, descriptor.bounds_max.y,
                            descriptor.bounds_max.z}},
            {"voxel_size", descriptor.voxel_size},
            {"backend", backendName(descriptor.backend)}
        };

        g_ctx->scene.addSimulationGridDomain(descriptor);
        ProjectManager::getInstance().markModified();
        invalidateScriptSimulation();
        g_ctx->renderer.resetCPUAccumulation();
        if (g_ctx->backend_ptr) {
            g_ctx->backend_ptr->resetAccumulation();
        }
        g_ctx->start_render = true;
        output = std::move(result);
        return Result::success();
    } catch (const json::exception& error) {
        return Result::fail("invalid unified domain options: " + std::string(error.what()));
    } catch (const std::invalid_argument& error) {
        return Result::fail("invalid unified domain options: " + std::string(error.what()));
    }
}

} // namespace rtapi
