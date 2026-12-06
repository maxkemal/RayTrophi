#pragma once

#include "json.hpp"

#include <string>

struct SceneData;

namespace RayTrophiSim::Fluid {

struct DomainOutcomeCommitOptions {
    std::string object_name;
    bool replace_existing = true;
    bool retire_domain = true;
    bool clear_particles = true;
    int resolution_multiplier = 0; // 0 = use domain fluid_level_set_params
    int smoothing_iterations = -1; // < 0 = use domain fluid_level_set_params
    bool anisotropy_enabled = true;
    int material_id = -1;          // < 0 = resolve from domain or default material 0
};

// Bake a fluid/matter domain's current live particles into a static flat
// TriangleMesh in `scene.world.objects` (SoA DNA::GeometryDetail) and optionally
// retire the domain (release GPU compute buffers + clear particles + set Dormant).
bool commitDomainOutcome(SceneData& scene,
                         const std::string& domain_name,
                         const DomainOutcomeCommitOptions& opts,
                         nlohmann::json& out,
                         std::string& error);

// Binary warm-start snapshot of a domain's full resumable state: all 35
// FluidParticles SoA columns (including velocity, affine, thermal, and MPM
// sidecars), DEM bond network, and gas grid fields (scalars + MAC velocities).
bool saveDomainSnapshot(SceneData& scene,
                        const std::string& domain_name,
                        const std::string& path,
                        nlohmann::json& out,
                        std::string& error);

bool loadDomainSnapshot(SceneData& scene,
                        const std::string& domain_name,
                        const std::string& path,
                        nlohmann::json& out,
                        std::string& error);

} // namespace RayTrophiSim::Fluid
