#include "Api/SimOutcomeApi.h"

#include "Fluid/DomainOutcome.h"
#include "RtApiInternal.h"
#include "scene_ui.h"

namespace rtapi {
namespace {
bool bound(std::string& error) {
    if (!g_ctx) {
        error = "rtapi is not bound to a UIContext";
        return false;
    }
    return true;
}
} // namespace

bool simDomainCommitOutcome(const nlohmann::json& params, nlohmann::json& out, std::string& error) {
    if (!bound(error)) return false;
    if (!params.is_object() || !params.contains("domain") || !params["domain"].is_string()) {
        error = "sim.domain_commit_outcome requires a string 'domain'";
        return false;
    }

    RayTrophiSim::Fluid::DomainOutcomeCommitOptions opts;
    if (params.contains("object_name")) {
        if (!params["object_name"].is_string()) {
            error = "object_name must be a string";
            return false;
        }
        opts.object_name = params["object_name"].get<std::string>();
    }
    if (params.contains("replace_existing")) {
        if (!params["replace_existing"].is_boolean()) {
            error = "replace_existing must be a boolean";
            return false;
        }
        opts.replace_existing = params["replace_existing"].get<bool>();
    }
    if (params.contains("retire_domain")) {
        if (!params["retire_domain"].is_boolean()) {
            error = "retire_domain must be a boolean";
            return false;
        }
        opts.retire_domain = params["retire_domain"].get<bool>();
    }
    if (params.contains("clear_particles")) {
        if (!params["clear_particles"].is_boolean()) {
            error = "clear_particles must be a boolean";
            return false;
        }
        opts.clear_particles = params["clear_particles"].get<bool>();
    }
    if (params.contains("resolution_multiplier")) {
        if (!params["resolution_multiplier"].is_number_integer()) {
            error = "resolution_multiplier must be an integer";
            return false;
        }
        opts.resolution_multiplier = params["resolution_multiplier"].get<int>();
    }
    if (params.contains("smoothing_iterations")) {
        if (!params["smoothing_iterations"].is_number_integer()) {
            error = "smoothing_iterations must be an integer";
            return false;
        }
        opts.smoothing_iterations = params["smoothing_iterations"].get<int>();
    }
    if (params.contains("anisotropy_enabled")) {
        if (!params["anisotropy_enabled"].is_boolean()) {
            error = "anisotropy_enabled must be a boolean";
            return false;
        }
        opts.anisotropy_enabled = params["anisotropy_enabled"].get<bool>();
    }
    if (params.contains("material_id")) {
        if (!params["material_id"].is_number_integer()) {
            error = "material_id must be an integer";
            return false;
        }
        opts.material_id = params["material_id"].get<int>();
    }

    return RayTrophiSim::Fluid::commitDomainOutcome(
        g_ctx->scene, params["domain"].get<std::string>(), opts, out, error);
}

bool simDomainSnapshot(const std::string& operation,
                       const std::string& domain,
                       const std::string& path,
                       nlohmann::json& out,
                       std::string& error) {
    if (!bound(error)) return false;
    if (operation == "save") {
        return RayTrophiSim::Fluid::saveDomainSnapshot(g_ctx->scene, domain, path, out, error);
    }
    if (operation == "load") {
        return RayTrophiSim::Fluid::loadDomainSnapshot(g_ctx->scene, domain, path, out, error);
    }
    error = "sim.domain_snapshot operation must be 'save' or 'load'";
    return false;
}

} // namespace rtapi
