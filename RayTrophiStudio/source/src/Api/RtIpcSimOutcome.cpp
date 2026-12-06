#include "RtSimOutcome.h"

using json = nlohmann::json;

bool dispatchSimOutcomeIpc(const std::string& method,
                           const json& params,
                           const RtIpcTemplateEnqueue& enqueue,
                           json& result) {
    if (method == "sim.domain_commit_outcome") {
        json request = json::object();
        for (const char* key : {"domain", "object_name", "replace_existing", "retire_domain",
                                "clear_particles", "resolution_multiplier",
                                "smoothing_iterations", "anisotropy_enabled", "material_id"}) {
            if (params.contains(key)) request[key] = params[key];
        }
        result = enqueue([request](UIContext&) {
            json out;
            std::string error;
            return rtapi::simDomainCommitOutcome(request, out, error)
                ? out
                : json{{"__error", error}};
        });
        return true;
    }
    if (method == "sim.domain_snapshot") {
        std::string op;
        std::string domain;
        std::string path;
        if (params.contains("operation") && params["operation"].is_string()) {
            op = params["operation"].get<std::string>();
        }
        if (params.contains("domain") && params["domain"].is_string()) {
            domain = params["domain"].get<std::string>();
        }
        if (params.contains("path") && params["path"].is_string()) {
            path = params["path"].get<std::string>();
        }
        result = enqueue([op, domain, path](UIContext&) {
            json out;
            std::string error;
            return rtapi::simDomainSnapshot(op, domain, path, out, error)
                ? out
                : json{{"__error", error}};
        });
        return true;
    }
    return false;
}
