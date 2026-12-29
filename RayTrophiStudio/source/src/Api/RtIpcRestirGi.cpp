#include "RtIpcRestirGi.h"
#include "RtRestirGiBindings.h"
#include "Api/RtApiResult.h"

#include <optional>
#include <stdexcept>

bool dispatchRestirGiIpc(const std::string& method,
                         const nlohmann::json& params,
                         const RtIpcTemplateEnqueue& enqueue,
                         nlohmann::json& result) {
    using json = nlohmann::json;
    if ((method == "render.restir_gi_stats" ||
         method == "render.set_restir_gi") && !params.is_object()) {
        throw std::invalid_argument("ReSTIR GI parameters must be an object");
    }
    if (method == "render.restir_gi_stats") {
        bool synchronize = true;
        for (auto it = params.begin(); it != params.end(); ++it) {
            if (it.key() != "synchronize" || !it.value().is_boolean()) {
                throw std::invalid_argument("only boolean synchronize is accepted");
            }
        }
        if (params.contains("synchronize")) {
            synchronize = params["synchronize"].get<bool>();
        }
        result = enqueue([synchronize](UIContext&) {
            return restirGiDictionary<json>(synchronize);
        });
        return true;
    }
    if (method == "render.set_restir_gi") {
        std::optional<bool> enabled;
        std::optional<int> temporalMMax;
        std::optional<int> spatialSamples;
        std::optional<bool> visibilityRay;

        for (auto it = params.begin(); it != params.end(); ++it) {
            const auto& key = it.key();
            if (key != "enabled" && key != "temporal_m_max" &&
                key != "spatial_samples" && key != "visibility_ray") {
                throw std::invalid_argument("unknown ReSTIR GI field: " + key);
            }
        }
        if (params.contains("enabled")) {
            if (!params["enabled"].is_boolean()) {
                throw std::invalid_argument("enabled must be a boolean");
            }
            enabled = params["enabled"].get<bool>();
        }
        if (params.contains("temporal_m_max")) {
            const auto& value = params["temporal_m_max"];
            if (!value.is_number_integer() || value.get<double>() < 1 || value.get<double>() > 20) {
                throw std::invalid_argument("temporal_m_max must be an integer in [1, 20]");
            }
            temporalMMax = value.get<int>();
        }
        if (params.contains("spatial_samples")) {
            const auto& value = params["spatial_samples"];
            if (!value.is_number_integer() || value.get<double>() < 0 || value.get<double>() > 3) {
                throw std::invalid_argument("spatial_samples must be an integer in [0, 3]");
            }
            spatialSamples = value.get<int>();
        }
        if (params.contains("visibility_ray")) {
            if (!params["visibility_ray"].is_boolean()) {
                throw std::invalid_argument("visibility_ray must be a boolean");
            }
            visibilityRay = params["visibility_ray"].get<bool>();
        }

        result = enqueue([=](UIContext&) {
            const auto update = rtapi::setRestirGi(enabled, temporalMMax, spatialSamples, visibilityRay);
            if (!update.ok) {
                throw std::invalid_argument(update.error);
            }
            return restirGiDictionary<json>(false);
        });
        return true;
    }
    return false;
}
