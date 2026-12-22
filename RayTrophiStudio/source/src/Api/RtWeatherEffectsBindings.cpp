#include "RtWeatherEffectsBindings.h"
#include "../Atmosphere/StudioAtmosphere.h"
#include "Api/RtApiWeatherEffects.h"
#include "RtIpcMethodRegistry.h"

#include <stdexcept>

namespace rt_weather_effects {
void requireWeatherResult(const rtapi::Result& result) {
    if (!result.ok) {
        throw std::runtime_error(result.error);
    }
}
}
using rt_weather_effects::requireWeatherResult;

namespace {


const MethodParam weatherPatch[] = {
    {"patch", "object", true, "Weather effect fields; wind is climate-owned", nullptr, nullptr}
};
const MethodDescriptor weatherGet = {
    "world.get_weather_effects", "world", "Read the manual surface cover (wet/snow/dust)",
    "Surface cover only: type 1 = wet, 2 = snow, 3 = dust. Falling precipitation (shafts and near-camera drops) is the atmosphere's: world.get_clouds precipitation, measured with world.sample_clouds mode near_precip. Wind values are read-only (climate).",
    "read", "Read", false, "object", "weather|rain|snow|dust", "world.set_weather_effects",
    nullptr, nullptr, nullptr, nullptr, nullptr, 0, true
};
const MethodDescriptor weatherSet = {
    "world.set_weather_effects", "world", "Patch the manual surface cover (wet/snow/dust)",
    "Rejects malformed or out-of-range values atomically; wind reads climate.",
    "write", "SceneWrite", false, "object", "weather|rain|snow|dust", "world.get_weather_effects",
    nullptr, nullptr, "world.get_weather_effects", "accumulation",
    weatherPatch, 1, true
};
const MethodRegistration registerWeatherGet(weatherGet);
const MethodRegistration registerWeatherSet(weatherSet);
#ifndef RT_PLAYER
const MethodParam atmosphereParams[] = {
    {"operation", "string", true, "Studio atmosphere action", nullptr, nullptr},
    {"config", "object", false, "Validated settings for the selected action", nullptr, nullptr}
};
const MethodDescriptor studioAtmosphere = {
    "world.atmosphere", "world", "Control the Studio atmosphere using Player settings",
    "Use status, apply, preset, preview, season (day 1-365), startup, undo, reset, "
    "lens_*, profile_* or field_*. "
    "Preview and startup accept enabled. Save changes with the normal project workflow.",
    "write", "SceneWrite", false, "object", "weather|rain|snow|wind|climate", "world.get_clouds",
    nullptr, nullptr, nullptr, nullptr, atmosphereParams, 2, true
};
const MethodRegistration registerStudioAtmosphere(studioAtmosphere);
#endif
} // namespace



bool dispatchWeatherEffectsIpc(const std::string& method, const nlohmann::json& params,
                              const RtIpcTemplateEnqueue& enqueue, nlohmann::json& result) {
#ifndef RT_PLAYER
    if (method == "world.atmosphere") {
        if (!params.is_object() || !params.contains("operation") ||
            !params.at("operation").is_string() ||
            (params.contains("config") && !params.at("config").is_object()) ||
            params.size() != (params.contains("config") ? 2u : 1u)) {
            throw std::invalid_argument("Expected operation and optional config object");
        }
        result = enqueue([params](UIContext&) {
            nlohmann::json out;
            requireWeatherResult(rtapi::studioAtmosphere(
                params.at("operation").get<std::string>(),
                params.value("config", nlohmann::json::object()), out));
            return out;
        });
        return true;
    }
#endif
    if (method == "world.get_weather_effects") {
        result = enqueue([](UIContext&) {
            std::string out;
            requireWeatherResult(rtapi::getWeatherEffectsJson(out));
            return nlohmann::json::parse(out);
        });
        return true;
    }
    if (method == "world.set_weather_effects") {
        if (!params.is_object() || params.size() != 1 || !params.contains("patch") ||
            !params["patch"].is_object()) {
            throw std::invalid_argument("requires one object parameter: patch");
        }
        const std::string patch = params["patch"].dump();
        result = enqueue([patch](UIContext&) {
            requireWeatherResult(rtapi::setWeatherEffectsJson(patch));
            std::string out;
            requireWeatherResult(rtapi::getWeatherEffectsJson(out));
            return nlohmann::json::parse(out);
        });
        return true;
    }
    return false;
}
