#include "RtIpcWorldNight.h"
#include "Api/RtApiWorldNight.h"
using Json = nlohmann::json;
bool dispatchWorldNightIpc(const std::string& method, const Json& params,
                           const RtIpcWorldTimeEnqueue& enqueue, Json& output) {
    // One literal comparison per method: the descriptor generator and the audit read them.
    if (method == "world.night.get") {
        output = enqueue([params](UIContext&) -> Json {
            if (!params.is_null() && (!params.is_object() || !params.empty()))
                return {{"__error", params.is_object() ? params.begin().key() + ": unknown field" : "params: expected object"}};
            Json out;
            auto r = rtapi::worldNightGet(out);
            if (!r.ok) return {{"__error", r.error}, {"code", "world_night_failed"}};
            return out;
        });
        return true;
    }
    if (method == "world.night.set") {
        output = enqueue([params](UIContext&) -> Json {
            Json out;
            auto r = rtapi::worldNightSet(params, out);
            if (!r.ok) return {{"__error", r.error}, {"code", "world_night_failed"}};
            return out;
        });
        return true;
    }
    return false;
}
