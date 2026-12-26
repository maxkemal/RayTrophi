#include "RtIpcVolumetricLight.h"
#include "Api/RtApiVolumetricLight.h"
using Json = nlohmann::json;
bool dispatchVolumetricLightIpc(const std::string& method, const Json& params,
                                const RtIpcWorldTimeEnqueue& enqueue, Json& output) {
    // One literal comparison per method: the descriptor generator and the audit read them.
    if (method == "world.light_volume.get") {
        output = enqueue([](UIContext&) -> Json {
            Json out;
            auto r = rtapi::worldLightVolumeGet(out);
            if (!r.ok) return {{"__error", r.error}, {"code", "light_volume_failed"}};
            return out;
        });
        return true;
    }
    if (method == "world.light_volume.set") {
        output = enqueue([params](UIContext&) -> Json {
            Json out;
            auto r = rtapi::worldLightVolumeSet(params, out);
            if (!r.ok) return {{"__error", r.error}, {"code", "light_volume_failed"}};
            return out;
        });
        return true;
    }
    return false;
}
