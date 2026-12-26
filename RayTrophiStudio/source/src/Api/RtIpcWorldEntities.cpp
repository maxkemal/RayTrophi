#include "RtIpcWorldEntities.h"

#include "Api/RtApiWorldEntities.h"

#include <utility>

using json = nlohmann::json;

bool dispatchWorldEntitiesIpc(const std::string& method, const json& params,
                              const RtIpcWorldEntitiesEnqueue& enqueue, json& output) {
    using Call = rtapi::Result (*)(const json&, json&);
    Call call = nullptr;
    if (method == "world.spawn") call = rtapi::worldSpawn;
    else if (method == "world.despawn") call = rtapi::worldDespawn;
    else if (method == "world.record_change") call = rtapi::worldRecordChange;
    else if (method == "world.plants") call = rtapi::worldPlants;
    else if (method == "world.changes") call = rtapi::worldChanges;
    else if (method == "world.spawned") call = [](const json&, json& out) { return rtapi::worldSpawned(out); };
    else return false;

    json request = params.is_null() ? json::object() : params;
    output = enqueue([call, request = std::move(request)](UIContext&) {
        json out;
        const rtapi::Result r = call(request, out);
        if (r.ok) return out;
        if (!out.is_object()) out = json::object();
        if (!out.contains("code")) out["code"] = "world_failed";
        out["__error"] = r.error;
        return out;
    });
    return true;
}
