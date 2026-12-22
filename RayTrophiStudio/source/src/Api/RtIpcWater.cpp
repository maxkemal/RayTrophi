#include "RtIpcWater.h"

#include "Api/RtApiWater.h"

namespace {

using json = nlohmann::json;

json reply(const rtapi::Result& result, const json& value) {
    if (result.ok) {
        return value;
    }
    json failed = {
        {"__error", result.error},
        {"code", value.is_object() && value.contains("code")
            ? value["code"].get<std::string>()
            : std::string("water_failed")}
    };
    if (value.is_object() && value.contains("field")) {
        failed["field"] = value["field"];
    }
    return failed;
}

bool readVec3(const json& params, const char* key, Vec3& out) {
    if (!params.contains(key)) {
        return false;
    }
    const json& val = params[key];
    if (!val.is_array() || val.size() != 3 ||
        !val[0].is_number() || !val[1].is_number() || !val[2].is_number()) {
        return false;
    }
    out = Vec3(val[0].get<float>(), val[1].get<float>(), val[2].get<float>());
    return true;
}

} // namespace

bool dispatchWaterIpc(const std::string& method,
                      const json& params,
                      const RtIpcWaterEnqueue& enqueue,
                      json& output) {
    if (method == "water.status") {
        output = enqueue([](UIContext&) {
            json out;
            return reply(rtapi::waterStatus(out), out);
        });
        return true;
    }
    if (method == "water.list") {
        output = enqueue([](UIContext&) {
            json out;
            return reply(rtapi::waterList(out), out);
        });
        return true;
    }
    if (method == "water.get") {
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterGet(params, out), out);
        });
        return true;
    }
    if (method == "water.create") {
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterCreate(params, out), out);
        });
        return true;
    }
    if (method == "water.update") {
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterUpdate(params, out), out);
        });
        return true;
    }
    if (method == "water.remove") {
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterRemove(params, out), out);
        });
        return true;
    }
    if (method == "water.set_preset") {
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterSetPreset(params, out), out);
        });
        return true;
    }
    if (method == "water.set_cascade") {
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterSetCascade(params, out), out);
        });
        return true;
    }
    if (method == "water.set_time") {
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterSetTime(params, out), out);
        });
        return true;
    }
    if (method == "water.query") {
        Vec3 pos(0.0f);
        if (!readVec3(params, "position", pos)) {
            output = {
                {"__error", "position: expected [x, y, z]"},
                {"code", "invalid_parameter"},
                {"field", "position"}
            };
            return true;
        }
        const uint64_t layoutVer = params.contains("expected_layout_version") &&
                params["expected_layout_version"].is_number_unsigned()
            ? params["expected_layout_version"].get<uint64_t>()
            : 0;
        const bool includeWaves = params.value("include_waves", true);
        const bool respectClip = params.value("respect_clip_volumes", true);
        output = enqueue([pos, layoutVer, includeWaves, respectClip](UIContext&) {
            json out;
            return reply(rtapi::waterQuery(pos, layoutVer, includeWaves, respectClip, out), out);
        });
        return true;
    }
    if (method == "water.query_batch") {
        // Parsed and validated by the API; one wave-set snapshot for all points.
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterQueryBatch(params, out), out);
        });
        return true;
    }
    if (method == "water.cascade_info") {
        Vec3 camPos(0.0f);
        if (params.contains("camera_position") && !readVec3(params, "camera_position", camPos)) {
            output = {
                {"__error", "camera_position: expected [x, y, z]"},
                {"code", "invalid_parameter"},
                {"field", "camera_position"}
            };
            return true;
        }
        output = enqueue([camPos](UIContext&) {
            json out;
            return reply(rtapi::waterCascadeInfo(camPos, out), out);
        });
        return true;
    }
    if (method == "water.add_wake") {
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterAddWake(params, out), out);
        });
        return true;
    }
    if (method == "water.dynamic_status") {
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterDynamicStatus(params, out), out);
        });
        return true;
    }
    if (method == "water.wave_probe") {
        // Runs on the main thread like every water call: the renderer's
        // mailbox is CPU-only, the copy happens on the next recorded frame.
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterWaveProbe(params, out), out);
        });
        return true;
    }
    if (method == "water.rt_status") {
        output = enqueue([](UIContext&) {
            json out;
            return reply(rtapi::waterRtStatus(out), out);
        });
        return true;
    }
    if (method == "water.shore_status") {
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterShoreStatus(params, out), out);
        });
        return true;
    }
    if (method == "water.rebuild_shore") {
        output = enqueue([](UIContext&) {
            json out;
            return reply(rtapi::waterRebuildShore(out), out);
        });
        return true;
    }
    if (method == "water.river_flow") {
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterRiverFlow(params, out), out);
        });
        return true;
    }
    if (method == "water.river_edit") {
        output = enqueue([params](UIContext&) {
            json out;
            return reply(rtapi::waterRiverEdit(params, out), out);
        });
        return true;
    }
    if (method == "water.rebuild_river_flow") {
        output = enqueue([](UIContext&) {
            json out;
            return reply(rtapi::waterRebuildRiverFlow(out), out);
        });
        return true;
    }
    return false;
}
