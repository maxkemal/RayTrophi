#include "RtIpcVegetation.h"

#include "Api/RtApiVegetation.h"
#include "Vegetation/VegetationAsset.h"
#include <memory>

#include <utility>

namespace {

using json = nlohmann::json;

json reply(const rtapi::Result& result, const json& value) {
    if (result.ok) return value;
    json failed = {{"__error", result.error}, {"code", "vegetation_failed"}};
    if (value.is_object() && value.contains("field")) {
        failed["code"] = "invalid_parameter";
        failed["field"] = value["field"];
    }
    return failed;
}

json invalid(const char* field, const char* expected) {
    return {{"__error", std::string(field) + ": expected " + expected}, {"code", "invalid_parameter"}, {"field", field}};
}

bool readPosition(const json& params, Vec3& out) {
    if (!params.contains("position")) return true;
    const json& value = params["position"];
    if (!value.is_array() || value.size() != 3 || !value[0].is_number() || !value[1].is_number() || !value[2].is_number())
        return false;
    out = Vec3(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
    return true;
}

// Empty when missing or not text; the API functions refuse an empty species or asset.
std::string readText(const json& params, const char* key) {
    return params.contains(key) && params[key].is_string() ? params[key].get<std::string>() : std::string();
}

json buildPlant(const json& params, const RtIpcVegetationEnqueue& enqueue) {
    Vec3 position(0.0f);
    const bool hasAdd = params.contains("add_to_scene");
    if (hasAdd && !params["add_to_scene"].is_boolean()) return invalid("add_to_scene", "true or false");
    if (!readPosition(params, position)) return invalid("position", "[x, y, z]");
    const bool add = hasAdd && params["add_to_scene"].get<bool>();
    if (add && params.contains("save") && params["save"] == false) return invalid("save", "true together with add_to_scene");

    json value;
    const rtapi::Result built = rtapi::vegetationBuild(params, value);
    if (!built.ok || !value.contains("asset")) return reply(built, value);
    return enqueue([value, add, position](UIContext&) {
        json out = value;
        rtapi::vegetationPublish();
        if (!add) return out;
        json scene;
        const rtapi::Result added = rtapi::vegetationAddToScene(out["asset"].get<std::string>(), position, scene);
        if (!added.ok) {
            json failed = reply(added, scene);
            failed["asset"] = out["asset"]; // the files were written
            return failed;
        }
        out["objects"] = scene["objects"];
        return out;
    });
}

} // namespace

bool dispatchVegetationIpc(const std::string& method, const json& params,
                           const RtIpcVegetationEnqueue& enqueue, json& output) {
    json value;
    if (method == "vegetation.catalog_preferences") {
        const auto patch = params.contains("patch") ? params.at("patch") : json::object();
        const auto status = rtapi::vegetationCatalogPreferences(patch, value);
        output = reply(status, value);
        return true;
    }
    if (method == "vegetation.species") {
        for (const auto* field : {"search", "category", "sort"}) {
            if (params.contains(field) && !params[field].is_string()) {
                output = invalid(field, "text");
                return true;
            }
        }
        const auto search = params.value("search", "");
        const auto category = params.value("category", "all");
        const auto sort = params.value("sort", "catalog");
        const auto result = rtapi::vegetationSpecies(value, search, category, sort);
        output = reply(result, value);
        return true;
    }
    if (method == "vegetation.parameters") {
        if (!params.contains("species") || !params["species"].is_string()) {
            output = invalid("species", "a species name");
            return true;
        }
        const auto species = params["species"].get<std::string>();
        output = reply(rtapi::vegetationParameters(species, value), value);
        return true;
    }
    if (method == "vegetation.repair") {
        if (params.contains("asset") && !params["asset"].is_string()) {
            output = invalid("asset", "a generated file stem");
            return true;
        }
        if (params.contains("dry_run") && !params["dry_run"].is_boolean()) {
            output = invalid("dry_run", "a boolean");
            return true;
        }
        const auto status = rtapi::vegetationRepair(params, value);
        if (status.ok && value.value("writes", 0) > 0) {
            output = enqueue([value](UIContext&) {
                rtapi::vegetationPublish();
                return value;
            });
        } else {
            output = reply(status, value);
        }
        return true;
    }
    if (method == "vegetation.list") {
        output = reply(rtapi::vegetationList(value), value);
        return true;
    }
    if (method == "vegetation.recipe") {
        if (!params.contains("asset") || !params["asset"].is_string()) {
            output = invalid("asset", "a library path");
            return true;
        }
        const auto asset = params["asset"].get<std::string>();
        output = reply(rtapi::vegetationRecipe(asset, value), value);
        return true;
    }
    if (method == "vegetation.build") {
        if (params.contains("preview") && !params["preview"].is_object()) {
            output = invalid("preview", "an object with optional yaw and zoom");
            return true;
        }
        output = buildPlant(params, enqueue);
        return true;
    }
    if (method == "vegetation.presets") {
        output = enqueue([](UIContext&) {
            json catalog;
            const auto result = rtapi::vegetationPresets(catalog);
            return reply(result, catalog);
        });
        return true;
    }
    if (method == "vegetation.save_preset" || method == "vegetation.load_preset") {
        if (!params.contains("preset") || !params["preset"].is_string()) {
            output = invalid("preset", "a recipe name");
            return true;
        }
        if (!params.contains("revision") || !params["revision"].is_number_integer()) {
            output = invalid("revision", "the current draft revision");
            return true;
        }
        const bool save = method == "vegetation.save_preset";
        output = enqueue([params, save](UIContext&) {
            json draft;
            const auto result = save ? rtapi::vegetationSavePreset(params, draft)
                                     : rtapi::vegetationLoadPreset(params, draft);
            return reply(result, draft);
        });
        return true;
    }
    if (method == "vegetation.draft") {
        if (params.contains("group") && !params["group"].is_string()) {
            output = invalid("group", "a parameter group for reset");
            return true;
        }
        if (params.contains("species") && !params["species"].is_string()) {
            output = invalid("species", "a catalog name");
            return true;
        }
        if (params.contains("action") && !params["action"].is_string()) {
            output = invalid("action", "open, get, mesh_brush, set, reset, undo, redo, shuffle, "
                                       "mesh, scene, axes, branch, fan_out, focus or restore");
            return true;
        }
        if (params.contains("revision") && !params["revision"].is_number_integer()) {
            output = invalid("revision", "a draft revision");
            return true;
        }
        if (params.contains("parameters") && !params["parameters"].is_object()) {
            output = invalid("parameters", "an object");
            return true;
        }
        output = enqueue([params](UIContext&) {
            json draft;
            const auto result = rtapi::vegetationDraft(params, draft);
            return reply(result, draft);
        });
        return true;
    }
    if (method == "vegetation.scatter") {
        if (!params.contains("group") || !params["group"].is_string()) {
            output = invalid("group", "a group name or ID as text");
            return true;
        }
        if (params.contains("expected") && !params["expected"].is_object()) {
            output = invalid("expected", "state from distribution");
            return true;
        }
        if (params.contains("rules") && !params["rules"].is_object()) {
            output = invalid("rules", "a group settings patch");
            return true;
        }
        if (params.contains("slot") && !params["slot"].is_number_integer()) {
            output = invalid("slot", "a zero-based index");
            return true;
        }
        if (params.contains("action") && !params["action"].is_string()) {
            output = invalid("action", "a vegetation.scatter action such as get or wind_play");
            return true;
        }
        if ((params.contains("revision") && !params["revision"].is_number_integer()) ||
            (params.contains("count") && !params["count"].is_number_integer())) {
            const bool badCount = params.contains("count") && !params["count"].is_number_integer();
            output = invalid(badCount ? "count" : "revision", "an integer");
            return true;
        }
        if (params.contains("amount") && !params["amount"].is_number()) {
            output = invalid("amount", "a number");
            return true;
        }
        if (params.contains("shape") && !params["shape"].is_number()) {
            output = invalid("shape", "a number");
            return true;
        }
        if (params.contains("color") && !params["color"].is_number()) {
            output = invalid("color", "a number");
            return true;
        }
        if (params.contains("source_id") && !params["source_id"].is_string()) {
            output = invalid("source_id", "a plant identifier");
            return true;
        }
        output = enqueue([params](UIContext&) {
            json scene;
            auto result = rtapi::vegetationScatter(params, scene);
            return reply(result, scene);
        });
        return true;
    }
    if (method == "vegetation.path") {
        if (!params.contains("species") || !params["species"].is_string()) {
            output = invalid("species", "a landscape species");
            return true;
        }
        if (params.contains("points") && !params["points"].is_array()) {
            output = invalid("points", "an array");
            return true;
        }
        if (params.contains("normal") && !params["normal"].is_array()) {
            output = invalid("normal", "an array");
            return true;
        }
        if (params.contains("origin") && !params["origin"].is_array()) {
            output = invalid("origin", "an array");
            return true;
        }
        if (params.contains("spline") && !params["spline"].is_string()) {
            output = invalid("spline", "a string");
            return true;
        }
        if (params.contains("target") && !params["target"].is_string()) {
            output = invalid("target", "a string");
            return true;
        }
        if (params.contains("projection") && !params["projection"].is_string()) {
            output = invalid("projection", "a string");
            return true;
        }
        if (params.contains("step") && !params["step"].is_number()) {
            output = invalid("step", "a number");
            return true;
        }
        if (params.contains("distance") && !params["distance"].is_number()) {
            output = invalid("distance", "a number");
            return true;
        }
        output = enqueue([params](UIContext&) {
            json data;
            auto status = rtapi::vegetationPath(params, data);
            return reply(status, data);
        });
        return true;
    }
    if (method == "vegetation.scene_get") {
        if (params.contains("object") && !params["object"].is_string()) {
            output = invalid("object", "a scene object name");
            return true;
        }
        output = enqueue([name = readText(params, "object")](UIContext&) {
            json scene;
            auto result = rtapi::vegetationSceneGet(name, scene);
            return reply(result, scene);
        });
        return true;
    }
    if (method == "vegetation.scene_apply") {
        if (!params.contains("species") || !params["species"].is_string()) {
            output = invalid("species", "a species name");
            return true;
        }
        if (params.contains("parameters") && !params["parameters"].is_object()) {
            output = invalid("parameters", "an object");
            return true;
        }
        if (params.contains("object") && !params["object"].is_string()) {
            output = invalid("object", "a scene object name");
            return true;
        }
        if (params.contains("source_id") && !params["source_id"].is_string()) {
            output = invalid("source_id", "a plant identifier");
            return true;
        }
        if (params.contains("revision") && !params["revision"].is_number_integer()) {
            output = invalid("revision", "an integer");
            return true;
        }
        if (params.contains("name") && !params["name"].is_string()) {
            output = invalid("name", "a scene object name");
            return true;
        }
        if (params.contains("position") && !params["position"].is_array()) {
            output = invalid("position", "[x, y, z]");
            return true;
        }
        auto cache = std::make_shared<Vegetation::PreviewCache>();
        json prepared;
        auto result = rtapi::vegetationPrepareScene(params, *cache, prepared);
        if (!result.ok) {
            output = reply(result, prepared);
            return true;
        }
        output = enqueue([cache, prepared = std::move(prepared)](UIContext&) mutable {
            auto committed = rtapi::vegetationCommitScene(*cache, prepared);
            return reply(committed, prepared);
        });
        return true;
    }
    if (method == "vegetation.add_to_scene") {
        Vec3 position(0.0f);
        if (!readPosition(params, position)) {
            output = invalid("position", "[x, y, z]");
            return true;
        }
        const std::string asset = readText(params, "asset");
        output = enqueue([asset, position](UIContext&) {
            json scene;
            const rtapi::Result added = rtapi::vegetationAddToScene(asset, position, scene);
            return reply(added, scene);
        });
        return true;
    }
    return false;
}
