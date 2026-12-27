#include "AnimalSpecies.h"

#include "LiveWorld/EntityKey.h"
#include "json.hpp"

#include <cmath>
#include <fstream>
#include <sstream>
#include <string_view>

namespace Fauna::Animals {
namespace {

using Json = nlohmann::json;

bool fail(std::string& error, std::string_view field, std::string_view reason) {
    error.assign(field);
    error.append(": ");
    error.append(reason);
    return false;
}

bool readFloat(const Json& obj, const char* key, float& out, float lo, float hi,
               std::string& error) {
    const auto it = obj.find(key);
    if (it == obj.end()) {
        return fail(error, key, "missing required field");
    }
    if (!it->is_number()) {
        return fail(error, key, "expected a number");
    }
    const double d = it->get<double>();
    if (!std::isfinite(d) || d < lo || d > hi) {
        return fail(error, key, "value out of range");
    }
    out = static_cast<float>(d);
    return true;
}

bool readInt(const Json& obj, const char* key, int32_t& out, int32_t lo, int32_t hi,
             std::string& error) {
    const auto it = obj.find(key);
    if (it == obj.end()) {
        return fail(error, key, "missing required field");
    }
    if (!it->is_number_integer()) {
        return fail(error, key, "expected an integer");
    }
    const int64_t n = it->get<int64_t>();
    if (n < lo || n > hi) {
        return fail(error, key, "integer out of range");
    }
    out = static_cast<int32_t>(n);
    return true;
}

bool readBool(const Json& obj, const char* key, bool& out, std::string& error) {
    const auto it = obj.find(key);
    if (it == obj.end()) {
        return fail(error, key, "missing required field");
    }
    if (!it->is_boolean()) {
        return fail(error, key, "expected a boolean");
    }
    out = it->get<bool>();
    return true;
}

bool readString(const Json& obj, const char* key, std::string& out, bool allow_empty,
                std::string& error) {
    const auto it = obj.find(key);
    if (it == obj.end()) {
        return fail(error, key, "missing required field");
    }
    if (!it->is_string()) {
        return fail(error, key, "expected a string");
    }
    const std::string s = it->get<std::string>();
    if (!allow_empty && s.empty()) {
        return fail(error, key, "must not be empty");
    }
    out = s;
    return true;
}

bool readRgb(const Json& obj, const char* key, Vec3& out, std::string& error) {
    const auto it = obj.find(key);
    if (it == obj.end()) {
        return true; // optional inside look block
    }
    if (!it->is_array() || it->size() != 3) {
        return fail(error, std::string("look.") + key, "expected a 3-number RGB array");
    }
    float c[3] = {};
    for (size_t i = 0; i < 3; ++i) {
        if (!(*it)[i].is_number()) {
            return fail(error, std::string("look.") + key, "expected numbers");
        }
        const double d = (*it)[i].get<double>();
        if (!std::isfinite(d) || d < 0.0 || d > 10.0) {
            return fail(error, std::string("look.") + key, "color out of range");
        }
        c[i] = static_cast<float>(d);
    }
    out = Vec3(c[0], c[1], c[2]);
    return true;
}

bool readOptFloat(const Json& obj, const char* key, float& out, float lo, float hi,
                  std::string& error) {
    const auto it = obj.find(key);
    if (it == obj.end()) {
        return true;
    }
    if (!it->is_number()) {
        return fail(error, std::string("look.") + key, "expected a number");
    }
    const double d = it->get<double>();
    if (!std::isfinite(d) || d < lo || d > hi) {
        return fail(error, std::string("look.") + key, "value out of range");
    }
    out = static_cast<float>(d);
    return true;
}

bool readOptBool(const Json& obj, const char* key, bool& out, std::string& error) {
    const auto it = obj.find(key);
    if (it == obj.end()) {
        return true;
    }
    if (!it->is_boolean()) {
        return fail(error, std::string("look.") + key, "expected a boolean");
    }
    out = it->get<bool>();
    return true;
}

} // namespace

AnimalSpeciesInfo AnimalSpecies::toInfo() const {
    AnimalSpeciesInfo info;
    info.id = id;
    info.name = name;
    info.enabled = enabled;
    info.model = model;
    if (model_spec.present) info.modelSpec = std::make_shared<ModelSpec>(model_spec);
    info.shoulder_m = shoulder_m;
    info.length_m = length_m;
    info.mass_kg = mass_kg;
    info.look = look;
    info.predator = predator;
    return info;
}

bool parseAnimalSpecies(const std::string& json_text, AnimalSpecies& out, std::string& error) {
    const Json root = Json::parse(json_text, nullptr, false);
    if (root.is_discarded()) {
        return fail(error, "json", "syntax error");
    }
    if (!root.is_object()) {
        return fail(error, "root", "expected a JSON object");
    }

    AnimalSpecies sp;
    int32_t version = 0;
    if (!readInt(root, "schema_version", version, 1, 1000, error)) {
        return false;
    }
    if (static_cast<uint32_t>(version) != kAnimalSchemaVersion) {
        return fail(error, "schema_version", "unsupported version");
    }
    sp.schema_version = static_cast<uint32_t>(version);

    std::string food_str;
    if (!readString(root, "id", sp.id, false, error) ||
        !readString(root, "name", sp.name, false, error) ||
        !readBool(root, "enabled", sp.enabled, error) ||
        !parseOptionalModelSpec(root, sp.model_spec, error, true) ||
        !readFloat(root, "shoulder_m", sp.shoulder_m, 0.05f, 10.0f, error) ||
        !readFloat(root, "length_m", sp.length_m, 0.05f, 20.0f, error) ||
        !readFloat(root, "mass_kg", sp.mass_kg, 0.1f, 20000.0f, error) ||
        !readFloat(root, "density_per_km2", sp.density_per_km2, 0.0f, 10000.0f, error) ||
        !readInt(root, "herd_min", sp.herd_min, 1, 100, error) ||
        !readInt(root, "herd_max", sp.herd_max, 1, 100, error) ||
        !readFloat(root, "walk_mps", sp.walk_mps, 0.05f, 20.0f, error) ||
        !readFloat(root, "trot_mps", sp.trot_mps, 0.05f, 30.0f, error) ||
        !readFloat(root, "flee_mps", sp.flee_mps, 0.1f, 40.0f, error) ||
        !readFloat(root, "max_turn_rad_per_s", sp.max_turn_rad_per_s, 0.1f, 20.0f, error) ||
        !readFloat(root, "stride_length_m", sp.stride_length_m, 0.05f, 10.0f, error) ||
        !readFloat(root, "flee_distance_m", sp.flee_distance_m, 1.0f, 200.0f, error) ||
        !readFloat(root, "daily_intake_kg", sp.daily_intake_kg, 0.01f, 500.0f, error) ||
        !readString(root, "food", food_str, false, error) ||
        !readBool(root, "diurnal", sp.diurnal, error)) {
        return false;
    }

    if (sp.herd_min > sp.herd_max) {
        return fail(error, "herd_min", "must not exceed herd_max");
    }
    if (food_str == "pasture") {
        sp.food_kind = LiveWorld::Resource::Pasture;
    } else if (food_str == "browse") {
        sp.food_kind = LiveWorld::Resource::Browse;
    } else {
        return fail(error, "food", "expected pasture or browse");
    }

    if (const auto sl_it = root.find("max_slope_deg"); sl_it != root.end()) {
        if (!sl_it->is_number()) {
            return fail(error, "max_slope_deg", "expected a number");
        }
        const double d = sl_it->get<double>();
        if (!std::isfinite(d) || d < 5.0 || d > 85.0) {
            return fail(error, "max_slope_deg", "value out of range");
        }
        sp.max_slope_deg = static_cast<float>(d);
    }

    if (const auto pred_it = root.find("predator"); pred_it != root.end()) {
        if (!pred_it->is_boolean()) {
            return fail(error, "predator", "expected a boolean");
        }
        sp.predator = pred_it->get<bool>();
    }
    if (const auto atk_it = root.find("attack_player"); atk_it != root.end()) {
        if (!atk_it->is_boolean()) {
            return fail(error, "attack_player", "expected a boolean");
        }
        sp.attack_player = atk_it->get<bool>();
    }
    if (const auto it = root.find("attack"); it != root.end()) {
        if (!sp.predator || !it->is_object() || !it->contains("targets") ||
            !it->at("targets").is_array() || it->at("targets").empty()) {
            return fail(error, "attack", "expected predator and nonempty target list");
        }
        for (const auto& target : it->at("targets")) {
            if (!target.is_string() || target.get_ref<const std::string&>().empty()) {
                return fail(error, "targets", "expected a species id");
            }
            sp.targets.push_back(target.get<std::string>());
        }
        if (!readFloat(*it, "reach_m", sp.reach_m, 0.05f, 10.f, error) ||
            !readFloat(*it, "damage", sp.damage, 0.01f, 10000.f, error) ||
            !readFloat(*it, "cooldown_s", sp.cooldown_s, 0.1f, 300.f, error) ||
            !readFloat(*it, "detect_m", sp.detect_m, sp.reach_m, 250.f, error)) {
            return false;
        }
    }

    const auto look_it = root.find("look");
    if (look_it != root.end()) {
        if (!look_it->is_object()) {
            return fail(error, "look", "expected an object");
        }
        const Json& lk = *look_it;
        if (!readRgb(lk, "coat", sp.look.coat, error) ||
            !readRgb(lk, "belly", sp.look.belly, error) ||
            !readRgb(lk, "legs", sp.look.legs, error) ||
            !readOptFloat(lk, "chest_m", sp.look.chest_m, 0.02f, 5.0f, error) ||
            !readOptFloat(lk, "neck_m", sp.look.neck_m, 0.0f, 5.0f, error) ||
            !readOptFloat(lk, "head_m", sp.look.head_m, 0.02f, 3.0f, error) ||
            !readOptFloat(lk, "ear_m", sp.look.ear_m, 0.0f, 1.5f, error) ||
            !readOptFloat(lk, "tail_m", sp.look.tail_m, 0.0f, 3.0f, error) ||
            !readOptFloat(lk, "antler_m", sp.look.antler_m, 0.0f, 3.0f, error) ||
            !readOptBool(lk, "bounds", sp.look.bounds, error)) {
            return false;
        }
    }

    sp.model = sp.model_spec.path;
    sp.source_id = LiveWorld::sourceId(sp.id);
    out = std::move(sp);
    error.clear();
    return true;
}

bool loadAnimalSpeciesFile(const std::string& path, AnimalSpecies& out, std::string& error) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        return fail(error, "file", "could not open animal species file");
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    return parseAnimalSpecies(ss.str(), out, error);
}

} // namespace Fauna::Animals
