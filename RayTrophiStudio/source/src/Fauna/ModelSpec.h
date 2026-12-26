#pragma once

#include "json.hpp"
#include "AnimalVariation.h"
#include <memory>

#include <array>
#include <cmath>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// Optional species `model` section shared by animals, birds and fish (Living World V1).
// Strict parser: rejects unknown keys and wrong types naming the offending field. Never throws.
namespace Fauna {

inline constexpr std::array<std::string_view, 9> kCanonicalModelClips = {
    "idle", "walk", "run", "graze", "rest", "alert", "fly", "glide", "swim",
};

inline constexpr std::array<std::string_view, 6> kValidForwardAxes = {
    "+z", "-z", "+x", "-x", "+y", "-y",
};

struct ModelSpec {
    bool present = false;
    std::string path;
    std::shared_ptr<const nlohmann::json> recipe;
    std::shared_ptr<const nlohmann::json> edits;
    float scale = 1.0f;
    float walkStride = 0, runStride = 0;
    std::string forward = "+z";
    std::unordered_map<std::string, std::string> clips;
    std::vector<float> lod_distances_m;
    std::vector<std::string> lods;
    AnimalVariation variation;
    std::shared_ptr<const ModelSpec> femaleModel;
};

inline bool isKnownModelClip(std::string_view name) {
    for (std::string_view valid : kCanonicalModelClips) {
        if (name == valid) {
            return true;
        }
    }
    return false;
}

inline bool isValidForwardAxis(std::string_view axis) {
    for (std::string_view valid : kValidForwardAxes) {
        if (axis == valid) {
            return true;
        }
    }
    return false;
}

inline bool parseOptionalModelSpec(const nlohmann::json& root, ModelSpec& out,
                                   std::string& error, bool allow_legacy_string = false) {
    AnimalVariation variation;
    if (allow_legacy_string && !parseVariation(root, variation, error)) {
        return false;
    }
    const auto it = root.find("model");
    if (it == root.end()) {
        out = ModelSpec{};
        out.variation = variation;
        return true;
    }

    const nlohmann::json& m = *it;
    if (allow_legacy_string && m.is_string()) {
        ModelSpec spec;
        spec.path = m.get<std::string>();
        spec.present = !spec.path.empty();
        spec.variation = variation;
        if (!variation.femalePath.empty() && spec.present) {
            auto female = std::make_shared<ModelSpec>(spec);
            female->path = variation.femalePath;
            spec.femaleModel = std::move(female);
        }
        out = std::move(spec);
        return true;
    }

    if (!m.is_object()) {
        error = "model: expected object";
        return false;
    }

    ModelSpec spec;
    spec.present = true;

    for (const auto& [key, val] : m.items()) {
        if (key == "recipe") {
            if (!val.is_object() || !val.contains("plan") || !val["plan"].is_string() ||
                !root.contains("id") || !root["id"].is_string() ||
                (val.contains("id") && val["id"] != root["id"])) {
                error = "model.recipe: expected plan and matching species id";
                return false;
            }
            auto recipe = val;
            recipe["id"] = root["id"];
            spec.recipe = std::make_shared<const nlohmann::json>(std::move(recipe));
        } else if (key == "edits") {
            if (!val.is_object() || !val.contains("version") || val.at("version") != 1 ||
                !val.contains("layout") || !val.at("layout").is_object() ||
                !val.contains("regions") || !val.at("regions").is_object()) {
                error = "model.edits: expected version 1, layout and regions";
                return false;
            }
            spec.edits = std::make_shared<const nlohmann::json>(val);
        } else if (key == "path") {
            if (!val.is_string() || val.get<std::string>().empty()) {
                error = "model.path: expected non-empty string";
                return false;
            }
            spec.path = val.get<std::string>();
        } else if (key == "scale") {
            if (!val.is_number()) {
                error = "model.scale: expected positive number";
                return false;
            }
            const double d = val.get<double>();
            if (!std::isfinite(d) || d <= 0.0 || d > 1000.0) {
                error = "model.scale: value out of range (0, 1000]";
                return false;
            }
            spec.scale = static_cast<float>(d);
        } else if (key == "walk_stride_m" || key == "run_stride_m") {
            const double stride = val.is_number() ? val.get<double>() : 0;
            if (!(stride >= 0.001 && stride <= 100.0)) {
                error = "model." + key + ": expected metres in [0.001,100]";
                return false;
            }
            (key == "walk_stride_m" ? spec.walkStride : spec.runStride) = float(stride);
        } else if (key == "forward") {
            if (!val.is_string() || !isValidForwardAxis(val.get<std::string>())) {
                error = "model.forward: expected one of +z,-z,+x,-x,+y,-y";
                return false;
            }
            spec.forward = val.get<std::string>();
        } else if (key == "clips") {
            if (!val.is_object()) {
                error = "model.clips: expected object";
                return false;
            }
            for (const auto& [clip_key, clip_val] : val.items()) {
                if (!isKnownModelClip(clip_key)) {
                    error = "model.clips." + clip_key + ": unknown clip name";
                    return false;
                }
                if (!clip_val.is_string() || clip_val.get<std::string>().empty()) {
                    error = "model.clips." + clip_key + ": expected non-empty string";
                    return false;
                }
                spec.clips[clip_key] = clip_val.get<std::string>();
            }
        } else if (key == "lods") {
            if (!val.is_array() || val.size() != 2) {
                error = "model.lods: expected [LOD1 file, LOD2 file]";
                return false;
            }
            for (const auto& file : val) {
                if (!file.is_string() || file.get_ref<const std::string&>().empty()) {
                    error = "model.lods: expected non-empty paths";
                    return false;
                }
                spec.lods.push_back(file.get<std::string>());
            }
        } else if (key == "lod_distances_m") {
            if (!val.is_array() || val.size() < 2 || val.size() > 3) {
                error = "model.lod_distances_m: expected array of 2 or 3 numbers";
                return false;
            }
            float prev = 0.0f;
            for (size_t i = 0; i < val.size(); ++i) {
                if (!val[i].is_number()) {
                    error = "model.lod_distances_m[" + std::to_string(i) + "]: expected number";
                    return false;
                }
                const double d = val[i].get<double>();
                if (!std::isfinite(d) || d <= prev || d > 100000.0) {
                    error = "model.lod_distances_m[" + std::to_string(i) +
                            "]: must be strictly increasing positive finite distance";
                    return false;
                }
                prev = static_cast<float>(d);
                spec.lod_distances_m.push_back(prev);
            }
        } else {
            error = "model." + key + ": unknown field";
            return false;
        }
    }

    if (spec.edits && !spec.recipe) {
        error = "model.edits: requires recipe";
        return false;
    }
    if (spec.recipe && (!spec.path.empty() || !spec.lods.empty())) {
        error = "model.recipe: cannot combine with path or lods";
        return false;
    }
    if (!spec.recipe && spec.path.empty()) {
        error = "model.path: missing required field";
        return false;
    }

    spec.variation = variation;
    if (!variation.femalePath.empty()) {
        auto female = std::make_shared<ModelSpec>(spec);
        female->path = variation.femalePath;
        female->recipe.reset();
        female->edits.reset();
        spec.femaleModel = std::move(female);
    }
    out = std::move(spec);
    return true;
}

} // namespace Fauna
