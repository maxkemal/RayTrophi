#include "RecipeBake.h"
#include <algorithm>
#include <cmath>

namespace Fauna::Authoring {
using Json = nlohmann::json;

std::span<const Family *const> families() {
    // Listed by hand: __has_include would leave a stale object file when a family is added.
    static const Family *const table[] = {
        &arthropodFamily(),
        &fishFamily(),
        &quadrupedFamily(),
        &birdFamily(),
        &amphibianFamily(),
        &reptileFamily(),
        nullptr};
    return {table, std::size(table) - 1};
}

static bool accepts(const Parameter &p, const Json &value) {
    using Type = Parameter::Type;
    switch (p.type) {
    case Type::Toggle:
        return value.is_boolean();
    case Type::Choice:
        return value.is_string() &&
               std::find(p.choices.begin(), p.choices.end(),
                         value.get_ref<const std::string &>()) != p.choices.end();
    case Type::Colour:
        return value.is_array() && value.size() == 3 &&
               std::all_of(value.begin(), value.end(),
                           [](const Json &c) { return c.is_number() && c >= 0 && c <= 1; });
    case Type::Integer:
        if (!value.is_number_integer()) {
            return false;
        }
        [[fallthrough]];
    case Type::Number:
        return value.is_number() && std::isfinite(value.get<double>()) && value >= p.low &&
               value <= p.high;
    }
    return false;
}

bool resolveMix(const Family &family, Recipe &r, std::string &error) {
    if (!r.mix.is_object() || !r.params.is_object() || family.plan() != r.plan) {
        error = "recipe.mix: expected object and matching family";
        return false;
    }
    const auto names = family.presets();
    const auto fields = family.parameters();
    double sum = 0;
    std::vector<std::pair<double, Json>> layers;
    for (const auto &[name, weight] : r.mix.items()) {
        if (std::find(names.begin(), names.end(), name) == names.end() || !weight.is_number() ||
            !(weight >= 0 && weight <= 1) || !std::isfinite(weight.get<double>())) {
            error = "recipe.mix." + name + ": unknown preset or invalid weight";
            return false;
        }
        const double w = weight.get<double>();
        sum += w;
        if (sum > 1.0 + 1e-12) {
            error = "recipe.mix: weights exceed 1";
            return false;
        }
        if (w > 0) {
            layers.emplace_back(w, family.presetParams(name));
        }
    }
    Json params = r.params;
    if (!r.mix.empty()) {
        if (sum < 1) {
            layers.emplace_back(1 - sum, family.presetParams(r.preset));
        }
        for (const auto &field : fields) {
            using Type = Parameter::Type;
            if (params.contains(field.id) || field.type == Type::Choice ||
                field.type == Type::Toggle) {
                continue;
            }
            double channels[3]{};
            for (const auto &[w, preset] : layers) {
                const auto &v = preset.contains(field.id) ? preset.at(field.id) : field.fallback;
                if (!accepts(field, v)) {
                    error = "recipe.mix." + field.id + ": invalid preset value";
                    return false;
                }
                if (field.type == Type::Colour) {
                    for (size_t i = 0; i < 3; ++i) {
                        channels[i] += w * v[i].get<double>();
                    }
                } else {
                    channels[0] += w * v.get<double>();
                }
            }
            auto &result = params[field.id];
            if (field.type == Type::Colour) {
                result = {channels[0], channels[1], channels[2]};
            } else if (field.type == Type::Integer) {
                result = std::llround(channels[0]);
            } else {
                result = channels[0];
            }
            if (!accepts(field, result)) {
                error = "recipe.mix." + field.id + ": out of range";
                return false;
            }
        }
    }
    r.params = std::move(params);
    r.mix = Json::object();
    error.clear();
    return true;
}

bool parseRecipe(const Json &json, Recipe &out, std::string &error) {
    auto fail = [&](const std::string &field) {
        error = "recipe." + field + ": invalid or unsupported";
        return false;
    };
    if (!json.is_object()) {
        return fail("object");
    }
    Recipe r;
    for (const auto &[key, value] : json.items()) {
        if (key == "id" && value.is_string()) {
            r.id = value.get<std::string>();
        } else if (key == "preset" && value.is_string()) {
            r.preset = value.get<std::string>();
        } else if (key == "plan" && value.is_string()) {
            const auto it = std::find(planNames.begin(), planNames.end(), value.get<std::string>());
            if (it == planNames.end()) {
                return fail(key);
            }
            r.plan = static_cast<BodyPlan>(it - planNames.begin());
        } else if (key == "seed" && value.is_number_integer() &&
                   (value.is_number_unsigned() || value.get<int64_t>() >= 0)) {
            r.seed = value.get<uint64_t>();
        } else if (key == "mix" && value.is_object()) {
            r.mix = value;
        } else if (key == "params" && value.is_object()) {
            r.params = value;
        } else if (key == "locked" && value.is_array()) {
            for (const auto &entry : value) {
                if (!entry.is_string() || entry.get_ref<const std::string &>().empty()) {
                    return fail("locked");
                }
                r.locked.push_back(entry.get<std::string>());
            }
        } else {
            return fail(key);
        }
    }
    if (r.id.empty()) {
        return fail("id");
    }
    if (!json.contains("plan")) {
        return fail("plan");
    }
    for (const auto *family : families()) {
        if (family->plan() != r.plan) {
            continue;
        }
        const auto presets = family->presets();
        if (!r.preset.empty() &&
            std::find(presets.begin(), presets.end(), r.preset) == presets.end()) {
            return fail("preset");
        }
        const auto fields = family->parameters();
        for (const auto &[key, value] : r.params.items()) {
            auto it = std::find_if(fields.begin(), fields.end(),
                                   [&](const Parameter &p) { return p.id == key; });
            if (it != fields.end() && !accepts(*it, value) &&
                (it->type == Parameter::Type::Number || it->type == Parameter::Type::Integer)) {
                error =
                    "recipe.params." + key +
                    (it->type == Parameter::Type::Integer ? ": integer in [" : ": number in [") +
                    std::to_string(it->low) + ", " + std::to_string(it->high) + "]";
                return false;
            }
            if (it == fields.end() || !accepts(*it, value)) {
                return fail("params." + key);
            }
        }
        std::sort(r.locked.begin(), r.locked.end());
        r.locked.erase(std::unique(r.locked.begin(), r.locked.end()), r.locked.end());
        for (const auto &lockedId : r.locked) {
            auto it = std::find_if(fields.begin(), fields.end(),
                                   [&](const Parameter &p) { return p.id == lockedId; });
            if (it == fields.end()) {
                return fail("locked." + lockedId);
            }
        }
        Recipe resolved = r;
        if (!resolveMix(*family, resolved, error)) {
            return false;
        }
        out = std::move(r);
        error.clear();
        return true;
    }
    return fail("plan." + std::string(planNames[size_t(r.plan)]));
}

Json recipeJson(const Recipe &r) {
    if (r.plan >= BodyPlan::Count) {
        return nullptr;
    }
    Json out = {{"id", r.id},         {"plan", planNames[size_t(r.plan)]},
                {"preset", r.preset}, {"seed", r.seed},
                {"params", r.params}, {"mix", r.mix}};
    if (!r.locked.empty()) {
        out["locked"] = r.locked;
    }
    return out;
}

bool switchRecipePreset(const Family &family, Recipe &recipe, const std::string &nextPreset,
                        std::string &error) {
    if (family.plan() != recipe.plan) {
        error = "recipe.plan: mismatched family";
        return false;
    }
    const auto presets = family.presets();
    if (!nextPreset.empty() &&
        std::find(presets.begin(), presets.end(), nextPreset) == presets.end()) {
        error = "recipe.preset: unknown preset";
        return false;
    }
    const auto fields = family.parameters();
    Json effective = family.presetParams(recipe.preset);
    Recipe mixed = recipe;
    if (!resolveMix(family, mixed, error)) {
        return false;
    }
    effective.update(mixed.params);

    Json preserved = Json::object();
    for (const auto &lockedId : recipe.locked) {
        auto it = std::find_if(fields.begin(), fields.end(),
                               [&](const Parameter &p) { return p.id == lockedId; });
        if (it == fields.end()) {
            error = "recipe.locked." + lockedId + ": unknown parameter";
            return false;
        }
        if (effective.contains(lockedId)) {
            preserved[lockedId] = effective.at(lockedId);
        } else {
            preserved[lockedId] = it->fallback;
        }
    }
    recipe.preset = nextPreset;
    recipe.mix = Json::object();
    recipe.params = std::move(preserved);
    error.clear();
    return true;
}

bool applyRecipeSet(const Family &family, Recipe &recipe, const Json &set, std::string &error) {
    if (!set.is_object()) {
        error = "set: expected object";
        return false;
    }
    const auto fields = family.parameters();
    if (set.contains("locked")) {
        const auto &lockedVal = set.at("locked");
        if (!lockedVal.is_array()) {
            error = "set.locked: expected array of parameter ids";
            return false;
        }
        std::vector<std::string> nextLocked;
        nextLocked.reserve(lockedVal.size());
        for (const auto &entry : lockedVal) {
            if (!entry.is_string() || entry.get_ref<const std::string &>().empty()) {
                error = "set.locked: expected non-empty parameter id";
                return false;
            }
            const auto &id = entry.get_ref<const std::string &>();
            if (std::none_of(fields.begin(), fields.end(),
                             [&](const Parameter &p) { return p.id == id; })) {
                error = "set.locked." + id + ": unknown parameter";
                return false;
            }
            nextLocked.push_back(id);
        }
        std::sort(nextLocked.begin(), nextLocked.end());
        nextLocked.erase(std::unique(nextLocked.begin(), nextLocked.end()), nextLocked.end());
        recipe.locked = std::move(nextLocked);
    }
    if (set.contains("preset")) {
        if (!set.at("preset").is_string()) {
            error = "set.preset: expected string";
            return false;
        }
        if (!switchRecipePreset(family, recipe, set.at("preset").get<std::string>(), error)) {
            return false;
        }
    }
    for (const auto &[key, value] : set.items()) {
        if (key == "locked" || key == "preset") {
            continue;
        }
        if (key == "id") {
            if (!value.is_string() || value.get_ref<const std::string &>().empty()) {
                error = "set.id: expected non-empty string";
                return false;
            }
            recipe.id = value.get<std::string>();
        } else if (key == "seed") {
            if (!value.is_number_integer() ||
                (!value.is_number_unsigned() && value.get<int64_t>() < 0)) {
                error = "set.seed: expected non-negative integer";
                return false;
            }
            recipe.seed = value.get<uint64_t>();
        } else if (key == "mix") {
            if (!value.is_object()) {
                error = "set.mix: expected object";
                return false;
            }
            recipe.mix = value;
        } else {
            if (value.is_null()) {
                recipe.params.erase(key);
            } else {
                recipe.params[key] = value;
            }
        }
    }
    Recipe validated;
    if (!parseRecipe(recipeJson(recipe), validated, error)) {
        return false;
    }
    recipe = std::move(validated);
    error.clear();
    return true;
}

} // namespace Fauna::Authoring
