// Ported from ProcThreeTree src/rules.js rules(), commit 3f0e5cf63ac037567bad71b8d886efa21f92c377
// (MIT, Copyright (c) 2026 SamG-Coder and contributors). Texts: assets/licenses/procthreetree.

#include "Vegetation/Recipe.h"
#include "Vegetation/VegetationBuild.h"
#include "TreeProfiles.h"
#include "Vegetation/PttColor.h"
#include "Vegetation/PttMath.h"

#include <charconv>
#include <initializer_list>
#include <string_view>

namespace Vegetation {
namespace {

bool preset(const std::string& species, Recipe& out) {
#define VEG_PRESET_BEGIN(name) \
    if (species == name) {     \
        Recipe r;
#define VEG_PRESET_END \
        out = r;       \
        return true;   \
    }
#include "PttRecipePresets.inl"
#undef VEG_PRESET_BEGIN
#undef VEG_PRESET_END
    return false;
}

// Object-valued features. null always means "off"; the flagged ones also accept false.
struct Feature {
    std::string_view name;
    bool falseMeansOff;
};
constexpr Feature kUnportedFeatures[] = {
    {"rootSite", true},  {"branchSketch", false}, {"shader", true}, {"paint", false},
    {"epiphytes", true}, {"deadStubs", true},     {"growth", true}, {"phenology", true},
};

bool isField(std::string_view key) {
#define PLANT_NUMBER(name, ...) if (key == #name) return true;
#define PLANT_CHOICE(name, ...) if (key == #name) return true;
#include "Vegetation/PlantGrowthFields.inl"
    if (key == "meshQuality") {
        return true;
    }
#define VEG_NUMBER(name, lo, hi, integer) if (key == #name) return true;
#define VEG_OPTIONAL(name, lo, hi, integer) if (key == #name) return true;
#define VEG_NUMBER_CHOICE(name, ...) if (key == #name) return true;
#define VEG_CHOICE(name, ...) if (key == #name) return true;
#define VEG_COLOUR(name) if (key == #name) return true;
#define VEG_SOURCE(name) if (key == #name) return true;
#define VEG_SPECIES(name) if (key == #name) return true;
#include "Vegetation/PttRecipeFields.inl"
    return false;
}

const RecipeValue* find(const RecipeInput& input, std::string_view key) {
    for (auto it = input.rbegin(); it != input.rend(); ++it)
        if (it->first == key) return &it->second;
    return nullptr;
}

bool number(const RecipeValue& value, double lo, double hi, bool integer, double& out) {
    const double* v = std::get_if<double>(&value);
    if (!v || !std::isfinite(*v)) return false;
    out = Ptt::clamp(integer ? Ptt::jsRound(*v) : *v, lo, hi);
    return true;
}

bool optionalNumber(const RecipeValue& value, double lo, double hi, bool integer, std::optional<double>& out) {
    if (std::holds_alternative<std::nullptr_t>(value)) {
        out.reset();
        return true;
    }
    double v = 0.0;
    if (!number(value, lo, hi, integer, v)) return false;
    out = v;
    return true;
}

bool numberChoice(const RecipeValue& value, std::initializer_list<double> choices, double& out) {
    const double* v = std::get_if<double>(&value);
    if (!v || std::find(choices.begin(), choices.end(), *v) == choices.end()) return false;
    out = *v;
    return true;
}

bool choice(const RecipeValue& value, std::initializer_list<std::string_view> choices, std::string& out) {
    const std::string* v = std::get_if<std::string>(&value);
    if (!v || std::find(choices.begin(), choices.end(), std::string_view(*v)) == choices.end()) return false;
    out = *v;
    return true;
}

bool colour(const RecipeValue& value, std::string& out) {
    const std::string* v = std::get_if<std::string>(&value);
    if (!v || !Ptt::isHexColour(*v)) return false;
    out = *v;
    return true;
}

std::string numberText(double v) {
    if (v == 0.0) return "0"; // also -0
    char buffer[64];
    const auto fixed = std::to_chars(buffer, buffer + sizeof(buffer), v, std::chars_format::fixed);
    if (fixed.ec == std::errc()) return std::string(buffer, fixed.ptr);
    const auto general = std::to_chars(buffer, buffer + sizeof(buffer), v);
    return std::string(buffer, general.ptr);
}

std::string jsonText(const std::string& text) {
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + '"';
}

std::string valueText(double v) { return numberText(v); }
std::string valueText(const std::optional<double>& v) { return v ? numberText(*v) : std::string("null"); }
std::string valueText(const std::string& v) { return jsonText(v); }

} // namespace

const std::vector<RecipeField>& recipeFields() {
    using Kind = RecipeField::Kind;
    const auto texts = [](std::initializer_list<const char*> list) {
        std::vector<RecipeValue> out;
        for (const char* text : list) out.emplace_back(std::string(text));
        return out;
    };
    const auto numbers = [](std::initializer_list<double> list) {
        return std::vector<RecipeValue>(list.begin(), list.end());
    };
    static const std::vector<RecipeField> fields = {
        {"meshQuality", Kind::Choice, 0.0, 0.0, false, texts({"reference", "game", "scatter"})},
#define PLANT_NUMBER(name, lo, hi, integer, ...) {#name, Kind::Number, lo, hi, integer, {}},
#define PLANT_CHOICE(name, initial, ...) {#name, Kind::Choice, 0, 0, false, texts({__VA_ARGS__})},
#include "Vegetation/PlantGrowthFields.inl"
#define VEG_NUMBER(name, lo, hi, integer) {#name, Kind::Number, lo, hi, integer, {}},
#define VEG_OPTIONAL(name, lo, hi, integer) {#name, Kind::OptionalNumber, lo, hi, integer, {}},
#define VEG_NUMBER_CHOICE(name, ...) {#name, Kind::NumberChoice, 0.0, 0.0, true, numbers({__VA_ARGS__})},
#define VEG_CHOICE(name, ...) {#name, Kind::Choice, 0.0, 0.0, false, texts({__VA_ARGS__})},
#define VEG_COLOUR(name) {#name, Kind::Colour, 0.0, 0.0, false, {}},
#define VEG_SOURCE(name) {#name, Kind::Source, 0.0, 0.0, false, texts({"native"})},
#define VEG_SPECIES(name) {#name, Kind::Species, 0.0, 0.0, false, {}},
#include "Vegetation/PttRecipeFields.inl"
    };
    return fields;
}

const std::vector<std::string>& speciesNames() {
    // Only list presets verified against the reference. The first is the editor default.
    static const auto names = [] {
        std::vector<std::string> catalog;
        for (const auto& profile : treeProfiles) {
            catalog.emplace_back(profile.species);
        }
        return catalog;
    }();
    return names;
}

bool makeRecipe(const RecipeInput& input, Recipe& out, std::string& error) {
    error.clear();
    const RecipeValue* speciesValue = find(input, "species");
    const std::string* species = speciesValue ? std::get_if<std::string>(speciesValue) : nullptr;
    if (!species) {
        error = "species is required";
        return false;
    }
    Recipe r;
    if (!findTreeProfile(*species) || !preset(*species, r)) {
        error = "Species is not ported yet: " + *species;
        return false;
    }

    for (const auto& [key, value] : input) {
        if (isField(key)) continue;
        const auto* feature = std::find_if(std::begin(kUnportedFeatures), std::end(kUnportedFeatures),
                                           [&key = key](const Feature& f) { return f.name == key; });
        if (feature == std::end(kUnportedFeatures)) {
            error = "Unknown field for " + *species + ": " + key;
            return false;
        }
        const bool* flag = std::get_if<bool>(&value);
        const bool off = std::holds_alternative<std::nullptr_t>(value) || (feature->falseMeansOff && flag && !*flag);
        if (!off) {
            error = "Feature is not ported yet: " + key;
            return false;
        }
    }

#define VEG_CHECK(name, expression)                             \
    if (const RecipeValue* value = find(input, #name)) {        \
        if (!(expression)) {                                    \
            error = "Invalid " #name;                           \
            return false;                                       \
        }                                                       \
    }
#define VEG_NUMBER(name, lo, hi, integer) VEG_CHECK(name, number(*value, lo, hi, integer, r.name))
#define VEG_OPTIONAL(name, lo, hi, integer) VEG_CHECK(name, optionalNumber(*value, lo, hi, integer, r.name))
#define VEG_NUMBER_CHOICE(name, ...) VEG_CHECK(name, numberChoice(*value, {__VA_ARGS__}, r.name))
#define VEG_CHOICE(name, ...) VEG_CHECK(name, choice(*value, {__VA_ARGS__}, r.name))
#define VEG_COLOUR(name) VEG_CHECK(name, colour(*value, r.name))
// Borrowing another species' leaves or bark needs that species' preset.
#define VEG_SOURCE(name) VEG_CHECK(name, choice(*value, {"native"}, r.name))
#define VEG_SPECIES(name)
#include "Vegetation/PttRecipeFields.inl"
    VEG_CHECK(meshQuality, choice(*value, {"reference", "game", "scatter"}, r.meshQuality))
#define PLANT_NUMBER(name, lo, hi, integer, ...) \
    VEG_CHECK(name, number(*value, lo, hi, integer, r.name) && r.name == std::get<double>(*value))
#define PLANT_CHOICE(name, initial, ...) VEG_CHECK(name, choice(*value, {__VA_ARGS__}, r.name))
#include "Vegetation/PlantGrowthFields.inl"
#undef VEG_CHECK

    // Full recipes saved by upstream v2.4 carried one roughness for bark and leaves.
    if (!find(input, "leafRoughness") && find(input, "roughness") && find(input, "barkType") &&
        find(input, "shape") && find(input, "resolution") && find(input, "spots"))
        r.leafRoughness = 0.31 + 0.29 * r.roughness;

    out = std::move(r);
    return true;
}

std::string toJson(const Recipe& recipe, int indent) {
    if (recipe.native) {
        return recipe.native->json;
    }
    const std::string separator = indent > 0 ? "\n" + std::string(static_cast<size_t>(indent), ' ') : std::string();
    const std::string colon = indent > 0 ? ": " : ":";
    std::string out = "{";
    const auto field = [&](const char* name, const std::string& value) {
        if (out.size() > 1u) out += ',';
        out += separator + '"' + name + '"' + colon + value;
    };
#define VEG_NUMBER(name, lo, hi, integer) field(#name, valueText(recipe.name));
#define VEG_OPTIONAL(name, lo, hi, integer) field(#name, valueText(recipe.name));
#define VEG_NUMBER_CHOICE(name, ...) field(#name, valueText(recipe.name));
#define VEG_CHOICE(name, ...) field(#name, valueText(recipe.name));
#define VEG_COLOUR(name) field(#name, valueText(recipe.name));
#define VEG_SOURCE(name) field(#name, valueText(recipe.name));
#define VEG_SPECIES(name) field(#name, valueText(recipe.name));
#include "Vegetation/PttRecipeFields.inl"
    if (!recipe.texturePaint.empty()) {
        field("texturePaint", recipe.texturePaint);
    }
    if (!recipe.branchEdits.empty()) {
        std::string edits = "[";
        for (const auto& e : recipe.branchEdits) {
            if (edits.size() > 1) {
                edits += ',';
            }
            edits += R"({"axis":)" + jsonText(e.axis);
            if (e.prune) {
                if (e.at > 0 && e.at < 1) {
                    edits += R"(,"at":)" + valueText(e.at);
                }
                edits += R"(,"prune":true})";
            } else {
                edits += R"(,"at":)" + valueText(e.at);
                edits += R"(,"delta":[)" + valueText(e.delta[0]) + "," +
                         valueText(e.delta[1]) + "," + valueText(e.delta[2]) + "]}";
            }
        }
        field("branchEdits", edits + "]");
    }
    if (!recipe.branchSplines.empty()) {
        std::string branches = "[";
        for (const auto& branch : recipe.branchSplines) {
            if (branches.size() > 1) {
                branches += ',';
            }
            branches += R"({"id":)" + std::to_string(branch.id);
            branches += R"(,"attach":)" + valueText(branch.attach);
            branches += R"(,"radius":)" + valueText(branch.radius);
            if (branch.parent != "t") {
                branches += R"(,"parent":)" + jsonText(branch.parent);
            }
            if (branch.smooth) {
                branches += R"(,"smooth":true)";
            }
            if (branch.brush) {
                const auto& b = *branch.brush;
                branches += R"(,"brush":{"width":)" + valueText(b.width);
                branches += R"(,"taper":)" + valueText(b.taper);
                branches += R"(,"shoots":)" + std::to_string(b.shoots);
                branches += R"(,"reach":)" + valueText(b.reach);
                branches += R"(,"foliage":)" + valueText(b.foliage);
                branches += R"(,"variation":)" + std::to_string(b.variation) + "}";
            }
            branches += R"(,"points":[)";
            bool first = true;
            for (const auto& point : branch.points) {
                if (!first) {
                    branches += ',';
                }
                first = false;
                branches += "[" + valueText(point[0]) + "," + valueText(point[1]) +
                            "," + valueText(point[2]) + "]";
            }
            branches += "]}";
        }
        field("branchSplines", branches + "]");
    }
    if (recipe.meshQuality != "reference") {
        field("meshQuality", jsonText(recipe.meshQuality));
    }
#define PLANT_NUMBER(name, lo, hi, integer, initial, group) \
    if (recipe.name != initial) field(#name, valueText(recipe.name));
#define PLANT_CHOICE(name, initial, ...) \
    if (recipe.name != initial) field(#name, jsonText(recipe.name));
#include "Vegetation/PlantGrowthFields.inl"
    if (indent > 0) out += '\n';
    return out + '}';
}

} // namespace Vegetation
