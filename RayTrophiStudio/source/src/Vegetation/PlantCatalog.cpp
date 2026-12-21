#include "PlantCatalog.h"
#include "Vegetation/FernGenerator.h"
#include "Vegetation/FlowerGenerator.h"
#include "Vegetation/GrassTuft.h"
#include "Vegetation/PttColor.h"
#include "Vegetation/ShrubGenerator.h"

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace Vegetation {
namespace {
using Json = nlohmann::json;

// A single traversal defines the inspector, accepted keys and persistent values.
struct Fields {
    const Json& input;
    Json values = Json::object();
    Json controls = Json::array();
    std::string invalid;
    std::string reason;
    bool schema = false;

    void reject(const std::string& key, const std::string& message) {
        if (reason.empty()) {
            invalid = key;
            reason = message;
        }
    }

    template<class T>
    void number(const char* key, T& target, double lo, double hi) {
        constexpr bool integer = std::is_integral_v<T>;
        if (schema) {
            const bool quick = controls.size() < 3;
            controls.push_back({{"name", key}, {"type", "number"}, {"integer", integer},
                                {"min", lo}, {"max", hi}, {"default", target},
                                {"group", quick ? "Quick edit" : "Shape"}, {"inspector", "shape"}});
        }
        double value = static_cast<double>(target);
        if (input.contains(key)) {
            const auto& raw = input.at(key);
            if (!raw.is_number() || !std::isfinite(raw.get<double>())) {
                reject(key, "expected a finite number");
                return;
            }
            value = std::clamp(raw.get<double>(), lo, hi);
            if (integer) {
                value = std::round(value);
            }
            target = static_cast<T>(value);
        }
        values[key] = value;
    }

    void colour(const char* key, std::array<float, 3>& channels) {
        constexpr char digits[] = "0123456789abcdef";
        std::string hex = "#";
        for (float c : channels) {
            const auto byte = std::lround(Ptt::linearToSrgb(std::clamp(c, 0.f, 1.f)) * 255);
            hex += digits[byte / 16];
            hex += digits[byte % 16];
        }
        if (schema) {
            controls.push_back({{"name", key}, {"type", "colour"}, {"default", hex},
                                {"group", "Colours"}, {"inspector", "material"}});
        }
        if (input.contains(key)) {
            const auto& raw = input.at(key);
            if (!raw.is_string() || !Ptt::isHexColour(raw.get_ref<const std::string&>())) {
                reject(key, "expected #rrggbb");
                return;
            }
            // Keep the exact linear preset when reopening its displayed default.
            if (raw != hex) {
                hex = raw.get<std::string>();
                const auto c = Ptt::colorFromHex(hex);
                channels = {float(c.r), float(c.g), float(c.b)};
            }
        }
        values[key] = hex;
    }
};

void describe(Fields& f, GrassTuftParams& p) {
    f.number("bladeCount", p.bladeCount, 1, 1024);
    f.number("clumpRadius", p.clumpRadius, 0.0, 2.0);
    f.number("bladeHeight", p.bladeHeight, 0.01, 5.0);
    f.number("heightVariation", p.heightVariation, 0.0, 0.9);
    f.number("bladeWidth", p.bladeWidth, 0.001, 0.5);
    f.number("widthVariation", p.widthVariation, 0.0, 0.8);
    f.number("bend", p.bend, 0.0, 2.0);
    f.number("bendVariation", p.bendVariation, 0.0, 0.9);
    f.number("tilt", p.tilt, 0.0, 1.2);
    f.number("tiltSpread", p.tiltSpread, 0.0, 0.8);
    f.number("taper", p.taper, 0.0, 1.0);
    f.colour("rootColor", p.rootColor);
    f.colour("tipColor", p.tipColor);
}

void describe(Fields& f, ShrubParams& p) {
    f.number("stemCount", p.stemCount, 1, 48);
    f.number("branchesPerStem", p.branchesPerStem, 0, 8);
    f.number("height", p.height, 0.15, 6.0);
    f.number("spread", p.spread, 0.1, 5.0);
    f.number("baseRadius", p.baseRadius, 0.0, 1.0);
    f.number("stemRadius", p.stemRadius, 0.002, 0.25);
    f.number("droop", p.droop, 0.0, 1.5);
    f.number("irregularity", p.irregularity, 0.0, 1.0);
    f.number("leafDensity", p.leafDensity, 0.1, 3.0);
    f.number("leafSize", p.leafSize, 0.015, 0.45);
    f.number("leafAspect", p.leafAspect, 0.2, 1.5);
    f.colour("barkColor", p.barkColor);
    f.colour("leafColor", p.leafColor);
    f.colour("tipColor", p.tipColor);
}

void describe(Fields& f, FlowerParams& p) {
    f.number("stemCount", p.stemCount, 1, 32);
    f.number("petalsPerHead", p.petalsPerHead, 3, 24);
    f.number("basalLeafCount", p.basalLeafCount, 0, 32);
    f.number("clumpRadius", p.clumpRadius, 0.0, 1.5);
    f.number("stemHeight", p.stemHeight, 0.05, 3.0);
    f.number("heightVariation", p.heightVariation, 0.0, 0.8);
    f.number("stemRadius", p.stemRadius, 0.001, 0.08);
    f.number("lean", p.lean, 0.0, 0.9);
    f.number("headRadius", p.headRadius, 0.01, 0.45);
    f.number("petalWidth", p.petalWidth, 0.003, 0.25);
    f.number("petalCup", p.petalCup, -0.6, 0.8);
    f.number("centerRadius", p.centerRadius, 0.002, 0.2);
    f.number("leafLength", p.leafLength, 0.02, 1.2);
    f.number("leafWidth", p.leafWidth, 0.005, 0.35);
    f.colour("stemColor", p.stemColor);
    f.colour("leafColor", p.leafColor);
    f.colour("petalColor", p.petalColor);
    f.colour("centerColor", p.centerColor);
}

void describe(Fields& f, FernParams& p) {
    f.number("frondCount", p.frondCount, 1, 36);
    f.number("pinnaePairs", p.pinnaePairs, 2, 32);
    f.number("clumpRadius", p.clumpRadius, 0.0, 0.5);
    f.number("frondLength", p.frondLength, 0.1, 3.5);
    f.number("lengthVariation", p.lengthVariation, 0.0, 0.75);
    f.number("frondWidth", p.frondWidth, 0.03, 1.2);
    f.number("pitch", p.pitch, 0.15, 1.45);
    f.number("arch", p.arch, 0.0, 2.0);
    f.number("stemRadius", p.stemRadius, 0.001, 0.04);
    f.number("leafletTilt", p.leafletTilt, -0.5, 0.8);
    f.colour("stemColor", p.stemColor);
    f.colour("baseColor", p.baseColor);
    f.colour("tipColor", p.tipColor);
}

struct Entry {
    const char* name;
    const char* form;
    const char* version;
    std::function<void(Fields&, Recipe&, NativePlant&)> resolve;

    template<class T>
    Entry(const char* label, const char* kind, const char* revision, T preset,
          std::string (*validate)(const T&), BuildResult (*buildPlant)(const T&))
        : name(label), form(kind), version(revision) {
        resolve = [preset, validate, buildPlant](Fields& f, Recipe& recipe, NativePlant& native) {
            auto p = preset;
            f.number("seed", p.seed, 0, 999999);
            describe(f, p);
            using Detail = decltype(p.detail);
            p.detail = recipe.meshQuality == "scatter" ? Detail::Low : Detail::High;
            const auto error = validate(p);
            if (!error.empty()) {
                f.reject(error.substr(0, error.find(':')), error);
            }
            recipe.seed = double(p.seed);
            native.generate = [p, buildPlant] { return buildPlant(p); };
        };
    }
};

const std::vector<Entry>& entries() {
    static const std::vector<Entry> list = {
        {"Flat Lawn", "grass", kGrassTuftGeneratorVersion,
         grassTuftFlatLawnPreset(), validateGrassTuftParams, buildGrassTuft},
        {"Short Meadow", "grass", kGrassTuftGeneratorVersion,
         grassTuftShortMeadowPreset(), validateGrassTuftParams, buildGrassTuft},
        {"Sparse Tall", "grass", kGrassTuftGeneratorVersion,
         grassTuftSparseTallPreset(), validateGrassTuftParams, buildGrassTuft},
        {"Compact Boxwood", "shrub", kShrubGeneratorVersion,
         shrubCompactBoxwoodPreset(), validateShrubParams, buildShrub},
        {"Spreading Juniper", "shrub", kShrubGeneratorVersion,
         shrubSpreadingJuniperPreset(), validateShrubParams, buildShrub},
        {"Wild Rose", "shrub", kShrubGeneratorVersion,
         shrubWildRosePreset(), validateShrubParams, buildShrub},
        {"Tall Privet", "shrub", kShrubGeneratorVersion,
         shrubTallPrivetPreset(), validateShrubParams, buildShrub},
        {"Daisy", "flower", kFlowerGeneratorVersion,
         flowerDaisyPreset(), validateFlowerParams, buildFlower},
        {"Poppy", "flower", kFlowerGeneratorVersion,
         flowerPoppyPreset(), validateFlowerParams, buildFlower},
        {"Lavender", "flower", kFlowerGeneratorVersion,
         flowerLavenderPreset(), validateFlowerParams, buildFlower},
        {"Buttercup", "flower", kFlowerGeneratorVersion,
         flowerButtercupPreset(), validateFlowerParams, buildFlower},
        {"Sword Fern", "fern", kFernGeneratorVersion,
         fernSwordPreset(), validateFernParams, buildFern},
        {"Lady Fern", "fern", kFernGeneratorVersion,
         fernLadyPreset(), validateFernParams, buildFern},
        {"Maidenhair Fern", "fern", kFernGeneratorVersion,
         fernMaidenhairPreset(), validateFernParams, buildFern},
    };
    return list;
}

const Entry* lookup(const std::string& species) {
    for (const auto& entry : entries()) {
        if (entry.name == species) {
            return &entry;
        }
    }
    return nullptr;
}
} // namespace

const std::vector<std::string>& catalogNames() {
    static const auto names = [] {
        auto list = speciesNames();
        for (const auto& entry : entries()) {
            list.emplace_back(entry.name);
        }
        return list;
    }();
    return names;
}

const char* nativeForm(const std::string& species) {
    const auto* entry = lookup(species);
    return entry ? entry->form : nullptr;
}

const char* generatorFor(const std::string& species) {
    const auto* entry = lookup(species);
    return entry ? entry->version : kUpstreamRevision;
}

std::string resolveNative(const std::string& species, const Json& parameters,
                          Recipe& recipe, std::string& field, Json* schema) {
    const auto* entry = lookup(species);
    field = "species";
    if (!entry || (parameters.contains("species") && parameters.at("species") != species)) {
        return "expected a matching native species";
    }
    if (!parameters.is_object()) {
        field = "parameters";
        return "expected an object";
    }
    Recipe next;
    next.species = species;
    Fields f{parameters};
    f.schema = schema != nullptr;
    f.values["species"] = species;
    if (parameters.contains("meshQuality")) {
        const auto& quality = parameters.at("meshQuality");
        if (quality != "reference" && quality != "scatter") {
            field = "meshQuality";
            return "choose reference or scatter";
        }
        next.meshQuality = quality.get<std::string>();
    }
    f.values["meshQuality"] = next.meshQuality;
    auto native = std::make_shared<NativePlant>();
    entry->resolve(f, next, *native);
    if (!f.reason.empty()) {
        field = f.invalid;
        return f.reason;
    }
    for (auto it = parameters.begin(); it != parameters.end(); ++it) {
        if (!f.values.contains(it.key())) {
            field = it.key();
            return "unsupported for " + species + ". See vegetation.parameters.";
        }
    }
    if (schema) {
        f.controls.push_back({{"name", "meshQuality"}, {"type", "choice"},
                              {"default", "reference"}, {"choices", {"reference", "scatter"}},
                              {"group", "Quick edit"}, {"inspector", "shape"}});
        *schema = {{"species", species}, {"growth_form", entry->form},
                   {"generator", entry->version}, {"groups", {"Quick edit", "Shape", "Colours"}},
                   {"parameters", std::move(f.controls)}};
    }
    native->json = f.values.dump();
    native->form = entry->form;
    next.native = std::move(native);
    recipe = std::move(next);
    field.clear();
    return {};
}

} // namespace Vegetation
