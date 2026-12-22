#include "PlantCatalog.h"
#include "PlantBloom.h"
#include "PlantPath.h"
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
    int day = 0;
    f.number("seasonDay", day, 0, 365);
    if (f.input.contains("seasonDay") && f.input.at("seasonDay") != day) {
        f.reject("seasonDay", "expected a whole day from 0 to 365");
    }
    if (f.schema) {
        f.controls.back()["group"] = "Season";
    }
    if (day == 0) {
        return;
    }
    // Temperate lawn. Preserve authored colours in JSON and tint only the
    // evaluated copy, so scrubbing back to summer restores the exact preset.
    const auto ramp = [day](float first, float last) {
        const float t = std::clamp((day - first) / (last - first), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };
    const float dry = 1.0f - ramp(65, 145) * (1.0f - ramp(245, 330));
    for (auto* c : {&p.rootColor, &p.tipColor}) {
        const float green = (*c)[1];
        (*c)[0] += dry * (green * 1.12f - (*c)[0]);
        (*c)[0] = std::min((*c)[0], 1.0f);
        (*c)[1] *= 1.0f - 0.28f * dry;
        (*c)[2] += dry * (green * 0.30f - (*c)[2]);
    }
    p.bladeHeight = std::max(0.01f, p.bladeHeight * (1.0f - 0.36f * dry));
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

void describe(Fields& f, PathParams& p) {
    if (f.schema) {
        f.controls.push_back({{"name", "path"}, {"type", "path"}, {"default", p.path},
                              {"group", "Quick edit"}, {"inspector", "shape"}});
    }
    if (f.input.contains("path")) {
        const auto& raw = f.input.at("path");
        if (!raw.is_array() || raw.size() < 2 || raw.size() > 256) {
            f.reject("path", "expected 2 to 256 local points");
        } else {
            const auto initial = p.path.front();
            p.path.clear();
            for (const auto& row : raw) {
                if (!row.is_array() || (row.size() != 3 && row.size() != 6)) {
                    f.reject("path", "expected [x,y,z] or [x,y,z,nx,ny,nz]");
                    break;
                }
                auto point = initial;
                for (size_t i = 0; i < row.size(); ++i) {
                    if (!row[i].is_number()) {
                        f.reject("path", "coordinates must be numbers");
                        break;
                    }
                    point[i] = row[i].get<float>();
                }
                p.path.push_back(point);
            }
        }
    }
    f.values["path"] = p.path;
    if (p.row != PathParams::Row::None) {
        f.number("spacing", p.spacing, .12, 4);
        f.number("variation", p.variation, 0, .4);
        f.number("scatterWidth", p.scatterWidth, 0, 1);
        f.colour("tint", p.tint);
        if (p.row != PathParams::Row::Mixed) {
            f.number("width", p.width, .2, 4);
            f.number("height", p.height, .2, 4);
            return;
        }
        f.number("scale", p.scale, .2, 3);
        static const Json choices = {
            "Compact Boxwood", "Spreading Juniper", "Wild Rose", "Tall Privet",
            "Daisy", "Poppy", "Lavender", "Buttercup", "Sword Fern", "Lady Fern",
            "Maidenhair Fern", "Short Meadow", "Sparse Tall", "Flat Lawn"};
        for (size_t i = 0; i < p.sources.size(); ++i) {
            const std::string key = "plant" + std::to_string(i + 1);
            if (f.schema) {
                f.controls.push_back({{"name", key}, {"type", "choice"}, {"choices", choices},
                                      {"default", p.sources[i]}, {"group", "Quick edit"},
                                      {"inspector", "shape"}});
            }
            if (f.input.contains(key)) {
                const auto& value = f.input.at(key);
                if (std::find(choices.begin(), choices.end(), value) == choices.end()) {
                    f.reject(key, "choose a supported border plant");
                } else {
                    p.sources[i] = value.get<std::string>();
                }
            }
            f.values[key] = p.sources[i];
        }
        return;
    }
    f.number("width", p.width, .08, 3);
    if (p.ivy) {
        f.number("offset", p.offset, .01, .25);
    } else {
        f.number("height", p.height, .15, 4);
    }
    f.number("spacing", p.spacing, .03, .6);
    f.number("leafSize", p.leafSize, .015, .25);
    f.colour("leafColor", p.leafColor);
    f.colour("tipColor", p.tipColor);
}

template<class T>
T mappedPreset(T preset, const char* values) {
    const auto overrides = Json::parse(values);
    Fields fields{overrides};
    describe(fields, preset);
    return preset;
}

struct Entry {
    Json metadata;
    const char* name;
    const char* form;
    const char* version;
    std::function<void(Fields&, Recipe&, NativePlant&)> resolve;

    template<class T>
    Entry(const char* label, const char* kind, const char* revision, T preset,
          std::string (*validate)(const T&), BuildResult (*buildPlant)(const T&),
          const char* info = nullptr)
        : name(label), form(kind), version(revision) {
        if (info) {
            metadata = Json::parse(info);
        }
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
        {"Daisy", "flower", kDaisyVersion,
         flowerDaisyPreset(), validateFlowerParams, buildDaisy},
        {"Poppy", "flower", kPoppyVersion,
         flowerPoppyPreset(), validateFlowerParams, buildPoppy},
        {"Lavender", "flower", kLavenderVersion,
         flowerLavenderPreset(), validateFlowerParams, buildLavender},
        {"Buttercup", "flower", kFlowerGeneratorVersion,
         flowerButtercupPreset(), validateFlowerParams, buildFlower},
        {"Sword Fern", "fern", kFernGeneratorVersion,
         fernSwordPreset(), validateFernParams, buildFern},
        {"Lady Fern", "fern", kFernGeneratorVersion,
         fernLadyPreset(), validateFernParams, buildFern},
        {"Maidenhair Fern", "fern", kFernGeneratorVersion,
         fernMaidenhairPreset(), validateFernParams, buildFern},
#include "PlantApprox.inl"
        {"Climbing Ivy", "landscape", kIvyVersion, pathPreset(true), validatePath, buildPath},
        {"Boxwood Hedge", "landscape", kHedgeVersion, pathPreset(false), validatePath, buildPath},
        {"Privet Hedgerow", "landscape", kPrivetVersion,
         rowPreset(PathParams::Row::Privet), validatePath, buildPlantRow},
        {"Wild Rose Hedgerow", "landscape", kRoseVersion,
         rowPreset(PathParams::Row::Rose), validatePath, buildPlantRow},
        {"Mixed Border", "landscape", kBorderVersion,
         rowPreset(PathParams::Row::Mixed), validatePath, buildPlantRow},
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

const Json* nativeMetadata(const std::string& species) {
    const auto* entry = lookup(species);
    return entry && entry->metadata.is_object() ? &entry->metadata : nullptr;
}

const char* generatorFor(const std::string& species) {
    const auto* entry = lookup(species);
    return entry ? entry->version : kUpstreamRevision;
}

bool compatiblePreset(const std::string& species, const std::string& version) {
    const std::string_view current = generatorFor(species);
    const bool oldFlower = current == kLavenderVersion || current == kDaisyVersion ||
                           current == kPoppyVersion;
    return version == current ||
           (oldFlower && version == kFlowerGeneratorVersion) ||
           (current == kPlumeVersion && version == kGrassTuftGeneratorVersion) ||
           (species == "Common Lilac (Approx)" && version == kShrubGeneratorVersion);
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
        if (std::string_view(entry->form) == "grass") {
            (*schema)["groups"].push_back("Season");
        }
    }
    if (f.values.contains("seasonDay") && f.values.at("seasonDay") == 0) {
        f.values.erase("seasonDay");
    }
    native->json = f.values.dump();
    native->form = entry->form;
    next.native = std::move(native);
    recipe = std::move(next);
    field.clear();
    return {};
}

} // namespace Vegetation
