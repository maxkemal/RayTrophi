#include "AuthoringKit.h"
#include "Fauna/CreatureRecipe.h"
#include "LiveWorld/EntityKey.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace Fauna::Authoring {
namespace {

using Json = nlohmann::json;
using Kit::Point;

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDegToRad = kPi / 180.0f;

struct Quat {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;

    void store(float* dst) const {
        dst[0] = x;
        dst[1] = y;
        dst[2] = z;
        dst[3] = w;
    }
};

Quat normalizeQuat(Quat q) {
    const float len = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (!(len > 1e-8f)) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    const float inv = 1.0f / len;
    return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}

Quat mulQuat(Quat a, Quat b) {
    return normalizeQuat({
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    });
}

Quat axisAngle(Point axis, float radians) {
    const Point n = Kit::unit(axis);
    if (Kit::dot(n, n) < 0.5f) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    const float half = radians * 0.5f;
    const float s = std::sin(half);
    return normalizeQuat({n.x * s, n.y * s, n.z * s, std::cos(half)});
}

Quat eulerXYZ(float rxDeg, float ryDeg, float rzDeg) {
    const Quat qx = axisAngle({1.0f, 0.0f, 0.0f}, rxDeg * kDegToRad);
    const Quat qy = axisAngle({0.0f, 1.0f, 0.0f}, ryDeg * kDegToRad);
    const Quat qz = axisAngle({0.0f, 0.0f, 1.0f}, rzDeg * kDegToRad);
    return mulQuat(qz, mulQuat(qy, qx));
}

float lerpF(float a, float b, float t) {
    return a + (b - a) * t;
}

uint8_t toByte(float v) {
    return static_cast<uint8_t>(std::round(std::clamp(v, 0.0f, 1.0f) * 255.0f));
}

struct FishParams {
    float length = 0.34f;
    float depthRatio = 0.26f;
    float widthRatio = 0.14f;
    float dorsalArch = 0.25f;
    float snoutTaper = 0.50f;
    float peduncleRatio = 0.24f;
    float eyeScale = 0.18f;

    float dorsalHeight = 0.16f;
    float dorsalLength = 0.28f;
    float dorsalPos = 0.05f;
    float tailSpan = 0.26f;
    float tailLength = 0.20f;
    float tailFork = 0.45f;
    float pectoralSize = 0.16f;
    float pelvicSize = 0.10f;
    float analSize = 0.11f;

    std::string pattern = "scales";
    std::array<float, 3> dorsalColor{0.36f, 0.34f, 0.22f};
    std::array<float, 3> bellyColor{0.78f, 0.74f, 0.60f};
    std::array<float, 3> accentColor{0.62f, 0.22f, 0.12f};
    std::array<float, 3> finColor{0.34f, 0.26f, 0.18f};
    float finOpacity = 0.44f;
    float roughness = 0.26f;

    float swimHz = 4.0f;
    float waveAmpDeg = 18.0f;
    float waveCycles = 0.85f;
};

const std::vector<std::string>& fishPresets() {
    static const std::vector<std::string> list{
        "carp", "trout", "minnow", "perch", "pike", "tropical"
    };
    return list;
}

const std::vector<Parameter>& fishParameters() {
    using T = Parameter::Type;
    static const std::vector<Parameter> list{
        {"length", "Body Length", "Body", "m", T::Number, 0.34, 0.04, 1.60, {}},
        {"depth_ratio", "Body Depth", "Body", "", T::Number, 0.26, 0.10, 0.65, {}},
        {"width_ratio", "Body Width", "Body", "", T::Number, 0.14, 0.05, 0.30, {}},
        {"dorsal_arch", "Dorsal Arch", "Body", "", T::Number, 0.25, -0.15, 0.65, {}},
        {"snout_taper", "Snout Taper", "Head", "", T::Number, 0.50, 0.15, 0.90, {}},
        {"peduncle_ratio", "Tail Wrist", "Body", "", T::Number, 0.24, 0.10, 0.45, {}},
        {"eye_scale", "Eye Scale", "Head", "", T::Number, 0.18, 0.08, 0.36, {}},

        {"dorsal_height", "Dorsal Fin Height", "Wings", "", T::Number, 0.16, 0.04, 0.45, {}},
        {"dorsal_length", "Dorsal Fin Length", "Wings", "", T::Number, 0.28, 0.08, 0.55, {}},
        {"dorsal_pos", "Dorsal Fin Position", "Wings", "", T::Number, 0.05, -0.35, 0.25, {}},
        {"tail_span", "Tail Fin Span", "Wings", "", T::Number, 0.26, 0.12, 0.55, {}},
        {"tail_length", "Tail Fin Length", "Wings", "", T::Number, 0.20, 0.10, 0.40, {}},
        {"tail_fork", "Tail Fork Depth", "Wings", "", T::Number, 0.45, 0.0, 0.85, {}},
        {"pectoral_size", "Pectoral Fin Size", "Wings", "", T::Number, 0.16, 0.05, 0.36, {}},
        {"pelvic_size", "Pelvic Fin Size", "Wings", "", T::Number, 0.10, 0.03, 0.26, {}},
        {"anal_size", "Anal Fin Size", "Wings", "", T::Number, 0.11, 0.03, 0.28, {}},

        {"pattern", "Pattern", "Coat", "", T::Choice, "scales", 0.0, 1.0,
         {"scales", "spots", "bars", "tropical"}},
        {"dorsal_color", "Dorsal Colour", "Coat", "", T::Colour,
         Json::array({0.36, 0.34, 0.22}), 0.0, 1.0, {}},
        {"belly_color", "Belly Colour", "Coat", "", T::Colour,
         Json::array({0.78, 0.74, 0.60}), 0.0, 1.0, {}},
        {"accent_color", "Accent Colour", "Coat", "", T::Colour,
         Json::array({0.62, 0.22, 0.12}), 0.0, 1.0, {}},
        {"fin_color", "Fin Colour", "Coat", "", T::Colour,
         Json::array({0.34, 0.26, 0.18}), 0.0, 1.0, {}},
        {"fin_opacity", "Fin Membrane Opacity", "Coat", "", T::Number, 0.44, 0.15, 0.85, {}},
        {"roughness", "Roughness", "Coat", "", T::Number, 0.26, 0.10, 0.65, {}},

        {"swim_hz", "Tail Beat Rate", "Motion", "Hz", T::Number, 4.0, 1.2, 12.0, {}},
        {"wave_amp_deg", "Spine Wave Angle", "Motion", "deg", T::Number, 18.0, 6.0, 36.0, {}},
        {"wave_cycles", "Spine Wave Cycles", "Motion", "", T::Number, 0.85, 0.45, 1.50, {}}
    };
    return list;
}

Json presetOverrides(const std::string& preset) {
    if (preset.empty() || preset == "carp") {
        return {
            {"length", 0.48}, {"depth_ratio", 0.30}, {"width_ratio", 0.16},
            {"dorsal_arch", 0.36}, {"snout_taper", 0.42}, {"peduncle_ratio", 0.28},
            {"eye_scale", 0.16}, {"dorsal_height", 0.15}, {"dorsal_length", 0.38},
            {"dorsal_pos", 0.02}, {"tail_span", 0.28}, {"tail_length", 0.20},
            {"tail_fork", 0.38}, {"pectoral_size", 0.17}, {"pelvic_size", 0.12},
            {"anal_size", 0.12}, {"pattern", "scales"},
            {"dorsal_color", {0.46, 0.36, 0.20}}, {"belly_color", {0.78, 0.68, 0.48}},
            {"accent_color", {0.58, 0.42, 0.18}}, {"fin_color", {0.38, 0.24, 0.14}},
            {"fin_opacity", 0.48}, {"roughness", 0.24}, {"swim_hz", 3.2},
            {"wave_amp_deg", 17.0}, {"wave_cycles", 0.80}
        };
    }
    if (preset == "trout") {
        return {
            {"length", 0.34}, {"depth_ratio", 0.23}, {"width_ratio", 0.13},
            {"dorsal_arch", 0.18}, {"snout_taper", 0.56}, {"peduncle_ratio", 0.24},
            {"eye_scale", 0.18}, {"dorsal_height", 0.14}, {"dorsal_length", 0.18},
            {"dorsal_pos", 0.02}, {"tail_span", 0.24}, {"tail_length", 0.18},
            {"tail_fork", 0.22}, {"pectoral_size", 0.15}, {"pelvic_size", 0.10},
            {"anal_size", 0.10}, {"pattern", "spots"},
            {"dorsal_color", {0.34, 0.33, 0.21}}, {"belly_color", {0.78, 0.74, 0.60}},
            {"accent_color", {0.68, 0.22, 0.12}}, {"fin_color", {0.30, 0.24, 0.16}},
            {"fin_opacity", 0.42}, {"roughness", 0.22}, {"swim_hz", 4.2},
            {"wave_amp_deg", 19.0}, {"wave_cycles", 0.90}
        };
    }
    if (preset == "minnow") {
        return {
            {"length", 0.09}, {"depth_ratio", 0.22}, {"width_ratio", 0.12},
            {"dorsal_arch", 0.14}, {"snout_taper", 0.52}, {"peduncle_ratio", 0.22},
            {"eye_scale", 0.24}, {"dorsal_height", 0.13}, {"dorsal_length", 0.15},
            {"dorsal_pos", -0.02}, {"tail_span", 0.25}, {"tail_length", 0.20},
            {"tail_fork", 0.56}, {"pectoral_size", 0.14}, {"pelvic_size", 0.09},
            {"anal_size", 0.09}, {"pattern", "scales"},
            {"dorsal_color", {0.42, 0.48, 0.44}}, {"belly_color", {0.86, 0.89, 0.87}},
            {"accent_color", {0.30, 0.36, 0.34}}, {"fin_color", {0.44, 0.46, 0.44}},
            {"fin_opacity", 0.34}, {"roughness", 0.20}, {"swim_hz", 6.5},
            {"wave_amp_deg", 22.0}, {"wave_cycles", 0.95}
        };
    }
    if (preset == "perch") {
        return {
            {"length", 0.28}, {"depth_ratio", 0.33}, {"width_ratio", 0.15},
            {"dorsal_arch", 0.42}, {"snout_taper", 0.48}, {"peduncle_ratio", 0.25},
            {"eye_scale", 0.20}, {"dorsal_height", 0.20}, {"dorsal_length", 0.40},
            {"dorsal_pos", 0.08}, {"tail_span", 0.26}, {"tail_length", 0.19},
            {"tail_fork", 0.34}, {"pectoral_size", 0.16}, {"pelvic_size", 0.13},
            {"anal_size", 0.12}, {"pattern", "bars"},
            {"dorsal_color", {0.24, 0.36, 0.22}}, {"belly_color", {0.82, 0.80, 0.66}},
            {"accent_color", {0.10, 0.14, 0.10}}, {"fin_color", {0.72, 0.24, 0.14}},
            {"fin_opacity", 0.50}, {"roughness", 0.26}, {"swim_hz", 4.0},
            {"wave_amp_deg", 18.0}, {"wave_cycles", 0.85}
        };
    }
    if (preset == "pike") {
        return {
            {"length", 0.72}, {"depth_ratio", 0.15}, {"width_ratio", 0.10},
            {"dorsal_arch", 0.04}, {"snout_taper", 0.78}, {"peduncle_ratio", 0.20},
            {"eye_scale", 0.15}, {"dorsal_height", 0.11}, {"dorsal_length", 0.16},
            {"dorsal_pos", -0.26}, {"tail_span", 0.22}, {"tail_length", 0.18},
            {"tail_fork", 0.52}, {"pectoral_size", 0.12}, {"pelvic_size", 0.09},
            {"anal_size", 0.11}, {"pattern", "bars"},
            {"dorsal_color", {0.22, 0.32, 0.20}}, {"belly_color", {0.78, 0.78, 0.68}},
            {"accent_color", {0.56, 0.62, 0.40}}, {"fin_color", {0.42, 0.32, 0.20}},
            {"fin_opacity", 0.44}, {"roughness", 0.24}, {"swim_hz", 3.6},
            {"wave_amp_deg", 16.0}, {"wave_cycles", 1.05}
        };
    }
    if (preset == "tropical") {
        return {
            {"length", 0.08}, {"depth_ratio", 0.48}, {"width_ratio", 0.12},
            {"dorsal_arch", 0.45}, {"snout_taper", 0.38}, {"peduncle_ratio", 0.26},
            {"eye_scale", 0.28}, {"dorsal_height", 0.28}, {"dorsal_length", 0.42},
            {"dorsal_pos", 0.04}, {"tail_span", 0.36}, {"tail_length", 0.26},
            {"tail_fork", 0.18}, {"pectoral_size", 0.22}, {"pelvic_size", 0.16},
            {"anal_size", 0.18}, {"pattern", "tropical"},
            {"dorsal_color", {0.10, 0.52, 0.86}}, {"belly_color", {0.96, 0.76, 0.14}},
            {"accent_color", {0.94, 0.34, 0.10}}, {"fin_color", {0.96, 0.82, 0.20}},
            {"fin_opacity", 0.40}, {"roughness", 0.20}, {"swim_hz", 5.8},
            {"wave_amp_deg", 20.0}, {"wave_cycles", 0.80}
        };
    }
    return Json::object();
}

bool validParamValue(const Parameter& p, const Json& value) {
    using T = Parameter::Type;
    switch (p.type) {
    case T::Toggle:
        return value.is_boolean();
    case T::Choice:
        return value.is_string() &&
               std::find(p.choices.begin(), p.choices.end(),
                         value.get_ref<const std::string&>()) != p.choices.end();
    case T::Colour:
        return value.is_array() && value.size() == 3 &&
               std::all_of(value.begin(), value.end(), [](const Json& c) {
                   return c.is_number() && std::isfinite(c.get<double>()) &&
                          c.get<double>() >= 0.0 && c.get<double>() <= 1.0;
               });
    case T::Integer:
        if (!value.is_number_integer()) {
            return false;
        }
        [[fallthrough]];
    case T::Number:
        return value.is_number() && std::isfinite(value.get<double>()) &&
               value.get<double>() >= p.low && value.get<double>() <= p.high;
    }
    return false;
}

bool isKnownPreset(const std::string& name) {
    const auto& presets = fishPresets();
    return std::find(presets.begin(), presets.end(), name) != presets.end();
}

bool resolveParams(const Recipe& recipe, FishParams& out, std::string& error) {
    if (recipe.plan != BodyPlan::Fish) {
        error = "plan";
        return false;
    }
    const std::string basePreset = recipe.preset.empty() ? "carp" : recipe.preset;
    if (!isKnownPreset(basePreset)) {
        error = "preset";
        return false;
    }

    const auto& schema = fishParameters();
    Json baseDefaults = Json::object();
    for (const auto& p : schema) {
        baseDefaults[p.id] = p.fallback;
    }
    auto applyPresetMap = [&](const std::string& preset) {
        Json full = baseDefaults;
        const Json overrides = presetOverrides(preset);
        for (const auto& [k, v] : overrides.items()) {
            full[k] = v;
        }
        return full;
    };

    Json resolved = applyPresetMap(basePreset);

    if (!recipe.mix.is_null()) {
        if (!recipe.mix.is_object()) {
            error = "mix";
            return false;
        }
        if (!recipe.mix.empty()) {
            double totalMix = 0.0;
            std::vector<std::pair<std::string, double>> weights;
            for (const auto& [k, v] : recipe.mix.items()) {
                if (!isKnownPreset(k)) {
                    error = "mix." + k;
                    return false;
                }
                if (!v.is_number() || !std::isfinite(v.get<double>()) ||
                    v.get<double>() < 0.0 || v.get<double>() > 1.0) {
                    error = "mix." + k;
                    return false;
                }
                totalMix += v.get<double>();
                weights.emplace_back(k, v.get<double>());
            }
            if (totalMix > 1.0001) {
                error = "mix";
                return false;
            }
            const double baseW = (std::max)(0.0, 1.0 - totalMix);
            Json blended = resolved;
            for (const auto& p : schema) {
                if (p.type == Parameter::Type::Number) {
                    double acc = resolved[p.id].get<double>() * baseW;
                    for (const auto& [k, w] : weights) {
                        const Json other = applyPresetMap(k);
                        acc += other[p.id].get<double>() * w;
                    }
                    blended[p.id] = std::clamp(acc, p.low, p.high);
                } else if (p.type == Parameter::Type::Colour) {
                    std::array<double, 3> acc{0.0, 0.0, 0.0};
                    for (size_t c = 0; c < 3; ++c) {
                        acc[c] = resolved[p.id][c].get<double>() * baseW;
                    }
                    for (const auto& [k, w] : weights) {
                        const Json other = applyPresetMap(k);
                        for (size_t c = 0; c < 3; ++c) {
                            acc[c] += other[p.id][c].get<double>() * w;
                        }
                    }
                    blended[p.id] = Json::array({
                        std::clamp(acc[0], 0.0, 1.0),
                        std::clamp(acc[1], 0.0, 1.0),
                        std::clamp(acc[2], 0.0, 1.0)
                    });
                }
            }
            resolved = std::move(blended);
        }
    }

    if (!recipe.params.is_null()) {
        if (!recipe.params.is_object()) {
            error = "params";
            return false;
        }
        for (const auto& [key, val] : recipe.params.items()) {
            const auto it = std::find_if(schema.begin(), schema.end(),
                                         [&](const Parameter& p) { return p.id == key; });
            if (it == schema.end() || !validParamValue(*it, val)) {
                error = "params." + key;
                return false;
            }
            resolved[key] = val;
        }
    }

    FishParams p;
    p.length = resolved["length"].get<float>();
    p.depthRatio = resolved["depth_ratio"].get<float>();
    p.widthRatio = resolved["width_ratio"].get<float>();
    p.dorsalArch = resolved["dorsal_arch"].get<float>();
    p.snoutTaper = resolved["snout_taper"].get<float>();
    p.peduncleRatio = resolved["peduncle_ratio"].get<float>();
    p.eyeScale = resolved["eye_scale"].get<float>();

    p.dorsalHeight = resolved["dorsal_height"].get<float>();
    p.dorsalLength = resolved["dorsal_length"].get<float>();
    p.dorsalPos = resolved["dorsal_pos"].get<float>();
    p.tailSpan = resolved["tail_span"].get<float>();
    p.tailLength = resolved["tail_length"].get<float>();
    p.tailFork = resolved["tail_fork"].get<float>();
    p.pectoralSize = resolved["pectoral_size"].get<float>();
    p.pelvicSize = resolved["pelvic_size"].get<float>();
    p.analSize = resolved["anal_size"].get<float>();

    p.pattern = resolved["pattern"].get<std::string>();
    for (size_t c = 0; c < 3; ++c) {
        p.dorsalColor[c] = resolved["dorsal_color"][c].get<float>();
        p.bellyColor[c] = resolved["belly_color"][c].get<float>();
        p.accentColor[c] = resolved["accent_color"][c].get<float>();
        p.finColor[c] = resolved["fin_color"][c].get<float>();
    }
    p.finOpacity = resolved["fin_opacity"].get<float>();
    p.roughness = resolved["roughness"].get<float>();

    p.swimHz = resolved["swim_hz"].get<float>();
    p.waveAmpDeg = resolved["wave_amp_deg"].get<float>();
    p.waveCycles = resolved["wave_cycles"].get<float>();

    out = std::move(p);
    return true;
}

uint32_t addVert(Level& level, Point pos, Point normal, float u, float v,
                 uint16_t b0, float w0, uint16_t b1, float w1, float lightThrough) {
    auto& vert = level.vertices.emplace_back();
    pos.store(vert.position);
    Point n = Kit::unit(normal);
    if (Kit::dot(n, n) < 0.5f) {
        n = {0.0f, 1.0f, 0.0f};
    }
    n.store(vert.normal);
    vert.uv[0] = u;
    vert.uv[1] = v;
    vert.furMetres = 0.0f;
    vert.lightThrough = std::clamp(lightThrough, 0.0f, 1.0f);
    const float sum = w0 + w1;
    if (sum > 1e-6f && w1 > 1e-5f && b1 != b0) {
        vert.joint[0] = b0;
        vert.weight[0] = w0 / sum;
        vert.joint[1] = b1;
        vert.weight[1] = w1 / sum;
    } else {
        vert.joint[0] = b0;
        vert.weight[0] = 1.0f;
    }
    return static_cast<uint32_t>(level.vertices.size() - 1);
}

struct FishRig {
    uint16_t root = 0;
    uint16_t head = 0;
    uint16_t spineMid = 0;
    uint16_t spineRear = 0;
    uint16_t tailBase = 0;
    uint16_t tailFin = 0;
    uint16_t pectoral[2]{0, 0};

    float bodyLen = 0.0f;
    float halfBody = 0.0f;
    float maxDepth = 0.0f;
    float maxWidth = 0.0f;
    std::array<float, 5> spineZ{}; // head, root, mid, rear, tailBase
};

FishRig buildRig(const FishParams& p, CreatureSource& src) {
    FishRig r;
    // Centred on origin: nose at +halfBody, peduncle at -halfBody, tail fin extends further -Z.
    r.bodyLen = p.length * (1.0f - p.tailLength * 0.65f);
    r.halfBody = r.bodyLen * 0.5f;
    r.maxDepth = p.length * p.depthRatio;
    r.maxWidth = p.length * p.widthRatio;

    const float zRoot = r.bodyLen * 0.10f;
    const float zHead = r.bodyLen * 0.28f;
    const float zMid = -r.bodyLen * 0.12f;
    const float zRear = -r.bodyLen * 0.32f;
    const float zTail = -r.halfBody;

    r.spineZ = {zHead, zRoot, zMid, zRear, zTail};

    r.root = Kit::joint(src, "root", -1, {0.0f, 0.0f, zRoot}, "root");
    r.head = Kit::joint(src, "head", r.root, {0.0f, 0.0f, zHead - zRoot}, "head");
    r.spineMid = Kit::joint(src, "spine_mid", r.root, {0.0f, 0.0f, zMid - zRoot}, "spine.mid");
    r.spineRear = Kit::joint(src, "spine_rear", r.spineMid, {0.0f, 0.0f, zRear - zMid}, "spine.rear");
    r.tailBase = Kit::joint(src, "tail_base", r.spineRear, {0.0f, 0.0f, zTail - zRear}, "tail.base");
    r.tailFin = Kit::joint(src, "tail_fin", r.tailBase,
                           {0.0f, 0.0f, -p.length * p.tailLength * 0.45f}, "tail.tip");

    const float pecX = r.maxWidth * 0.42f;
    const float pecY = -r.maxDepth * 0.22f;
    const float pecZ = r.bodyLen * 0.16f - zRoot;
    r.pectoral[0] = Kit::joint(src, "pectoral.L", r.root, {pecX, pecY, pecZ}, "left_pectoral");
    r.pectoral[1] = Kit::joint(src, "pectoral.R", r.root, {-pecX, pecY, pecZ}, "right_pectoral");
    return r;
}

void spineWeights(const FishRig& r, float z, uint16_t& b0, uint16_t& b1, float& w1) {
    const std::array<uint16_t, 5> joints{r.head, r.root, r.spineMid, r.spineRear, r.tailBase};
    if (z >= r.spineZ[0]) {
        b0 = joints[0];
        b1 = joints[0];
        w1 = 0.0f;
        return;
    }
    for (size_t i = 0; i + 1 < joints.size(); ++i) {
        if (z <= r.spineZ[i] && z >= r.spineZ[i + 1]) {
            const float span = (std::max)(r.spineZ[i] - r.spineZ[i + 1], 1e-5f);
            b0 = joints[i];
            b1 = joints[i + 1];
            w1 = std::clamp((r.spineZ[i] - z) / span, 0.0f, 1.0f);
            return;
        }
    }
    b0 = r.tailBase;
    b1 = r.tailFin;
    w1 = 0.25f;
}

// Evaluate body half-width, top Y, bottom Y at normalized t in [0=nose, 1=peduncle].
void bodyProfile(const FishParams& p, const FishRig& r, float t,
                 float& halfW, float& yTop, float& yBot) {
    const float tc = std::clamp(t, 0.0f, 1.0f);
    // Smooth fuselage envelope peaking around t = 0.34, tapering to snout and tail wrist.
    const float frontCurve = std::pow(std::sin(std::clamp(tc / 0.36f, 0.0f, 1.0f) * (kPi * 0.5f)),
                                      0.55f + 0.55f * p.snoutTaper);
    const float rearT = std::clamp((tc - 0.36f) / 0.64f, 0.0f, 1.0f);
    const float rearCurve = lerpF(1.0f, p.peduncleRatio, std::pow(rearT, 1.35f));
    const float env = (tc < 0.36f) ? frontCurve : rearCurve;

    halfW = (std::max)(p.length * 0.004f, r.maxWidth * 0.5f * env);
    const float halfH = (std::max)(p.length * 0.005f, r.maxDepth * 0.5f * env);
    const float arch = r.maxDepth * 0.18f * p.dorsalArch * std::sin(tc * kPi);
    yTop = halfH + arch;
    yBot = -halfH + arch * 0.25f;
}

void addFinQuadGrid(Level& level, uint32_t mat, uint16_t b0, uint16_t b1,
                    const std::vector<Point>& rootEdge, const std::vector<Point>& tipEdge,
                    bool doubleSided, float lightThrough) {
    const size_t n = rootEdge.size();
    if (n < 2 || tipEdge.size() != n) {
        return;
    }
    const int passes = doubleSided ? 2 : 1;
    for (int side = 0; side < passes; ++side) {
        const auto base = static_cast<uint32_t>(level.vertices.size());
        for (size_t i = 0; i < n; ++i) {
            const float u = float(i) / float(n - 1);
            const Point tangent = (i + 1 < n) ? (rootEdge[i + 1] - rootEdge[i])
                                              : (rootEdge[i] - rootEdge[i - 1]);
            const Point outDir = tipEdge[i] - rootEdge[i];
            Point norm = Kit::unit(Kit::cross(tangent, outDir));
            if (Kit::dot(norm, norm) < 0.5f) {
                norm = {1.0f, 0.0f, 0.0f};
            }
            if (side == 1) {
                norm = norm * -1.0f;
            }
            const Point eps = norm * 0.00025f;
            addVert(level, rootEdge[i] + eps, norm,
                    lerpF(0.52f, 0.98f, u), 0.04f, b0, 1.0f, b1, 0.0f, lightThrough);
            addVert(level, tipEdge[i] + eps, norm,
                    lerpF(0.52f, 0.98f, u), 0.46f, b0, 0.35f, b1, 0.65f, lightThrough);
        }
        for (size_t i = 0; i + 1 < n; ++i) {
            const uint32_t r0 = base + uint32_t(i * 2);
            const uint32_t t0 = r0 + 1;
            const uint32_t r1 = r0 + 2;
            const uint32_t t1 = r0 + 3;
            if (side == 0) {
                Kit::triangle(level, mat, r0, r1, t1);
                Kit::triangle(level, mat, r0, t1, t0);
            } else {
                Kit::triangle(level, mat, r0, t1, r1);
                Kit::triangle(level, mat, r0, t0, t1);
            }
        }
    }
}

void buildLevelMesh(const FishParams& p, const FishRig& r, int lod, Level& level) {
    const uint32_t bodyMat = 0;
    const uint32_t eyeMat = 1;
    const uint32_t finMat = 2;

    // 1. Closed streamlined body fuselage.
    // Triangle counts: LOD0 ~800 body + fins/eyes ~1400 total (<= 4000),
    //                  LOD1 ~220 body + fins ~380 total (<= 600),
    //                  LOD2 ~24 body + 8 tail + 4 dorsal = 36 tris (<= 60!).
    const unsigned rings = (lod == 0) ? 18u : ((lod == 1) ? 9u : 4u);
    const unsigned sides = (lod == 0) ? 16u : ((lod == 1) ? 8u : 4u);

    std::vector<uint32_t> ringStart(rings, 0);
    for (unsigned k = 0; k < rings; ++k) {
        const float t = float(k) / float(rings - 1);
        const float z = lerpF(r.halfBody, -r.halfBody, t);
        float hw = 0.0f, yTop = 0.0f, yBot = 0.0f;
        bodyProfile(p, r, t, hw, yTop, yBot);
        const float yMid = 0.5f * (yTop + yBot);
        const float hh = (std::max)(p.length * 0.004f, 0.5f * (yTop - yBot));

        uint16_t b0 = 0, b1 = 0;
        float w1 = 0.0f;
        spineWeights(r, z, b0, b1, w1);

        ringStart[k] = static_cast<uint32_t>(level.vertices.size());
        for (unsigned s = 0; s <= sides; ++s) {
            const float u = float(s) / float(sides);
            const float ang = (s == sides) ? 0.0f : 2.0f * kPi * u;
            // ang = 0 -> top (dorsal), pi/2 -> left (+X), pi -> bottom (belly).
            const float ca = std::cos(ang);
            const float sa = std::sin(ang);
            // Slightly sharper dorsal ridge than rounded belly.
            const float pinch = (ca > 0.0f) ? (1.0f - 0.16f * ca) : 1.0f;
            const Point pos{sa * hw * pinch, yMid + ca * hh, z};
            const Point norm{sa / hw, ca / hh, (t < 0.15f) ? 0.35f : 0.0f};
            // Body atlas region: u in [0.02, 0.48] (v along length, u dorsal->belly).
            const float dorsalToBelly = 0.5f - 0.5f * ca; // 0 dorsal, 1 belly
            addVert(level, pos, norm,
                    lerpF(0.02f, 0.48f, dorsalToBelly), lerpF(0.02f, 0.98f, t),
                    b0, 1.0f - w1, b1, w1, 0.0f);
        }
    }
    for (unsigned k = 0; k + 1 < rings; ++k) {
        for (unsigned s = 0; s < sides; ++s) {
            const uint32_t a0 = ringStart[k] + s;
            const uint32_t a1 = a0 + 1;
            const uint32_t b0 = ringStart[k + 1] + s;
            const uint32_t b1 = b0 + 1;
            Kit::triangle(level, bodyMat, a0, b1, a1);
            Kit::triangle(level, bodyMat, a0, b0, b1);
        }
    }
    // Cap nose and peduncle for a closed mesh.
    {
        float hw = 0.0f, yt = 0.0f, yb = 0.0f;
        bodyProfile(p, r, 0.0f, hw, yt, yb);
        const uint32_t nose = addVert(level, {0.0f, 0.5f * (yt + yb), r.halfBody + p.length * 0.008f},
                                      {0.0f, 0.0f, 1.0f}, 0.25f, 0.02f, r.head, 1.0f, r.head, 0.0f, 0.0f);
        for (unsigned s = 0; s < sides; ++s) {
            Kit::triangle(level, bodyMat, nose, ringStart[0] + s, ringStart[0] + s + 1);
        }
        bodyProfile(p, r, 1.0f, hw, yt, yb);
        const uint32_t end = addVert(level, {0.0f, 0.5f * (yt + yb), -r.halfBody - p.length * 0.004f},
                                     {0.0f, 0.0f, -1.0f}, 0.25f, 0.98f, r.tailBase, 1.0f, r.tailBase, 0.0f, 0.0f);
        const uint32_t lastRing = ringStart[rings - 1];
        for (unsigned s = 0; s < sides; ++s) {
            Kit::triangle(level, bodyMat, end, lastRing + s + 1, lastRing + s);
        }
    }

    // 2. Caudal (tail) fin — forked translucent membrane.
    {
        const unsigned tailSegs = (lod == 0) ? 8u : ((lod == 1) ? 4u : 2u);
        std::vector<Point> rootEdge, tipEdge;
        rootEdge.reserve(tailSegs + 1);
        tipEdge.reserve(tailSegs + 1);
        float hw = 0.0f, yt = 0.0f, yb = 0.0f;
        bodyProfile(p, r, 1.0f, hw, yt, yb);
        const float yMid = 0.5f * (yt + yb);
        const float halfSpan = p.length * p.tailSpan * 0.5f;
        const float tailLen = p.length * p.tailLength;
        for (unsigned i = 0; i <= tailSegs; ++i) {
            const float u = float(i) / float(tailSegs); // 0 bottom -> 1 top
            const float s = u * 2.0f - 1.0f;            // -1..+1
            const float rootY = lerpF(yb, yt, u);
            const float tipY = yMid + s * halfSpan;
            const float fork = 1.0f - p.tailFork * 0.55f * (1.0f - s * s);
            const float tipZ = -r.halfBody - tailLen * fork;
            rootEdge.push_back({0.0f, rootY, -r.halfBody + p.length * 0.005f});
            tipEdge.push_back({0.0f, tipY, tipZ});
        }
        addFinQuadGrid(level, finMat, r.tailBase, r.tailFin, rootEdge, tipEdge, lod < 2, 0.85f);
    }

    // 3. Dorsal fin.
    {
        const unsigned segs = (lod == 0) ? 6u : ((lod == 1) ? 3u : 1u);
        std::vector<Point> rootEdge, tipEdge;
        const float tCenter = std::clamp(0.48f - p.dorsalPos, 0.25f, 0.78f);
        const float t0 = std::clamp(tCenter - p.dorsalLength * 0.5f, 0.18f, 0.72f);
        const float t1 = std::clamp(tCenter + p.dorsalLength * 0.5f, t0 + 0.06f, 0.88f);
        const float finH = p.length * p.dorsalHeight;
        for (unsigned i = 0; i <= segs; ++i) {
            const float u = float(i) / float(segs);
            const float t = lerpF(t0, t1, u);
            const float z = lerpF(r.halfBody, -r.halfBody, t);
            float hw = 0.0f, yt = 0.0f, yb = 0.0f;
            bodyProfile(p, r, t, hw, yt, yb);
            const float profile = std::sin(std::pow(u, 0.7f) * kPi * 0.85f + 0.15f);
            rootEdge.push_back({0.0f, yt - p.length * 0.004f, z});
            tipEdge.push_back({0.0f, yt + finH * profile, z - finH * 0.35f * (0.3f + 0.7f * u)});
        }
        addFinQuadGrid(level, finMat, r.root, r.spineMid, rootEdge, tipEdge, lod < 2, 0.85f);
    }

    if (lod == 2) {
        return;
    }

    // 4. Eyes (LOD 0 & 1).
    {
        const unsigned eSec = (lod == 0) ? 10u : 5u;
        const unsigned eBand = (lod == 0) ? 6u : 4u;
        const float tEye = 0.13f;
        const float zEye = lerpF(r.halfBody, -r.halfBody, tEye);
        float hw = 0.0f, yt = 0.0f, yb = 0.0f;
        bodyProfile(p, r, tEye, hw, yt, yb);
        const float er = r.maxDepth * 0.32f * p.eyeScale;
        const float yEye = lerpF(yb, yt, 0.62f);
        for (int s = 0; s < 2; ++s) {
            const float sg = (s == 0) ? 1.0f : -1.0f;
            const auto base = static_cast<uint32_t>(level.vertices.size());
            for (unsigned y = 0; y <= eBand; ++y) {
                const float vt = float(y) / float(eBand);
                const float rad = (y == 0 || y == eBand) ? 0.0f : std::sin(kPi * vt);
                const float cy = std::cos(kPi * vt);
                for (unsigned x = 0; x <= eSec; ++x) {
                    const float ut = float(x) / float(eSec);
                    const float ang = (x == eSec) ? 0.0f : 2.0f * kPi * ut;
                    const Point q{rad * std::cos(ang), cy, rad * std::sin(ang)};
                    const Point pos{sg * (hw * 0.88f) + q.x * er * 0.55f,
                                    yEye + q.y * er, zEye + q.z * er};
                    const Point norm{q.x / 0.55f, q.y, q.z};
                    // Eye atlas quadrant: u in [0.52, 0.98], v in [0.52, 0.98].
                    const float eyeU = 0.75f + 0.22f * q.z;
                    const float eyeV = 0.75f - 0.22f * q.y;
                    addVert(level, pos, norm, eyeU, eyeV, r.head, 1.0f, r.head, 0.0f, 0.0f);
                    if (x > 0 && y > 0) {
                        const uint32_t d = base + y * (eSec + 1) + x;
                        const uint32_t b = d - (eSec + 1);
                        if (y > 1) {
                            Kit::triangle(level, eyeMat, b - 1, b, d - 1);
                        }
                        if (y < eBand) {
                            Kit::triangle(level, eyeMat, b, d, d - 1);
                        }
                    }
                }
            }
        }
    }

    // 5. Paired pectoral fins.
    {
        const unsigned segs = (lod == 0) ? 4u : 2u;
        const float pecLen = p.length * p.pectoralSize;
        const float zRoot = r.bodyLen * 0.16f;
        const float tPec = std::clamp((r.halfBody - zRoot) / r.bodyLen, 0.15f, 0.40f);
        float hw = 0.0f, yt = 0.0f, yb = 0.0f;
        bodyProfile(p, r, tPec, hw, yt, yb);
        const float yPec = lerpF(yb, yt, 0.28f);
        for (int s = 0; s < 2; ++s) {
            const float sg = (s == 0) ? 1.0f : -1.0f;
            std::vector<Point> rootEdge, tipEdge;
            for (unsigned i = 0; i <= segs; ++i) {
                const float u = float(i) / float(segs);
                const float rootZ = zRoot - u * pecLen * 0.35f;
                const float rootY = yPec - u * pecLen * 0.12f;
                rootEdge.push_back({sg * hw * 0.85f, rootY, rootZ});
                const float sweep = 0.55f + 0.45f * std::sin(u * kPi * 0.85f + 0.15f);
                tipEdge.push_back({sg * (hw * 0.85f + pecLen * 0.65f * sweep),
                                   rootY - pecLen * 0.35f, rootZ - pecLen * 0.72f});
            }
            addFinQuadGrid(level, finMat, r.pectoral[s], r.pectoral[s],
                           rootEdge, tipEdge, true, 0.85f);
        }
    }

    // 6. Pelvic & anal fins (LOD 0 only, keeps LOD 1 well under 600 tris).
    if (lod == 0) {
        const float pelvLen = p.length * p.pelvicSize;
        const float tPelv = 0.46f;
        const float zPelv = lerpF(r.halfBody, -r.halfBody, tPelv);
        float hw = 0.0f, yt = 0.0f, yb = 0.0f;
        bodyProfile(p, r, tPelv, hw, yt, yb);
        for (int s = 0; s < 2; ++s) {
            const float sg = (s == 0) ? 1.0f : -1.0f;
            std::vector<Point> rootEdge, tipEdge;
            for (unsigned i = 0; i <= 3u; ++i) {
                const float u = float(i) / 3.0f;
                rootEdge.push_back({sg * hw * 0.35f, yb + p.length * 0.004f, zPelv - u * pelvLen * 0.4f});
                tipEdge.push_back({sg * (hw * 0.35f + pelvLen * 0.42f),
                                   yb - pelvLen * 0.65f, zPelv - pelvLen * (0.35f + 0.55f * u)});
            }
            addFinQuadGrid(level, finMat, r.root, r.spineMid, rootEdge, tipEdge, true, 0.85f);
        }

        const float analLen = p.length * p.analSize;
        std::vector<Point> rootEdge, tipEdge;
        for (unsigned i = 0; i <= 3u; ++i) {
            const float u = float(i) / 3.0f;
            const float t = lerpF(0.66f, 0.84f, u);
            const float z = lerpF(r.halfBody, -r.halfBody, t);
            bodyProfile(p, r, t, hw, yt, yb);
            const float prof = std::sin(u * kPi * 0.85f + 0.15f);
            rootEdge.push_back({0.0f, yb + p.length * 0.004f, z});
            tipEdge.push_back({0.0f, yb - analLen * prof, z - analLen * 0.35f});
        }
        addFinQuadGrid(level, finMat, r.spineRear, r.tailBase, rootEdge, tipEdge, true, 0.85f);
    }
}

Image buildAtlas(const FishParams& p, uint64_t seed, const LiveWorld::EntityKey& key) {
    constexpr uint32_t kSize = 256;
    Image img;
    img.width = kSize;
    img.height = kSize;
    img.rgba.resize(kSize * kSize * 4u, 255);

    const float hueShift = (LiveWorld::random01(seed, key, 101u) - 0.5f) * 0.05f;
    auto shiftCol = [&](const std::array<float, 3>& c) {
        return std::array<float, 3>{
            std::clamp(c[0] + hueShift, 0.0f, 1.0f),
            std::clamp(c[1] + hueShift * 0.4f, 0.0f, 1.0f),
            std::clamp(c[2] - hueShift * 0.4f, 0.0f, 1.0f)
        };
    };
    const auto cDorsal = shiftCol(p.dorsalColor);
    const auto cBelly = p.bellyColor;
    const auto cAccent = shiftCol(p.accentColor);
    const auto cFin = shiftCol(p.finColor);

    for (uint32_t y = 0; y < kSize; ++y) {
        const float v = (float(y) + 0.5f) / float(kSize);
        for (uint32_t x = 0; x < kSize; ++x) {
            const float u = (float(x) + 0.5f) / float(kSize);
            std::array<float, 3> col = cDorsal;
            float alpha = 1.0f;

            if (u < 0.5f) {
                // Body atlas: bu = 0 (dorsal) -> 1 (belly), bv = 0 (nose) -> 1 (tail).
                const float bu = u * 2.0f;
                const float bv = v;
                const float counterShade = std::pow(std::clamp(bu, 0.0f, 1.0f), 1.25f);
                for (size_t k = 0; k < 3; ++k) {
                    col[k] = lerpF(cDorsal[k], cBelly[k], counterShade);
                }

                // Subtle diamond scale lattice across flank.
                const float sx = std::sin((bu * 26.0f + bv * 32.0f) * kPi);
                const float sy = std::sin((bu * 26.0f - bv * 32.0f) * kPi);
                const float scaleShade = 0.94f + 0.08f * (sx * sy);
                for (size_t k = 0; k < 3; ++k) {
                    col[k] *= scaleShade;
                }

                // Lateral line shimmer.
                const float latDist = std::abs(bu - 0.44f);
                if (latDist < 0.025f && bv > 0.18f && bv < 0.92f) {
                    for (size_t k = 0; k < 3; ++k) {
                        col[k] = lerpF(col[k], cBelly[k], 0.35f * (1.0f - latDist / 0.025f));
                    }
                }

                if (p.pattern == "spots") {
                    const float cellU = std::fmod(bu * 14.0f, 1.0f) - 0.5f;
                    const float cellV = std::fmod(bv * 22.0f, 1.0f) - 0.5f;
                    const float d = std::sqrt(cellU * cellU + cellV * cellV);
                    if (d < 0.24f && bu < 0.68f && bv > 0.14f) {
                        for (size_t k = 0; k < 3; ++k) {
                            col[k] = lerpF(col[k], cAccent[k], 0.85f);
                        }
                    }
                } else if (p.pattern == "bars") {
                    const float bar = std::sin(bv * kPi * 11.0f);
                    if (bar > 0.35f && bu < 0.72f && bv > 0.16f) {
                        const float f = std::clamp((bar - 0.35f) / 0.65f, 0.0f, 1.0f) * (1.0f - bu * 0.9f);
                        for (size_t k = 0; k < 3; ++k) {
                            col[k] = lerpF(col[k], cAccent[k], f * 0.80f);
                        }
                    }
                } else if (p.pattern == "tropical") {
                    const float stripe = std::sin(bv * kPi * 5.0f);
                    if (stripe > 0.25f) {
                        for (size_t k = 0; k < 3; ++k) {
                            col[k] = lerpF(col[k], cAccent[k], 0.85f);
                        }
                    }
                }
            } else if (v < 0.5f) {
                // Transparent fin membrane with structural rays.
                const float fu = (u - 0.5f) * 2.0f; // across fin
                const float fv = v * 2.0f;          // root (0) -> tip (1)
                const float ray = std::abs(std::sin(fu * kPi * 14.0f));
                const bool onRay = ray < 0.20f;
                const float rootFade = 1.0f - 0.35f * fv;
                for (size_t k = 0; k < 3; ++k) {
                    col[k] = onRay ? cFin[k] * 0.85f : lerpF(cFin[k], cBelly[k], 0.30f);
                }
                alpha = onRay ? std::clamp(p.finOpacity + 0.42f, 0.0f, 0.95f)
                              : std::clamp(p.finOpacity * rootFade, 0.12f, 0.85f);
            } else {
                // Eye iris + dark glossy pupil.
                const float eu = (u - 0.75f) / 0.22f;
                const float ev = (v - 0.75f) / 0.22f;
                const float r2 = eu * eu + ev * ev;
                if (r2 < 0.28f) {
                    col = {0.03f, 0.03f, 0.04f};
                } else if (r2 < 0.72f) {
                    col = {0.82f, 0.72f, 0.36f};
                } else {
                    col = cDorsal;
                }
            }

            const size_t idx = (size_t(y) * kSize + x) * 4u;
            img.rgba[idx + 0] = toByte(col[0]);
            img.rgba[idx + 1] = toByte(col[1]);
            img.rgba[idx + 2] = toByte(col[2]);
            img.rgba[idx + 3] = toByte(alpha);
        }
    }
    return img;
}

ClipTrack makeClip(const CreatureSource& src, const FishParams& p, const FishRig& r,
                   Clip clip, float seconds, uint32_t frames) {
    ClipTrack track;
    track.clip = clip;
    track.seconds = seconds;
    track.strideM = 0.0f;
    track.frames = frames;
    const size_t jc = src.joints.size();
    track.poses.resize(size_t(frames) * jc);

    float ampScale = 1.0f;
    float pecScale = 1.0f;
    if (clip == Clip::Idle) {
        ampScale = 0.32f;
        pecScale = 1.2f;
    } else if (clip == Clip::Rest) {
        ampScale = 0.16f;
        pecScale = 0.6f;
    } else if (clip == Clip::Alert) {
        ampScale = 0.75f;
        pecScale = 1.6f;
    } else if (clip == Clip::Glide) {
        ampScale = 0.22f;
        pecScale = 0.4f;
    }

    for (uint32_t f = 0; f < frames; ++f) {
        const float phase = float(f) / float(frames);
        std::vector<JointPose> frame(jc);
        for (size_t j = 0; j < jc; ++j) {
            frame[j] = Kit::rest(src.joints[j]);
        }

        const float amp = p.waveAmpDeg * ampScale;
        const float cyc = p.waveCycles;
        const float yawHead = Kit::spineWave(phase, 0.00f, cyc, amp * 0.22f);
        const float yawRoot = Kit::spineWave(phase, 0.18f, cyc, amp * 0.28f);
        const float yawMid = Kit::spineWave(phase, 0.42f, cyc, amp * 0.55f);
        const float yawRear = Kit::spineWave(phase, 0.68f, cyc, amp * 0.85f);
        const float yawTail = Kit::spineWave(phase, 0.90f, cyc, amp * 1.15f);
        const float yawFin = Kit::spineWave(phase, 1.08f, cyc, amp * 1.35f);

        const float swayX = p.length * 0.012f * ampScale *
                            std::sin(2.0f * kPi * phase);
        frame[r.root].position[0] += swayX;
        eulerXYZ(0.0f, yawRoot, 0.0f).store(frame[r.root].rotation);
        eulerXYZ(0.0f, yawHead - yawRoot, 0.0f).store(frame[r.head].rotation);
        eulerXYZ(0.0f, yawMid - yawRoot, 0.0f).store(frame[r.spineMid].rotation);
        eulerXYZ(0.0f, yawRear - yawMid, 0.0f).store(frame[r.spineRear].rotation);
        eulerXYZ(0.0f, yawTail - yawRear, 0.0f).store(frame[r.tailBase].rotation);
        eulerXYZ(0.0f, yawFin - yawTail, 0.0f).store(frame[r.tailFin].rotation);

        const float pecRow = 18.0f * pecScale * std::sin(2.0f * kPi * phase);
        const float pecLift = 8.0f * pecScale * std::cos(2.0f * kPi * phase);
        eulerXYZ(pecLift, pecRow, 0.0f).store(frame[r.pectoral[0]].rotation);
        eulerXYZ(pecLift, -pecRow, 0.0f).store(frame[r.pectoral[1]].rotation);

        std::copy(frame.begin(), frame.end(), track.poses.begin() + size_t(f) * jc);
    }
    return track;
}

class FishFamilyImpl final : public Family {
  public:
    BodyPlan plan() const override { return BodyPlan::Fish; }
    uint32_t version() const override { return 1; }
    std::vector<std::string> presets() const override { return fishPresets(); }
    std::vector<Parameter> parameters() const override { return fishParameters(); }
    Json presetParams(const std::string& preset) const override {
        return presetOverrides(preset);
    }

    bool build(const Recipe& recipe, CreatureSource& out, std::string& error) const override {
        return generate(recipe, out, false, error);
    }

    bool repaint(const Recipe& recipe, CreatureSource& out, std::string& error) const override {
        return generate(recipe, out, true, error);
    }

    bool generate(const Recipe& recipe, CreatureSource& out, bool paintOnly,
                  std::string& error) const {
        FishParams p;
        if (!resolveParams(recipe, p, error)) {
            return false;
        }

        LiveWorld::EntityKey key;
        key.source = LiveWorld::sourceId(recipe.id.empty() ? "fish" : recipe.id);
        key.candidate = 0;
        if (recipe.seed != 1) {
            const float lenScale = 0.92f + 0.16f * LiveWorld::random01(recipe.seed, key, 1u);
            const float depScale = 0.94f + 0.12f * LiveWorld::random01(recipe.seed, key, 2u);
            p.length = std::clamp(p.length * lenScale, 0.04f, 1.60f);
            p.depthRatio = std::clamp(p.depthRatio * depScale, 0.10f, 0.65f);
        }

        if (paintOnly) {
            out.images.at(0) = buildAtlas(p, recipe.seed, key);
            return true;
        }
        CreatureSource built;
        built.images.push_back(buildAtlas(p, recipe.seed, key));

        SkinMaterial bodyMat;
        bodyMat.name = "body";
        bodyMat.image = 0;
        bodyMat.roughness = p.roughness;
        bodyMat.clear = false;
        built.materials.push_back(bodyMat);

        SkinMaterial eyeMat;
        eyeMat.name = "eye";
        eyeMat.image = 0;
        eyeMat.roughness = 0.12f;
        eyeMat.clear = false;
        built.materials.push_back(eyeMat);

        SkinMaterial finMat;
        finMat.name = "fin";
        finMat.image = 0;
        finMat.roughness = 0.25f;
        finMat.clear = true;
        built.materials.push_back(finMat);

        const FishRig rig = buildRig(p, built);
        for (int lod = 0; lod < 3; ++lod) {
            buildLevelMesh(p, rig, lod, built.levels[lod]);
        }

        const float swimSec = std::clamp(1.0f / p.swimHz, 0.08f, 1.0f);
        built.clips.push_back(makeClip(built, p, rig, Clip::Idle, 2.0f, 16));
        built.clips.push_back(makeClip(built, p, rig, Clip::Swim, swimSec, 16));
        built.clips.push_back(makeClip(built, p, rig, Clip::Rest, 2.4f, 12));
        built.clips.push_back(makeClip(built, p, rig, Clip::Alert, 0.9f, 12));
        built.clips.push_back(makeClip(built, p, rig, Clip::Glide, 1.8f, 12));

        if (!checkSource(built, BodyPlan::Fish, error)) {
            return false;
        }

        out = std::move(built);
        error.clear();
        return true;
    }
};

} // namespace

const Family& fishFamily() {
    static const FishFamilyImpl instance;
    return instance;
}

} // namespace Fauna::Authoring
