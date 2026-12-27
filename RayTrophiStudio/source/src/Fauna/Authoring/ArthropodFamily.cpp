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

Quat conjQuat(Quat q) {
    return {-q.x, -q.y, -q.z, q.w};
}

Point rotateVec(Quat q, Point v) {
    const Point u{q.x, q.y, q.z};
    const Point t = Kit::cross(u, v) * 2.0f;
    return v + t * q.w + Kit::cross(u, t);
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

Quat fromToQuat(Point a, Point b) {
    const Point na = Kit::unit(a);
    const Point nb = Kit::unit(b);
    const float d = std::clamp(Kit::dot(na, nb), -1.0f, 1.0f);
    if (d > 0.9999f) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    if (d < -0.9999f) {
        Point ortho = Kit::cross({1.0f, 0.0f, 0.0f}, na);
        if (Kit::dot(ortho, ortho) < 1e-4f) {
            ortho = Kit::cross({0.0f, 1.0f, 0.0f}, na);
        }
        return axisAngle(ortho, kPi);
    }
    const Point c = Kit::cross(na, nb);
    return normalizeQuat({c.x, c.y, c.z, 1.0f + d});
}

float wave(float cycles, float t, float phase = 0.0f) {
    return std::sin(2.0f * kPi * (cycles * t + phase));
}

float bump(float t, float a, float b) {
    if (t <= a || t >= b) {
        return 0.0f;
    }
    const float s = std::sin(kPi * (t - a) / (b - a));
    return s * s;
}

float lerpF(float a, float b, float t) {
    return a + (b - a) * t;
}

Point lerpP(Point a, Point b, float t) {
    return {lerpF(a.x, b.x, t), lerpF(a.y, b.y, t), lerpF(a.z, b.z, t)};
}

struct ArthropodParams {
    float bodyLength = 0.015f;
    float clearance = 0.24f;
    float thoraxRatio = 0.30f;
    float thoraxWidth = 0.68f;
    float abdomenRatio = 0.52f;
    float abdomenWidth = 0.55f;
    float abdomenTaper = 0.45f;
    float waistPinch = 0.35f;
    bool shellDome = false;

    float headRatio = 0.18f;
    float eyeScale = 0.45f;
    float antennaLength = 0.35f;
    float mandibleLength = 0.06f;

    int legPairs = 3;
    float legSpan = 0.90f;
    float legThickness = 0.035f;
    float hindJump = 0.0f;

    int wingPairs = 2;
    float wingSpan = 1.50f;
    float wingChord = 0.36f;
    bool wingClear = true;
    float wingFoldDeg = 65.0f;

    std::string pattern = "bands";
    std::array<float, 3> primaryColor{0.85f, 0.62f, 0.12f};
    std::array<float, 3> secondaryColor{0.12f, 0.10f, 0.09f};
    std::array<float, 3> wingColor{0.88f, 0.92f, 0.96f};
    float roughness = 0.45f;
    float furLength = 0.0005f;

    float strideRatio = 0.30f;
    float wingbeatHz = 25.0f;
};

const std::vector<std::string>& arthropodPresets() {
    static const std::vector<std::string> list{
        "bee", "butterfly", "ladybug", "dragonfly", "grasshopper",
        "ant", "spider", "stag_beetle", "moth", "wasp", "firefly", "gnat_swarm"
    };
    return list;
}

const std::vector<Parameter>& arthropodParameters() {
    using T = Parameter::Type;
    static const std::vector<Parameter> list{
        {"body_length", "Body Length", "Body", "m", T::Number, 0.015, 0.004, 0.12, {}},
        {"clearance", "Ground Clearance", "Body", "", T::Number, 0.24, 0.08, 0.55, {}},
        {"thorax_ratio", "Thorax Ratio", "Body", "", T::Number, 0.30, 0.15, 0.55, {}},
        {"thorax_width", "Thorax Width", "Body", "", T::Number, 0.68, 0.25, 1.40, {}},
        {"abdomen_ratio", "Abdomen Ratio", "Body", "", T::Number, 0.52, 0.25, 0.80, {}},
        {"abdomen_width", "Abdomen Width", "Body", "", T::Number, 0.55, 0.08, 1.35, {}},
        {"abdomen_taper", "Abdomen Taper", "Body", "", T::Number, 0.45, 0.0, 1.0, {}},
        {"waist_pinch", "Waist Pinch", "Body", "", T::Number, 0.35, 0.0, 0.92, {}},
        {"shell_dome", "Wing-Case Shell", "Body", "", T::Toggle, false, 0.0, 1.0, {}},

        {"head_ratio", "Head Ratio", "Head", "", T::Number, 0.18, 0.08, 0.35, {}},
        {"eye_scale", "Eye Scale", "Head", "", T::Number, 0.45, 0.15, 1.20, {}},
        {"antenna_length", "Antenna Length", "Head", "", T::Number, 0.35, 0.0, 1.20, {}},
        {"mandible_length", "Mandible Length", "Head", "", T::Number, 0.06, 0.0, 0.65, {}},

        {"leg_pairs", "Leg Pairs", "Legs", "", T::Integer, 3, 3.0, 4.0, {}},
        {"leg_span", "Leg Span", "Legs", "", T::Number, 0.90, 0.35, 2.20, {}},
        {"leg_thickness", "Leg Thickness", "Legs", "", T::Number, 0.035, 0.015, 0.10, {}},
        {"hind_jump", "Hind Jump Leg", "Legs", "", T::Number, 0.0, 0.0, 1.50, {}},

        {"wing_pairs", "Wing Pairs", "Wings", "", T::Integer, 2, 0.0, 2.0, {}},
        {"wing_span", "Wing Span", "Wings", "", T::Number, 1.50, 0.40, 3.60, {}},
        {"wing_chord", "Wing Chord", "Wings", "", T::Number, 0.36, 0.12, 0.95, {}},
        {"wing_clear", "Clear Membrane", "Wings", "", T::Toggle, true, 0.0, 1.0, {}},
        {"wing_fold_deg", "Wing Fold Angle", "Wings", "deg", T::Number, 65.0, 0.0, 85.0, {}},

        {"pattern", "Pattern", "Coat", "", T::Choice, "bands", 0.0, 1.0,
         {"solid", "bands", "spots", "wings_eyed", "metallic"}},
        {"primary_color", "Primary Colour", "Coat", "", T::Colour,
         Json::array({0.85, 0.62, 0.12}), 0.0, 1.0, {}},
        {"secondary_color", "Secondary Colour", "Coat", "", T::Colour,
         Json::array({0.12, 0.10, 0.09}), 0.0, 1.0, {}},
        {"wing_color", "Wing Colour", "Coat", "", T::Colour,
         Json::array({0.88, 0.92, 0.96}), 0.0, 1.0, {}},
        {"roughness", "Roughness", "Coat", "", T::Number, 0.45, 0.12, 0.90, {}},
        {"fur_length", "Fur Length", "Coat", "m", T::Number, 0.0005, 0.0, 0.0025, {}},

        {"stride_ratio", "Walk Stride", "Motion", "", T::Number, 0.30, 0.12, 0.65, {}},
        {"wingbeat_hz", "Wingbeat Rate", "Motion", "Hz", T::Number, 25.0, 4.0, 80.0, {}}
    };
    return list;
}

Json presetOverrides(const std::string& preset) {
    if (preset.empty() || preset == "bee") {
        return {
            {"body_length", 0.015}, {"clearance", 0.23}, {"thorax_ratio", 0.30},
            {"thorax_width", 0.72}, {"abdomen_ratio", 0.52}, {"abdomen_width", 0.56},
            {"waist_pinch", 0.42}, {"head_ratio", 0.18}, {"eye_scale", 0.55},
            {"antenna_length", 0.28}, {"leg_pairs", 3}, {"leg_span", 0.68},
            {"wing_pairs", 2}, {"wing_span", 1.55}, {"wing_chord", 0.34},
            {"wing_clear", true}, {"wing_fold_deg", 70.0}, {"pattern", "bands"},
            {"primary_color", {0.86, 0.64, 0.11}}, {"secondary_color", {0.11, 0.09, 0.08}},
            {"wing_color", {0.90, 0.93, 0.96}}, {"roughness", 0.55}, {"fur_length", 0.0009},
            {"stride_ratio", 0.24}, {"wingbeat_hz", 36.0}
        };
    }
    if (preset == "butterfly") {
        return {
            {"body_length", 0.022}, {"clearance", 0.25}, {"thorax_ratio", 0.24},
            {"thorax_width", 0.42}, {"abdomen_ratio", 0.62}, {"abdomen_width", 0.22},
            {"abdomen_taper", 0.60}, {"waist_pinch", 0.30}, {"head_ratio", 0.14},
            {"eye_scale", 0.62}, {"antenna_length", 0.52}, {"mandible_length", 0.02},
            {"leg_pairs", 3}, {"leg_span", 0.72}, {"leg_thickness", 0.020},
            {"wing_pairs", 2}, {"wing_span", 2.85}, {"wing_chord", 0.72},
            {"wing_clear", false}, {"wing_fold_deg", 12.0}, {"pattern", "wings_eyed"},
            {"primary_color", {0.88, 0.38, 0.09}}, {"secondary_color", {0.12, 0.09, 0.08}},
            {"wing_color", {0.92, 0.44, 0.11}}, {"roughness", 0.58}, {"fur_length", 0.0004},
            {"stride_ratio", 0.26}, {"wingbeat_hz", 10.0}
        };
    }
    if (preset == "ladybug") {
        return {
            {"body_length", 0.008}, {"clearance", 0.15}, {"thorax_ratio", 0.32},
            {"thorax_width", 1.10}, {"abdomen_ratio", 0.56}, {"abdomen_width", 1.15},
            {"abdomen_taper", 0.25}, {"waist_pinch", 0.08}, {"shell_dome", true},
            {"head_ratio", 0.15}, {"eye_scale", 0.35}, {"antenna_length", 0.22},
            {"leg_pairs", 3}, {"leg_span", 0.95}, {"leg_thickness", 0.042},
            {"wing_pairs", 1}, {"wing_span", 2.15}, {"wing_chord", 0.36},
            {"wing_clear", true}, {"wing_fold_deg", 80.0}, {"pattern", "spots"},
            {"primary_color", {0.84, 0.11, 0.08}}, {"secondary_color", {0.07, 0.07, 0.08}},
            {"wing_color", {0.72, 0.70, 0.68}}, {"roughness", 0.20}, {"fur_length", 0.0},
            {"stride_ratio", 0.28}, {"wingbeat_hz", 42.0}
        };
    }
    if (preset == "dragonfly") {
        return {
            {"body_length", 0.068}, {"clearance", 0.12}, {"thorax_ratio", 0.20},
            {"thorax_width", 0.55}, {"abdomen_ratio", 0.68}, {"abdomen_width", 0.09},
            {"abdomen_taper", 0.22}, {"waist_pinch", 0.38}, {"head_ratio", 0.12},
            {"eye_scale", 1.05}, {"antenna_length", 0.05}, {"mandible_length", 0.02},
            {"leg_pairs", 3}, {"leg_span", 0.42}, {"leg_thickness", 0.016},
            {"wing_pairs", 2}, {"wing_span", 1.55}, {"wing_chord", 0.18},
            {"wing_clear", true}, {"wing_fold_deg", 6.0}, {"pattern", "metallic"},
            {"primary_color", {0.14, 0.58, 0.62}}, {"secondary_color", {0.08, 0.16, 0.22}},
            {"wing_color", {0.88, 0.94, 0.96}}, {"roughness", 0.28}, {"fur_length", 0.0001},
            {"stride_ratio", 0.15}, {"wingbeat_hz", 30.0}
        };
    }
    if (preset == "grasshopper") {
        return {
            {"body_length", 0.032}, {"clearance", 0.22}, {"thorax_ratio", 0.28},
            {"thorax_width", 0.52}, {"abdomen_ratio", 0.54}, {"abdomen_width", 0.28},
            {"abdomen_taper", 0.55}, {"waist_pinch", 0.10}, {"head_ratio", 0.18},
            {"eye_scale", 0.52}, {"antenna_length", 0.48}, {"mandible_length", 0.06},
            {"leg_pairs", 3}, {"leg_span", 0.62}, {"leg_thickness", 0.032},
            {"hind_jump", 1.15}, {"wing_pairs", 2}, {"wing_span", 1.65},
            {"wing_chord", 0.26}, {"wing_clear", false}, {"wing_fold_deg", 78.0},
            {"pattern", "solid"}, {"primary_color", {0.36, 0.54, 0.19}},
            {"secondary_color", {0.22, 0.30, 0.12}}, {"wing_color", {0.48, 0.60, 0.26}},
            {"roughness", 0.50}, {"fur_length", 0.0}, {"stride_ratio", 0.24},
            {"wingbeat_hz", 20.0}
        };
    }
    if (preset == "firefly") {
        return {
            {"body_length", 0.016}, {"clearance", 0.16}, {"thorax_ratio", 0.26},
            {"thorax_width", 0.89}, {"abdomen_ratio", 0.58}, {"abdomen_width", 0.48},
            {"abdomen_taper", 0.22}, {"waist_pinch", 0.10}, {"head_ratio", 0.16},
            {"eye_scale", 0.52}, {"antenna_length", 0.32}, {"mandible_length", 0.02},
            {"leg_pairs", 3}, {"leg_span", 0.67}, {"leg_thickness", 0.019},
            {"wing_pairs", 1}, {"wing_span", 2.24}, {"wing_chord", 0.42},
            {"wing_clear", true}, {"wing_fold_deg", 79.0}, {"pattern", "solid"},
            {"primary_color", {0.084, 0.060, 0.044}}, {"secondary_color", {0.15, 0.10, 0.06}},
            {"wing_color", {0.30, 0.26, 0.20}}, {"roughness", 0.42}, {"fur_length", 0.0},
            {"stride_ratio", 0.23}, {"wingbeat_hz", 23.0}
        };
    }
    if (preset == "gnat_swarm") {
        return {
            {"body_length", 0.008}, {"clearance", 0.29}, {"thorax_ratio", 0.30},
            {"thorax_width", 0.62}, {"abdomen_ratio", 0.54}, {"abdomen_width", 0.25},
            {"abdomen_taper", 0.55}, {"waist_pinch", 0.25}, {"head_ratio", 0.16},
            {"eye_scale", 0.70}, {"antenna_length", 0.31}, {"mandible_length", 0.02},
            {"leg_pairs", 3}, {"leg_span", 1.25}, {"leg_thickness", 0.015},
            {"wing_pairs", 1}, {"wing_span", 2.25}, {"wing_chord", 0.35},
            {"wing_clear", true}, {"wing_fold_deg", 62.0}, {"pattern", "solid"},
            {"primary_color", {0.22, 0.10, 0.06}}, {"secondary_color", {0.10, 0.05, 0.04}},
            {"wing_color", {0.62, 0.56, 0.48}}, {"roughness", 0.51}, {"fur_length", 0.0},
            {"stride_ratio", 0.35}, {"wingbeat_hz", 42.0}
        };
    }
    if (preset == "ant") {
        return {
            {"body_length", 0.010}, {"clearance", 0.28}, {"thorax_ratio", 0.30},
            {"thorax_width", 0.40}, {"abdomen_ratio", 0.46}, {"abdomen_width", 0.62},
            {"abdomen_taper", 0.55}, {"waist_pinch", 0.84}, {"head_ratio", 0.24},
            {"eye_scale", 0.32}, {"antenna_length", 0.55}, {"mandible_length", 0.18},
            {"leg_pairs", 3}, {"leg_span", 1.15}, {"leg_thickness", 0.028},
            {"wing_pairs", 0}, {"pattern", "solid"}, {"primary_color", {0.22, 0.10, 0.06}},
            {"secondary_color", {0.10, 0.05, 0.04}}, {"roughness", 0.28},
            {"fur_length", 0.0}, {"stride_ratio", 0.40}, {"wingbeat_hz", 20.0}
        };
    }
    if (preset == "spider") {
        return {
            {"body_length", 0.016}, {"clearance", 0.32}, {"thorax_ratio", 0.34},
            {"thorax_width", 0.72}, {"abdomen_ratio", 0.54}, {"abdomen_width", 0.92},
            {"abdomen_taper", 0.30}, {"waist_pinch", 0.85}, {"head_ratio", 0.12},
            {"eye_scale", 0.24}, {"antenna_length", 0.0}, {"mandible_length", 0.12},
            {"leg_pairs", 4}, {"leg_span", 1.85}, {"leg_thickness", 0.030},
            {"wing_pairs", 0}, {"pattern", "spots"}, {"primary_color", {0.18, 0.14, 0.11}},
            {"secondary_color", {0.42, 0.30, 0.18}}, {"roughness", 0.65},
            {"fur_length", 0.0005}, {"stride_ratio", 0.46}, {"wingbeat_hz", 20.0}
        };
    }
    if (preset == "stag_beetle") {
        return {
            {"body_length", 0.048}, {"clearance", 0.18}, {"thorax_ratio", 0.28},
            {"thorax_width", 0.88}, {"abdomen_ratio", 0.52}, {"abdomen_width", 0.76},
            {"abdomen_taper", 0.32}, {"waist_pinch", 0.18}, {"shell_dome", true},
            {"head_ratio", 0.20}, {"eye_scale", 0.30}, {"antenna_length", 0.25},
            {"mandible_length", 0.52}, {"leg_pairs", 3}, {"leg_span", 0.92},
            {"leg_thickness", 0.040}, {"wing_pairs", 0}, {"pattern", "solid"},
            {"primary_color", {0.20, 0.08, 0.05}}, {"secondary_color", {0.09, 0.04, 0.03}},
            {"roughness", 0.24}, {"fur_length", 0.0}, {"stride_ratio", 0.28},
            {"wingbeat_hz", 20.0}
        };
    }
    if (preset == "moth") {
        return {
            {"body_length", 0.024}, {"clearance", 0.22}, {"thorax_ratio", 0.30},
            {"thorax_width", 0.62}, {"abdomen_ratio", 0.56}, {"abdomen_width", 0.46},
            {"abdomen_taper", 0.50}, {"waist_pinch", 0.22}, {"head_ratio", 0.14},
            {"eye_scale", 0.55}, {"antenna_length", 0.44}, {"mandible_length", 0.02},
            {"leg_pairs", 3}, {"leg_span", 0.68}, {"leg_thickness", 0.026},
            {"wing_pairs", 2}, {"wing_span", 2.40}, {"wing_chord", 0.62},
            {"wing_clear", false}, {"wing_fold_deg", 24.0}, {"pattern", "wings_eyed"},
            {"primary_color", {0.58, 0.49, 0.37}}, {"secondary_color", {0.28, 0.22, 0.16}},
            {"wing_color", {0.66, 0.56, 0.42}}, {"roughness", 0.78}, {"fur_length", 0.0012},
            {"stride_ratio", 0.24}, {"wingbeat_hz", 16.0}
        };
    }
    if (preset == "wasp") {
        return {
            {"body_length", 0.017}, {"clearance", 0.26}, {"thorax_ratio", 0.28},
            {"thorax_width", 0.54}, {"abdomen_ratio", 0.54}, {"abdomen_width", 0.40},
            {"abdomen_taper", 0.65}, {"waist_pinch", 0.80}, {"head_ratio", 0.18},
            {"eye_scale", 0.58}, {"antenna_length", 0.42}, {"mandible_length", 0.09},
            {"leg_pairs", 3}, {"leg_span", 0.82}, {"leg_thickness", 0.024},
            {"wing_pairs", 2}, {"wing_span", 1.50}, {"wing_chord", 0.28},
            {"wing_clear", true}, {"wing_fold_deg", 72.0}, {"pattern", "bands"},
            {"primary_color", {0.94, 0.76, 0.08}}, {"secondary_color", {0.08, 0.08, 0.08}},
            {"wing_color", {0.86, 0.88, 0.90}}, {"roughness", 0.30}, {"fur_length", 0.0001},
            {"stride_ratio", 0.28}, {"wingbeat_hz", 40.0}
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
    const auto& presets = arthropodPresets();
    return std::find(presets.begin(), presets.end(), name) != presets.end();
}

bool resolveParams(const Recipe& recipe, ArthropodParams& out, std::string& error) {
    if (recipe.plan != BodyPlan::Arthropod) {
        error = "plan";
        return false;
    }
    const std::string basePreset = recipe.preset.empty() ? "bee" : recipe.preset;
    if (!isKnownPreset(basePreset)) {
        error = "preset";
        return false;
    }

    const auto& schema = arthropodParameters();
    Json merged = Json::object();
    for (const auto& p : schema) {
        merged[p.id] = p.fallback;
    }
    auto applyPresetMap = [&](const std::string& preset) {
        Json full = merged;
        const Json overrides = presetOverrides(preset); // items() must not outlive its json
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
                        acc += applyPresetMap(k)[p.id].get<double>() * w;
                    }
                    blended[p.id] = std::clamp(acc, p.low, p.high);
                } else if (p.type == Parameter::Type::Colour) {
                    std::array<double, 3> acc{0.0, 0.0, 0.0};
                    for (size_t c = 0; c < 3; ++c) {
                        acc[c] = resolved[p.id][c].get<double>() * baseW;
                    }
                    for (const auto& [k, w] : weights) {
                        const Json other = applyPresetMap(k)[p.id];
                        for (size_t c = 0; c < 3; ++c) {
                            acc[c] += other[c].get<double>() * w;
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

    ArthropodParams p;
    p.bodyLength = resolved["body_length"].get<float>();
    p.clearance = resolved["clearance"].get<float>();
    p.thoraxRatio = resolved["thorax_ratio"].get<float>();
    p.thoraxWidth = resolved["thorax_width"].get<float>();
    p.abdomenRatio = resolved["abdomen_ratio"].get<float>();
    p.abdomenWidth = resolved["abdomen_width"].get<float>();
    p.abdomenTaper = resolved["abdomen_taper"].get<float>();
    p.waistPinch = resolved["waist_pinch"].get<float>();
    p.shellDome = resolved["shell_dome"].get<bool>();

    p.headRatio = resolved["head_ratio"].get<float>();
    p.eyeScale = resolved["eye_scale"].get<float>();
    p.antennaLength = resolved["antenna_length"].get<float>();
    p.mandibleLength = resolved["mandible_length"].get<float>();

    p.legPairs = resolved["leg_pairs"].get<int>();
    p.legSpan = resolved["leg_span"].get<float>();
    p.legThickness = resolved["leg_thickness"].get<float>();
    p.hindJump = resolved["hind_jump"].get<float>();

    p.wingPairs = resolved["wing_pairs"].get<int>();
    p.wingSpan = resolved["wing_span"].get<float>();
    p.wingChord = resolved["wing_chord"].get<float>();
    p.wingClear = resolved["wing_clear"].get<bool>();
    p.wingFoldDeg = resolved["wing_fold_deg"].get<float>();

    p.pattern = resolved["pattern"].get<std::string>();
    for (size_t c = 0; c < 3; ++c) {
        p.primaryColor[c] = resolved["primary_color"][c].get<float>();
        p.secondaryColor[c] = resolved["secondary_color"][c].get<float>();
        p.wingColor[c] = resolved["wing_color"][c].get<float>();
    }
    p.roughness = resolved["roughness"].get<float>();
    p.furLength = resolved["fur_length"].get<float>();

    p.strideRatio = resolved["stride_ratio"].get<float>();
    p.wingbeatHz = resolved["wingbeat_hz"].get<float>();

    out = std::move(p);
    return true;
}

uint32_t addVertexFull(Level& level, Point pos, Point normal, float u, float v,
                       uint16_t bone0, float w0, uint16_t bone1, float w1,
                       float furMetres, float lightThrough) {
    auto& vert = level.vertices.emplace_back();
    pos.store(vert.position);
    Point n = Kit::unit(normal);
    if (Kit::dot(n, n) < 0.5f) {
        n = {0.0f, 1.0f, 0.0f};
    }
    n.store(vert.normal);
    vert.uv[0] = u;
    vert.uv[1] = v;
    vert.furMetres = (std::max)(0.0f, furMetres);
    vert.lightThrough = std::clamp(lightThrough, 0.0f, 1.0f);
    const float sum = w0 + w1;
    if (sum > 1e-6f && w1 > 1e-5f && bone1 != bone0) {
        vert.joint[0] = bone0;
        vert.weight[0] = w0 / sum;
        vert.joint[1] = bone1;
        vert.weight[1] = w1 / sum;
    } else {
        vert.joint[0] = bone0;
        vert.weight[0] = 1.0f;
    }
    return static_cast<uint32_t>(level.vertices.size() - 1);
}

void addEllipsoidUV(Level& level, uint32_t mat, uint16_t bone, Point centre, Point radius,
                    unsigned sectors, unsigned bands, float u0, float u1, float v0, float v1,
                    float furMetres = 0.0f) {
    if (sectors < 3 || bands < 2 || !(radius.x > 0 && radius.y > 0 && radius.z > 0)) {
        return;
    }
    const auto base = static_cast<uint32_t>(level.vertices.size());
    for (unsigned y = 0; y <= bands; ++y) {
        const float vt = float(y) / float(bands);
        const float r = (y == 0 || y == bands) ? 0.0f : std::sin(kPi * vt);
        const float cy = std::cos(kPi * vt);
        for (unsigned x = 0; x <= sectors; ++x) {
            const float ut = float(x) / float(sectors);
            const float ang = (x == sectors) ? 0.0f : 2.0f * kPi * ut;
            const Point q{r * std::cos(ang), cy, r * std::sin(ang)};
            const Point pos = centre + Point{q.x * radius.x, q.y * radius.y, q.z * radius.z};
            const Point norm{q.x / radius.x, q.y / radius.y, q.z / radius.z};
            addVertexFull(level, pos, norm, lerpF(u0, u1, ut), lerpF(v0, v1, vt),
                          bone, 1.0f, bone, 0.0f, furMetres, 0.0f);
            if (x > 0 && y > 0) {
                const uint32_t d = base + y * (sectors + 1) + x;
                const uint32_t b = d - (sectors + 1);
                if (y > 1) {
                    Kit::triangle(level, mat, b - 1, b, d - 1);
                }
                if (y < bands) {
                    Kit::triangle(level, mat, b, d, d - 1);
                }
            }
        }
    }
}

struct TubeRing {
    Point center;
    float rx = 0.001f;
    float ry = 0.001f;
    uint16_t bone0 = 0;
    uint16_t bone1 = 0;
    float w1 = 0.0f;
    float fur = 0.0f;
};

void addTube(Level& level, uint32_t mat, const std::vector<TubeRing>& rings, unsigned sides,
             float u0, float u1, float v0, float v1, bool capEnds) {
    if (rings.size() < 2 || sides < 3) {
        return;
    }
    const size_t n = rings.size();
    std::vector<uint32_t> ringStart(n, 0);
    for (size_t k = 0; k < n; ++k) {
        const Point prev = rings[k > 0 ? k - 1 : 0].center;
        const Point next = rings[k + 1 < n ? k + 1 : n - 1].center;
        Point dir = Kit::unit(next - prev);
        if (Kit::dot(dir, dir) < 0.5f) {
            dir = {0.0f, 0.0f, -1.0f};
        }
        Point ref = std::abs(dir.y) < 0.92f ? Point{0.0f, 1.0f, 0.0f} : Point{1.0f, 0.0f, 0.0f};
        Point right = Kit::unit(Kit::cross(dir, ref));
        Point up = Kit::unit(Kit::cross(right, dir));

        const float vt = lerpF(v0, v1, float(k) / float(n - 1));
        ringStart[k] = static_cast<uint32_t>(level.vertices.size());
        for (unsigned s = 0; s <= sides; ++s) {
            const float ut = float(s) / float(sides);
            const float ang = (s == sides) ? 0.0f : 2.0f * kPi * ut;
            const float ca = std::cos(ang);
            const float sa = std::sin(ang);
            const Point offset = right * (sa * rings[k].rx) + up * (ca * rings[k].ry);
            const Point norm = right * (sa / (std::max)(rings[k].rx, 1e-6f)) +
                               up * (ca / (std::max)(rings[k].ry, 1e-6f));
            addVertexFull(level, rings[k].center + offset, norm, lerpF(u0, u1, ut), vt,
                          rings[k].bone0, 1.0f - rings[k].w1, rings[k].bone1, rings[k].w1,
                          rings[k].fur, 0.0f);
        }
    }
    for (size_t k = 0; k + 1 < n; ++k) {
        for (unsigned s = 0; s < sides; ++s) {
            const uint32_t a0 = ringStart[k] + s;
            const uint32_t a1 = a0 + 1;
            const uint32_t b0 = ringStart[k + 1] + s;
            const uint32_t b1 = b0 + 1;
            Kit::triangle(level, mat, a0, a1, b1);
            Kit::triangle(level, mat, a0, b1, b0);
        }
    }
    if (capEnds) {
        const Point d0 = Kit::unit(rings[0].center - rings[1].center);
        const uint32_t c0 = addVertexFull(level, rings[0].center, d0,
                                          0.5f * (u0 + u1), v0,
                                          rings[0].bone0, 1.0f - rings[0].w1,
                                          rings[0].bone1, rings[0].w1, rings[0].fur, 0.0f);
        for (unsigned s = 0; s < sides; ++s) {
            Kit::triangle(level, mat, c0, ringStart[0] + s + 1, ringStart[0] + s);
        }
        const size_t last = n - 1;
        const Point d1 = Kit::unit(rings[last].center - rings[last - 1].center);
        const uint32_t c1 = addVertexFull(level, rings[last].center, d1,
                                          0.5f * (u0 + u1), v1,
                                          rings[last].bone0, 1.0f - rings[last].w1,
                                          rings[last].bone1, rings[last].w1, rings[last].fur, 0.0f);
        for (unsigned s = 0; s < sides; ++s) {
            Kit::triangle(level, mat, c1, ringStart[last] + s, ringStart[last] + s + 1);
        }
    }
}

void addWingBlade(Level& level, uint32_t mat, uint16_t bone, float side, Point jointPos,
                  float length, float chord, float camber, unsigned spanSegs, unsigned chordSegs,
                  float lightThrough) {
    if (spanSegs < 1 || chordSegs < 1 || !(length > 0 && chord > 0)) {
        return;
    }
    auto evalWingPoint = [&](float u, float v, float yBias) -> Point {
        // u in [0,1] from root to tip; v in [0,1] from leading edge to trailing edge.
        const float widthProfile = std::sin(std::pow(std::clamp(u, 0.0f, 1.0f), 0.72f) * kPi * 0.92f + 0.12f);
        const float leadZ = chord * (0.28f * std::sin(u * kPi * 0.8f));
        const float trailZ = -chord * (0.12f + 0.88f * widthProfile);
        const float x = side * (u * length);
        const float z = lerpF(leadZ, trailZ, v);
        const float arch = camber * length * std::sin(u * kPi) * (1.0f - 0.5f * v);
        return jointPos + Point{x, arch + yBias, z};
    };

    const float gap = length * 0.0025f;
    for (int under = 0; under < 2; ++under) {
        const float yBias = under ? -gap : gap;
        const Point norm{0.0f, under ? -1.0f : 1.0f, 0.0f};
        const auto base = static_cast<uint32_t>(level.vertices.size());
        for (unsigned j = 0; j <= chordSegs; ++j) {
            const float vt = float(j) / float(chordSegs);
            for (unsigned i = 0; i <= spanSegs; ++i) {
                const float ut = float(i) / float(spanSegs);
                const Point pos = evalWingPoint(ut, vt, yBias);
                const float atlasU = lerpF(0.52f, 0.98f, ut);
                const float atlasV = lerpF(0.02f, 0.48f, vt);
                addVertexFull(level, pos, norm, atlasU, atlasV,
                              bone, 1.0f, bone, 0.0f, 0.0f, lightThrough);
            }
        }
        for (unsigned j = 0; j < chordSegs; ++j) {
            for (unsigned i = 0; i < spanSegs; ++i) {
                const uint32_t a = base + j * (spanSegs + 1) + i;
                const uint32_t b = a + 1;
                const uint32_t c = a + (spanSegs + 1) + 1;
                const uint32_t d = a + (spanSegs + 1);
                const bool flip = (side < 0.0f) != (under != 0);
                if (!flip) {
                    Kit::triangle(level, mat, a, b, c);
                    Kit::triangle(level, mat, a, c, d);
                } else {
                    Kit::triangle(level, mat, a, c, b);
                    Kit::triangle(level, mat, a, d, c);
                }
            }
        }
    }
}

void addElytronDome(Level& level, uint32_t mat, uint16_t bone, float side, Point pivot,
                    float halfWidth, float length, float height, unsigned nu, unsigned nv) {
    const auto base = static_cast<uint32_t>(level.vertices.size());
    for (unsigned j = 0; j <= nv; ++j) {
        const float v = float(j) / float(nv);
        const float lat = (-0.42f + 0.92f * v) * kPi;
        const float r = std::pow((std::max)(0.0f, std::cos(lat)), 0.82f);
        for (unsigned i = 0; i <= nu; ++i) {
            const float u = float(i) / float(nu);
            const float lon = 0.54f * kPi * u;
            const float seamGap = (i == 0) ? halfWidth * 0.015f : 0.0f;
            const float lx = side * (halfWidth * r * std::sin(lon) + seamGap);
            const float lz = -length * (0.5f + 0.5f * std::sin(lat));
            const float ly = height * r * std::cos(lon);
            const Point pos = pivot + Point{lx, ly, lz};
            const Point norm{side * std::sin(lon), std::cos(lon) + 0.15f, -std::sin(lat) * 0.4f};
            addVertexFull(level, pos, norm, lerpF(0.02f, 0.48f, u), lerpF(0.02f, 0.98f, v),
                          bone, 1.0f, bone, 0.0f, 0.0f, 0.0f);
        }
    }
    for (unsigned j = 0; j < nv; ++j) {
        for (unsigned i = 0; i < nu; ++i) {
            const uint32_t a = base + j * (nu + 1) + i;
            const uint32_t b = a + 1;
            const uint32_t c = a + (nu + 1) + 1;
            const uint32_t d = a + (nu + 1);
            if (side > 0.0f) {
                Kit::triangle(level, mat, a, b, c);
                Kit::triangle(level, mat, a, c, d);
            } else {
                Kit::triangle(level, mat, a, c, b);
                Kit::triangle(level, mat, a, d, c);
            }
        }
    }
}

uint8_t toByte(float v) {
    return static_cast<uint8_t>(std::round(std::clamp(v, 0.0f, 1.0f) * 255.0f));
}

Image buildAtlas(const ArthropodParams& p, uint64_t seed, const LiveWorld::EntityKey& key) {
    constexpr uint32_t kSize = 256;
    Image img;
    img.width = kSize;
    img.height = kSize;
    img.rgba.resize(kSize * kSize * 4u, 255);

    const float hueShift = (LiveWorld::random01(seed, key, 101u) - 0.5f) * 0.06f;
    auto jitterCol = [&](const std::array<float, 3>& c) {
        return std::array<float, 3>{
            std::clamp(c[0] + hueShift, 0.0f, 1.0f),
            std::clamp(c[1] + hueShift * 0.5f, 0.0f, 1.0f),
            std::clamp(c[2] - hueShift * 0.5f, 0.0f, 1.0f)
        };
    };
    const auto c1 = jitterCol(p.primaryColor);
    const auto c2 = p.secondaryColor;
    const auto cw = p.wingColor;

    for (uint32_t y = 0; y < kSize; ++y) {
        const float v = (float(y) + 0.5f) / float(kSize);
        for (uint32_t x = 0; x < kSize; ++x) {
            const float u = (float(x) + 0.5f) / float(kSize);
            std::array<float, 3> col = c1;
            float alpha = 1.0f;

            if (u < 0.5f) {
                // Body chitin / fur atlas region (u in [0, 0.5], v in [0, 1]).
                const float bu = u * 2.0f;
                const float bv = v;
                const float dorsalShade = 0.78f + 0.22f * std::sin(bu * kPi);
                float mixSecond = 0.0f;
                if (p.pattern == "bands") {
                    const float band = std::sin(bv * kPi * 9.0f);
                    mixSecond = band > 0.15f ? 0.92f : 0.0f;
                } else if (p.pattern == "spots") {
                    static constexpr std::array<std::array<float, 2>, 5> spots{{
                        {0.25f, 0.28f}, {0.62f, 0.44f}, {0.32f, 0.64f},
                        {0.70f, 0.72f}, {0.18f, 0.82f}
                    }};
                    for (const auto& sp : spots) {
                        const float dx = bu - sp[0];
                        const float dy = bv - sp[1];
                        const float d = std::sqrt(dx * dx + dy * dy);
                        if (d < 0.11f) {
                            mixSecond = (std::max)(mixSecond, 1.0f - d / 0.11f);
                        }
                    }
                    mixSecond = mixSecond > 0.25f ? 0.95f : 0.0f;
                } else if (p.pattern == "metallic") {
                    const float sheen = 0.5f + 0.5f * std::cos(bv * kPi * 12.0f);
                    mixSecond = 0.35f * sheen;
                } else if (p.pattern == "wings_eyed") {
                    mixSecond = 0.75f;
                }
                for (size_t k = 0; k < 3; ++k) {
                    col[k] = lerpF(c1[k], c2[k], mixSecond) * dorsalShade;
                }
            } else if (v < 0.5f) {
                // Wing atlas region (u in [0.5, 1.0], v in [0.0, 0.5]).
                const float wu = (u - 0.5f) * 2.0f;
                const float wv = v * 2.0f;
                const float vein1 = std::abs(wv - (0.22f + 0.18f * wu));
                const float vein2 = std::abs(wv - (0.55f + 0.12f * wu));
                const float vein3 = std::abs(wv - (0.80f - 0.10f * wu));
                const float minVein = (std::min)(vein1, (std::min)(vein2, vein3));
                const float branch = std::abs(std::fmod(wu + 0.21f * wv, 0.23f) - 0.115f);
                const bool onVein = minVein < 0.014f || wv < 0.045f ||
                                    (branch < 0.009f && wv > 0.28f && wv < 0.74f);

                if (p.wingClear) {
                    col = onVein ? c2 : cw;
                    alpha = onVein ? 0.88f : 0.30f;
                } else {
                    float edgeDark = (wu > 0.84f || wv > 0.86f || wv < 0.08f) ? 0.85f : 0.0f;
                    col = cw;
                    if (p.pattern == "wings_eyed") {
                        const float dx = wu - 0.68f;
                        const float dy = wv - 0.38f;
                        const float d = std::sqrt(dx * dx + dy * dy);
                        if (d < 0.14f) {
                            col = (d < 0.06f) ? std::array<float, 3>{0.10f, 0.18f, 0.55f}
                                              : std::array<float, 3>{0.95f, 0.88f, 0.28f};
                            edgeDark = 0.0f;
                        }
                    }
                    for (size_t k = 0; k < 3; ++k) {
                        col[k] = lerpF(col[k], c2[k], onVein ? 0.65f : edgeDark);
                    }
                    alpha = 1.0f;
                }
            } else {
                // Eye & leg/dark chitin region (u in [0.5, 1.0], v in [0.5, 1.0]).
                const float eu = (u - 0.5f) * 2.0f;
                if (eu < 0.5f) {
                    // Faceted dark compound eye
                    const float grid = std::sin(u * 180.0f) * std::sin(v * 180.0f);
                    const float sheen = 0.08f + 0.05f * grid;
                    col = {c2[0] * 0.45f + sheen, c2[1] * 0.45f + sheen, c2[2] * 0.55f + sheen};
                } else {
                    // Leg / appendage chitin
                    for (size_t k = 0; k < 3; ++k) {
                        col[k] = lerpF(c2[k], c1[k], 0.25f);
                    }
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

struct RigLayout {
    uint16_t root = 0;
    uint16_t thorax = 0;
    uint16_t head = 0;
    uint16_t abdomen = 0;
    uint16_t abdomenMid = 0;
    int32_t antenna[2]{-1, -1};
    int32_t elytron[2]{-1, -1};
    int32_t wingFore[2]{-1, -1};
    int32_t wingHind[2]{-1, -1};
    struct LegRig {
        uint16_t hipJoint = 0;
        uint16_t shinJoint = 0;
        uint16_t footJoint = 0;
        Point hipWorld;
        Point kneeWorld;
        Point footWorld;
        float side = 1.0f;
        int pairIndex = 0;
    };
    std::vector<LegRig> legs;

    float thoraxH = 0.0f;
    float thoraxLen = 0.0f;
    float thoraxR = 0.0f;
    float headLen = 0.0f;
    float headR = 0.0f;
    float headZ = 0.0f;
    float abdLen = 0.0f;
    float abdR = 0.0f;
    float abdStartZ = 0.0f;
    Point forePivot[2]{};
    Point hindPivot[2]{};
    Point elytronPivot[2]{};
    Point antennaPivot[2]{};
};

uint16_t addJointWithRole(CreatureSource& dst, std::string name, int parent, Point local,
                          std::string role) {
    const uint16_t idx = Kit::joint(dst, std::move(name), parent, local);
    dst.joints[idx].role = std::move(role);
    return idx;
}

RigLayout buildRig(const ArthropodParams& p, CreatureSource& src) {
    RigLayout r;
    const float L = p.bodyLength;
    r.thoraxH = L * p.clearance;
    r.thoraxLen = L * p.thoraxRatio;
    r.thoraxR = r.thoraxLen * 0.5f * p.thoraxWidth;
    r.headLen = L * p.headRatio;
    r.headR = r.headLen * 0.52f;
    r.abdLen = L * p.abdomenRatio;
    r.abdR = r.abdLen * 0.5f * p.abdomenWidth;

    r.headZ = r.thoraxLen * 0.50f + r.headLen * 0.35f;
    r.abdStartZ = -r.thoraxLen * 0.48f;

    r.root = addJointWithRole(src, "root", -1, {0.0f, 0.0f, 0.0f}, "root");
    r.thorax = addJointWithRole(src, "thorax", r.root, {0.0f, r.thoraxH, 0.0f}, "thorax");
    r.head = addJointWithRole(src, "head", r.thorax, {0.0f, 0.0f, r.headZ}, "head");
    r.abdomen = addJointWithRole(src, "abdomen", r.thorax, {0.0f, 0.0f, r.abdStartZ}, "abdomen");
    r.abdomenMid = addJointWithRole(src, "abdomen_mid", r.abdomen,
                                    {0.0f, -r.abdR * 0.06f, -r.abdLen * 0.45f}, "abdomen.tip");

    const std::array<const char*, 2> sideTag{"L", "R"};
    const std::array<const char*, 2> sideRole{"left", "right"};
    const std::array<float, 2> sideSign{1.0f, -1.0f};

    for (int s = 0; s < 2; ++s) {
        if (p.antennaLength > 0.01f) {
            r.antennaPivot[s] = {sideSign[s] * r.headR * 0.35f, r.thoraxH + r.headR * 0.30f,
                                 r.headZ + r.headLen * 0.42f};
            r.antenna[s] = addJointWithRole(
                src, std::string("antenna.") + sideTag[s], r.head,
                r.antennaPivot[s] - Point{0.0f, r.thoraxH, r.headZ},
                std::string(sideRole[s]) + "_antenna.base");
        }
        if (p.shellDome) {
            r.elytronPivot[s] = {sideSign[s] * r.thoraxR * 0.25f, r.thoraxH + r.thoraxR * 0.65f,
                                 r.thoraxLen * 0.10f};
            r.elytron[s] = addJointWithRole(
                src, std::string("elytron.") + sideTag[s], r.thorax,
                r.elytronPivot[s] - Point{0.0f, r.thoraxH, 0.0f},
                std::string(sideRole[s]) + "_elytron");
        }
        if (p.wingPairs >= 1) {
            r.forePivot[s] = {sideSign[s] * r.thoraxR * 0.68f, r.thoraxH + r.thoraxR * 0.94f,
                              r.thoraxLen * 0.14f};
            r.wingFore[s] = addJointWithRole(
                src, std::string("wing_fore.") + sideTag[s], r.thorax,
                r.forePivot[s] - Point{0.0f, r.thoraxH, 0.0f},
                std::string(sideRole[s]) + "_wing_fore");
        }
        if (p.wingPairs >= 2) {
            r.hindPivot[s] = {sideSign[s] * r.thoraxR * 0.65f, r.thoraxH + r.thoraxR * 0.92f,
                              -r.thoraxLen * 0.16f};
            r.wingHind[s] = addJointWithRole(
                src, std::string("wing_hind.") + sideTag[s], r.thorax,
                r.hindPivot[s] - Point{0.0f, r.thoraxH, 0.0f},
                std::string(sideRole[s]) + "_wing_hind");
        }
    }

    const float halfSpan = L * p.legSpan * 0.5f;
    for (int pair = 0; pair < p.legPairs; ++pair) {
        const float uPair = (p.legPairs > 1) ? float(pair) / float(p.legPairs - 1) : 0.5f;
        const bool isJumpHind = (pair == p.legPairs - 1) && (p.hindJump > 0.1f);
        const float hipZ = lerpF(r.thoraxLen * 0.34f, -r.thoraxLen * 0.36f, uPair);
        const float footZ = lerpF(r.thoraxLen * 0.72f + halfSpan * 0.55f,
                                  -r.thoraxLen * 0.75f - halfSpan * 0.65f, uPair);
        const float footX = halfSpan * (0.85f + 0.25f * std::sin(uPair * kPi));
        // Attach within the thoracic shell even at its narrow front and rear.
        const float hipX = r.thoraxR * (0.59f - 0.15f * std::abs(2.f * uPair - 1.f));
        const float hipY = r.thoraxH - r.thoraxR * 0.24f;
        const float kneeX = lerpF(hipX, footX, 0.56f) * (isJumpHind ? 0.85f : 1.05f);
        const float kneeY = isJumpHind ? (r.thoraxH + L * 0.24f * p.hindJump)
                                       : (r.thoraxH * 1.18f);
        const float kneeZ = isJumpHind ? (hipZ - L * 0.30f * p.hindJump)
                                       : lerpF(hipZ, footZ, 0.45f) +
                                         halfSpan * (0.12f - uPair * 0.24f);

        for (int s = 0; s < 2; ++s) {
            const float sg = sideSign[s];
            RigLayout::LegRig leg;
            leg.side = sg;
            leg.pairIndex = pair;
            leg.hipWorld = {sg * hipX, hipY, hipZ};
            leg.kneeWorld = {sg * kneeX, kneeY, kneeZ};
            leg.footWorld = {sg * footX, 0.0f, isJumpHind ? (kneeZ + L * 0.06f) : footZ};

            const std::string rolePrefix =
                std::string(sideRole[s]) + "_leg" + std::to_string(pair + 1);
            leg.hipJoint = addJointWithRole(
                src, "leg" + std::to_string(pair) + "." + sideTag[s], r.thorax,
                leg.hipWorld - Point{0.0f, r.thoraxH, 0.0f}, rolePrefix + ".femur");
            leg.shinJoint = addJointWithRole(
                src, "shin" + std::to_string(pair) + "." + sideTag[s], leg.hipJoint,
                leg.kneeWorld - leg.hipWorld, rolePrefix + ".tibia");
            leg.footJoint = addJointWithRole(
                src, "foot" + std::to_string(pair) + "." + sideTag[s], leg.shinJoint,
                leg.footWorld - leg.kneeWorld, rolePrefix + ".tarsus");
            r.legs.push_back(leg);
        }
    }
    return r;
}

void buildLevelMesh(const ArthropodParams& p, const RigLayout& r, int lod, Level& level) {
    const float L = p.bodyLength;
    const uint32_t bodyMat = 0;
    const uint32_t eyeMat = 1;
    const uint32_t wingMat = (p.wingPairs > 0) ? 2u : 0u;
    const float fur = (lod == 0) ? p.furLength : 0.0f;

    const unsigned bodySides = lod == 0 ? 18u : (lod == 1 ? 6u : 3u);
    const unsigned headSectors = lod == 0 ? 14u : (lod == 1 ? 6u : 3u);
    const unsigned headBands = lod == 0 ? 9u : (lod == 1 ? 4u : 3u);

    // Separate rigid shells. The petiole overlaps the two caps at the abdomen pivot.
    const unsigned rings = lod == 0 ? 13u : (lod == 1 ? 6u : 3u);
    const float neck = r.thoraxLen * 0.52f;
    const float waist = L * (0.012f + 0.08f * p.waistPinch);
    for (int part = 0; part < 2; ++part) {
        const bool rear = part == 1;
        const uint16_t joint = rear ? r.abdomen : r.thorax;
        std::vector<TubeRing> shell;
        shell.reserve(rings);
        for (unsigned k = 0; k < rings; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(rings - 1);
            const float z = rear ? r.abdStartZ - r.abdLen * t
                                 : lerpF(neck, r.abdStartZ - L * 0.009f, t);
            const float swell = std::sin(kPi * t);
            const float radius = rear ? r.abdR : r.thoraxR;
            const float base = radius * (0.24f + 0.76f * std::sqrt((std::max)(0.f, swell)));
            const float pinch = rear ? t : 1.f - t;
            const float collar = std::clamp(pinch * L / waist, 0.f, 1.f);
            const float taper = rear ? 1.f - p.abdomenTaper * t * t * 0.65f : 1.f;
            const float ripple = rear && lod == 0 ? 1.f - 0.045f * std::cos(12.f * kPi * t) : 1.f;
            const float rx = base * taper * ripple * (1.f - p.waistPinch * (1.f - collar));
            const float y = r.thoraxH - (rear ? r.abdR * 0.14f * t * t : 0.f);
            shell.push_back({{0.f, y, z}, rx, rx * 0.92f, joint, joint, 0.f, fur});
        }
        addTube(level, bodyMat, shell, bodySides, 0.02f, 0.48f,
                rear ? 0.39f : 0.02f, rear ? 0.98f : 0.39f, true);
    }

    // 2. Head capsule + compound eyes.
    const Point headCenter{0.0f, r.thoraxH - r.headR * 0.08f, r.headZ + r.headLen * 0.12f};
    addEllipsoidUV(level, bodyMat, r.head, headCenter,
                   {r.headR * 1.05f, r.headR * 0.92f, r.headLen * 0.58f},
                   headSectors, headBands, 0.02f, 0.48f, 0.02f, 0.25f, fur * 0.5f);

    if (lod < 2) {
        const unsigned eyeSec = (lod == 0) ? 10u : 5u;
        const unsigned eyeBand = (lod == 0) ? 6u : 4u;
        const float er = r.headR * 0.52f * p.eyeScale;
        for (int s = 0; s < 2; ++s) {
            const float sg = (s == 0) ? 1.0f : -1.0f;
            addEllipsoidUV(level, eyeMat, r.head,
                           headCenter + Point{sg * r.headR * 0.78f, r.headR * 0.16f, r.headLen * 0.15f},
                           {er * 0.85f, er * 1.05f, er * 0.95f},
                           eyeSec, eyeBand, 0.52f, 0.74f, 0.52f, 0.96f, 0.0f);
        }
    }

    // 3. Antennae & mandibles (LOD 0 & 1).
    if (lod < 2 && p.antennaLength > 0.01f) {
        const float antLen = L * p.antennaLength;
        const float antR = (std::max)(L * 0.008f, L * p.legThickness * 0.25f);
        const unsigned antSides = (lod == 0) ? 5u : 3u;
        for (int s = 0; s < 2; ++s) {
            const float sg = (s == 0) ? 1.0f : -1.0f;
            const Point p0 = r.antennaPivot[s];
            const float bend = p.waistPinch > 0.7f ? 0.10f : 0.24f;
            const Point p1 = p0 + Point{sg * antLen * bend, antLen * 0.34f, antLen * 0.42f};
            const Point p2 = p0 + Point{sg * antLen * 0.52f, antLen * 0.22f, antLen * 0.88f};
            const uint16_t b = static_cast<uint16_t>(r.antenna[s]);
            addTube(level, bodyMat,
                    {{p0, antR, antR, b, b, 0.0f, 0.0f},
                     {p1, antR * 0.85f, antR * 0.85f, b, b, 0.0f, 0.0f},
                     {p2, antR * 0.55f, antR * 0.55f, b, b, 0.0f, 0.0f}},
                    antSides, 0.76f, 0.96f, 0.55f, 0.95f, lod == 0);
        }
    }

    if (lod < 2 && p.mandibleLength > 0.02f) {
        const float mLen = L * p.mandibleLength;
        const float mR = (std::max)(L * 0.014f, r.headR * 0.22f);
        const unsigned mSides = (lod == 0) ? 6u : 3u;
        for (int s = 0; s < 2; ++s) {
            const float sg = (s == 0) ? 1.0f : -1.0f;
            const Point p0 = headCenter + Point{sg * r.headR * 0.42f, -r.headR * 0.22f, r.headLen * 0.46f};
            const Point p1 = p0 + Point{sg * mLen * 0.32f, -mLen * 0.05f, mLen * 0.55f};
            const Point p2 = p0 + Point{sg * mLen * 0.06f, 0.0f, mLen};
            if (lod == 0 && mLen > r.headLen) {
                for (float fraction : {0.18f, 0.49f}) {
                    const auto base = lerpP(p1, p2, fraction);
                    const auto tip = base + Point{-sg * mLen * 0.16f, 0.f, mLen * 0.07f};
                    addTube(level, bodyMat,
                            {{base, mR, mR, r.head, r.head, 0.f, 0.f},
                             {tip, mR * 0.12f, mR * 0.12f, r.head, r.head, 0.f, 0.f}},
                            5, 0.76f, 0.96f, 0.55f, 0.95f, true);
                }
            }
            addTube(level, bodyMat,
                    {{p0, mR, mR * 0.8f, r.head, r.head, 0.0f, 0.0f},
                     {p1, mR * 0.85f, mR * 0.7f, r.head, r.head, 0.0f, 0.0f},
                     {p2, mR * 0.25f, mR * 0.25f, r.head, r.head, 0.0f, 0.0f}},
                    mSides, 0.76f, 0.96f, 0.55f, 0.95f, lod == 0);
        }
    }

    // 4. Optional elytra (hardened beetle/ladybug wing-case dome).
    if (p.shellDome) {
        const unsigned nu = (lod == 0) ? 8u : ((lod == 1) ? 4u : 2u);
        const unsigned nv = (lod == 0) ? 10u : ((lod == 1) ? 4u : 2u);
        const float halfW = (std::max)(r.thoraxR, r.abdR) * 1.04f;
        const float domeLen = r.abdLen * 1.12f;
        const float domeH = halfW * 0.85f;
        for (int s = 0; s < 2; ++s) {
            const float sg = (s == 0) ? 1.0f : -1.0f;
            addElytronDome(level, bodyMat, static_cast<uint16_t>(r.elytron[s]), sg,
                           r.elytronPivot[s], halfW, domeLen, domeH, nu, nv);
        }
    }

    // 5. Wings (0, 1 or 2 pairs).
    if (p.wingPairs >= 1) {
        const unsigned wSpan = (lod == 0) ? 8u : ((lod == 1) ? 3u : 1u);
        const unsigned wChord = (lod == 0) ? 4u : ((lod == 1) ? 2u : 1u);
        const float wingLen = L * p.wingSpan * 0.5f;
        const float chord = wingLen * p.wingChord;
        const float lightThru = p.wingClear ? 0.95f : 0.45f;
        for (int s = 0; s < 2; ++s) {
            const float sg = (s == 0) ? 1.0f : -1.0f;
            addWingBlade(level, wingMat, static_cast<uint16_t>(r.wingFore[s]), sg,
                         r.forePivot[s], wingLen, chord, 0.04f, wSpan, wChord, lightThru);
            if (p.wingPairs >= 2 && lod < 2) {
                addWingBlade(level, wingMat, static_cast<uint16_t>(r.wingHind[s]), sg,
                             r.hindPivot[s], wingLen * 0.80f, chord * 0.84f, 0.03f,
                             wSpan, wChord, lightThru);
            }
        }
    }

    // 6. Jointed legs (3 or 4 pairs, touching y = 0).
    if (lod < 2) {
        const unsigned legSides = (lod == 0) ? 6u : 3u;
        const float legR = L * p.legThickness;
        for (const auto& leg : r.legs) {
            const bool isJump = (leg.pairIndex == p.legPairs - 1) && (p.hindJump > 0.1f);
            const float rFemur = isJump ? (legR * (1.2f + 1.1f * p.hindJump)) : legR;
            const float rTibia = legR * 0.65f;
            const float rFoot = legR * 0.38f;
            const Point ankle = lerpP(leg.kneeWorld, leg.footWorld, 0.72f);
            const Point midFemur = lerpP(leg.hipWorld, leg.kneeWorld, 0.45f);
            std::vector<TubeRing> segs;
            if (lod == 0) {
                segs = {
                    {leg.hipWorld, legR * 0.85f, legR * 0.85f, leg.hipJoint, leg.hipJoint, 0.0f, 0.0f},
                    {midFemur, rFemur * 0.65f, rFemur, leg.hipJoint, leg.hipJoint, 0.0f, 0.0f},
                    {leg.kneeWorld, legR * 0.78f, legR * 0.78f, leg.hipJoint, leg.shinJoint, 0.5f, 0.0f},
                    {ankle, rTibia, rTibia, leg.shinJoint, leg.shinJoint, 0.0f, 0.0f},
                    {leg.footWorld, rFoot, rFoot, leg.shinJoint, leg.shinJoint, 0.0f, 0.0f}
                };
            } else {
                segs = {
                    {leg.hipWorld, legR * 0.85f, legR * 0.85f, leg.hipJoint, leg.hipJoint, 0.0f, 0.0f},
                    {leg.kneeWorld, rFemur * 0.75f, rFemur * 0.85f, leg.hipJoint, leg.shinJoint, 0.5f, 0.0f},
                    {leg.footWorld, rFoot, rFoot, leg.shinJoint, leg.shinJoint, 0.0f, 0.0f}
                };
            }
            if (lod == 0) {
                // Pair the narrow hinge with collars rigidly attached to either segment.
                const auto before = lerpP(midFemur, leg.kneeWorld, 0.83f);
                const auto after = lerpP(leg.kneeWorld, ankle, 0.10f);
                const float band = legR * 1.10f;
                segs[2].rx = segs[2].ry = legR * 0.57f;
                segs.insert(segs.begin() + 3, TubeRing{after, band, band, leg.shinJoint,
                                                       leg.shinJoint, 0.f, 0.f});
                segs.insert(segs.begin() + 2, TubeRing{before, band, band, leg.hipJoint,
                                                       leg.hipJoint, 0.f, 0.f});
                const float cuff = legR * 0.79f;
                const auto toe = lerpP(ankle, leg.footWorld, 0.32f);
                segs.insert(segs.end() - 1, TubeRing{toe, cuff, cuff, leg.shinJoint,
                                                     leg.shinJoint, 0.f, 0.f});
            }
            addTube(level, bodyMat, segs, legSides, 0.76f, 0.96f, 0.55f, 0.95f, lod == 0);
        }
    }
}

void solveArthropodLegs(const ArthropodParams& p, const RigLayout& r,
                        std::vector<JointPose>& frame, Point thoraxOffset,
                        bool tuck, float walkPhase, float strideM) {
    for (const auto& leg : r.legs) {
        const Point hipRest = leg.hipWorld;
        const Point kneeRest = leg.kneeWorld;
        const Point footRest = leg.footWorld;
        const Point hipNow = hipRest + thoraxOffset;

        Point goal = footRest;
        Point pole = kneeRest - lerpP(hipRest, footRest, 0.5f);
        if (tuck) {
            goal = hipNow + Point{leg.side * r.thoraxR * 0.45f, -r.thoraxH * 0.48f, -r.thoraxLen * 0.25f};
            pole = {leg.side * 0.6f, -0.4f, -0.3f};
        } else if (walkPhase >= 0.0f) {
            const int sideIdx = (leg.side > 0.0f) ? 0 : 1;
            float offset = 0.0f;
            if (p.legPairs == 3) {
                offset = ((leg.pairIndex + sideIdx) % 2) ? 0.5f : 0.0f;
            } else {
                offset = std::fmod(0.25f * float(leg.pairIndex) + (sideIdx ? 0.5f : 0.0f), 1.0f);
            }
            const float q = std::fmod(walkPhase + offset, 1.0f);
            constexpr float kStance = 0.6f;
            if (q < kStance) {
                // Planted foot moves backward at exact ground speed (zero slip).
                goal.z = footRest.z + strideM * (0.5f * kStance - q);
                goal.y = 0.0f;
            } else {
                // Swing phase lifts foot cleanly above ground and returns forward.
                const float s = (q - kStance) / (1.0f - kStance);
                goal.z = footRest.z + strideM * (-0.5f * kStance + kStance * s);
                goal.y = (std::max)(0.0004f, strideM * 0.24f) * std::sin(kPi * s);
            }
        }

        const float upper = std::sqrt(Kit::dot(kneeRest - hipRest, kneeRest - hipRest));
        const float lower = std::sqrt(Kit::dot(footRest - kneeRest, footRest - kneeRest));
        Point delta = goal - hipNow;
        const float d = std::sqrt(Kit::dot(delta, delta));
        const float minD = std::abs(upper - lower) + upper * 0.02f;
        const float maxD = (upper + lower) * 0.996f;
        if (d > maxD && d > 1e-6f) {
            goal = hipNow + delta * (maxD / d);
        } else if (d < minD && d > 1e-6f) {
            goal = hipNow + delta * (minD / d);
        }

        Point kneeNow = kneeRest + thoraxOffset;
        if (Kit::solveLeg(hipNow, goal, pole, upper, lower, kneeNow)) {
            const Quat r1 = fromToQuat(kneeRest - hipRest, kneeNow - hipNow);
            const Point rotatedLower = rotateVec(r1, footRest - kneeRest);
            const Quat r2World = fromToQuat(rotatedLower, goal - kneeNow);
            const Quat r2Local = mulQuat(conjQuat(r1), mulQuat(r2World, r1));
            r1.store(frame[leg.hipJoint].rotation);
            r2Local.store(frame[leg.shinJoint].rotation);
        }
    }
}

ClipTrack makeClip(const CreatureSource& src, const ArthropodParams& p, const RigLayout& r,
                   Clip clip, float seconds, float strideM, uint32_t frames) {
    ClipTrack track;
    track.clip = clip;
    track.seconds = seconds;
    track.strideM = strideM;
    track.frames = frames;
    const size_t jc = src.joints.size();
    track.poses.resize(size_t(frames) * jc);

    for (uint32_t f = 0; f < frames; ++f) {
        const float t = float(f) / float(frames);
        std::vector<JointPose> frame(jc);
        for (size_t j = 0; j < jc; ++j) {
            frame[j] = Kit::rest(src.joints[j]);
        }

        Point thoraxOffset{0.0f, 0.0f, 0.0f};
        float thoraxPitch = 0.0f;
        float headPitch = 0.0f;
        float headYaw = 0.0f;
        float abdPitch = 0.0f;
        float antWave = 0.0f;
        float elytronOpen = 0.0f;
        float wingUp = 4.0f;
        float wingBack = p.wingFoldDeg;
        float wingTwist = 0.0f;
        float hindUp = 4.0f;
        float hindBack = p.wingFoldDeg;
        bool tuck = false;
        float walkPhase = -1.0f;

        switch (clip) {
        case Clip::Idle:
            thoraxOffset.y = r.thoraxH * 0.025f * wave(2.0f, t);
            headPitch = 4.0f * wave(1.0f, t);
            headYaw = 7.0f * wave(1.0f, t, 0.25f);
            abdPitch = 2.5f * wave(2.0f, t, 0.1f);
            antWave = wave(3.0f, t);
            wingUp = 4.0f + 2.0f * wave(2.0f, t);
            hindUp = 3.0f + 2.0f * wave(2.0f, t, 0.1f);
            break;
        case Clip::Rest:
            thoraxOffset.y = -r.thoraxH * 0.10f + r.thoraxH * 0.012f * wave(1.0f, t);
            headPitch = 10.0f;
            abdPitch = -3.0f + 1.0f * wave(1.0f, t);
            antWave = -0.8f + 0.15f * wave(1.0f, t);
            wingUp = 2.0f;
            hindUp = 2.0f;
            break;
        case Clip::Alert: {
            const float pulse = bump(t, 0.10f, 0.85f);
            thoraxOffset.y = r.thoraxH * 0.06f * pulse;
            thoraxPitch = -8.0f * pulse;
            headPitch = -8.0f * pulse;
            headYaw = 3.5f * wave(1.0f, t);
            antWave = 1.2f * wave(4.0f, t);
            elytronOpen = 0.45f * pulse;
            wingUp = 6.0f + 24.0f * pulse;
            wingBack = p.wingFoldDeg * (1.0f - 0.55f * pulse);
            hindUp = wingUp * 0.9f;
            hindBack = wingBack;
            break;
        }
        case Clip::Graze:
            thoraxOffset.y = -r.thoraxH * 0.04f;
            headPitch = 16.0f + 6.0f * wave(3.0f, t);
            headYaw = 6.0f * wave(1.0f, t);
            abdPitch = 3.0f * wave(2.0f, t);
            antWave = 0.9f * wave(4.0f, t);
            break;
        case Clip::Walk:
        case Clip::Run:
            walkPhase = t;
            thoraxOffset.y = r.thoraxH * 0.03f * std::abs(wave(2.0f, t));
            headYaw = 4.0f * wave(1.0f, t);
            antWave = wave(2.0f, t);
            break;
        case Clip::Fly: {
            tuck = true;
            elytronOpen = 1.0f;
            thoraxPitch = -10.0f;
            thoraxOffset.y = -r.thoraxH * 0.06f * wave(1.0f, t, 0.2f);
            const float phaseDiff = (p.abdomenWidth < 0.16f) ? 0.42f : 0.05f;
            wingUp = 10.0f + 56.0f * wave(1.0f, t, 0.25f);
            wingBack = 6.0f + 8.0f * wave(1.0f, t, 0.25f);
            wingTwist = -26.0f * wave(1.0f, t);
            hindUp = 8.0f + 50.0f * wave(1.0f, t, 0.25f + phaseDiff);
            hindBack = 10.0f + 6.0f * wave(1.0f, t, 0.25f + phaseDiff);
            abdPitch = 4.0f + 2.0f * wave(1.0f, t);
            antWave = 0.35f * wave(1.0f, t);
            break;
        }
        case Clip::Glide:
            tuck = true;
            elytronOpen = 1.0f;
            thoraxPitch = -4.0f;
            wingUp = 14.0f + 3.0f * wave(2.0f, t);
            wingBack = 8.0f;
            hindUp = 12.0f + 3.0f * wave(2.0f, t, 0.15f);
            hindBack = 12.0f;
            break;
        default:
            break;
        }

        (Point{0.0f, r.thoraxH, 0.0f} + thoraxOffset).store(frame[r.thorax].position);
        eulerXYZ(thoraxPitch, 0.0f, 0.0f).store(frame[r.thorax].rotation);
        eulerXYZ(headPitch, headYaw, 0.0f).store(frame[r.head].rotation);
        eulerXYZ(abdPitch, 0.0f, 0.0f).store(frame[r.abdomen].rotation);
        eulerXYZ(abdPitch * 1.25f, 0.0f, 0.0f).store(frame[r.abdomenMid].rotation);

        for (int s = 0; s < 2; ++s) {
            const float sg = (s == 0) ? 1.0f : -1.0f;
            if (r.antenna[s] >= 0) {
                eulerXYZ(9.0f * antWave, sg * 11.0f * antWave, 0.0f)
                    .store(frame[r.antenna[s]].rotation);
            }
            if (r.elytron[s] >= 0) {
                eulerXYZ(-24.0f * elytronOpen, sg * 48.0f * elytronOpen, -sg * 38.0f * elytronOpen)
                    .store(frame[r.elytron[s]].rotation);
            }
            // Elevate in the hinge frame before sweeping back. In the reverse order the
            // trailing edge dips into the abdomen as the wing folds across the midline.
            auto wingRotation = [&](float twist, float back, float up) {
                if (back < 20.f || p.shellDome) {
                    return eulerXYZ(twist, sg * back, sg * up);
                }
                const float rise = (std::max)(0.f, r.abdR - 0.88f * r.thoraxR);
                const float run = 0.30f * r.abdLen + 0.30f * r.thoraxLen;
                const float clearance = std::atan2(rise, run) / kDegToRad + 5.f;
                const auto sweep = axisAngle({0.f, 1.f, 0.f}, sg * back * kDegToRad);
                const auto lift = eulerXYZ(twist, 0.f, sg * (std::max)(up, clearance));
                return mulQuat(sweep, lift);
            };
            if (r.wingFore[s] >= 0) {
                wingRotation(wingTwist, wingBack, wingUp).store(frame[r.wingFore[s]].rotation);
                if (p.shellDome && elytronOpen < 0.4f) {
                    frame[r.wingFore[s]].scale[0] = 0.40f;
                    frame[r.wingFore[s]].scale[1] = 0.15f;
                    frame[r.wingFore[s]].scale[2] = 0.40f;
                }
            }
            if (r.wingHind[s] >= 0) {
                wingRotation(wingTwist * 0.85f, hindBack, hindUp)
                    .store(frame[r.wingHind[s]].rotation);
            }
        }

        solveArthropodLegs(p, r, frame, thoraxOffset, tuck, walkPhase, strideM);

        std::copy(frame.begin(), frame.end(), track.poses.begin() + size_t(f) * jc);
    }
    return track;
}

class ArthropodFamilyImpl final : public Family {
  public:
    BodyPlan plan() const override { return BodyPlan::Arthropod; }
    uint32_t version() const override { return 3; }
    std::vector<std::string> presets() const override { return arthropodPresets(); }
    std::vector<Parameter> parameters() const override { return arthropodParameters(); }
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
        ArthropodParams p;
        if (!resolveParams(recipe, p, error)) {
            return false;
        }

        LiveWorld::EntityKey key;
        key.source = LiveWorld::sourceId(recipe.id.empty() ? "arthropod" : recipe.id);
        key.candidate = 0;
        if (recipe.seed != 1) {
            const float sizeScale = 0.94f + 0.12f * LiveWorld::random01(recipe.seed, key, 1u);
            const float widthScale = 0.95f + 0.10f * LiveWorld::random01(recipe.seed, key, 2u);
            const float wingScale = 0.95f + 0.10f * LiveWorld::random01(recipe.seed, key, 3u);
            p.bodyLength = std::clamp(p.bodyLength * sizeScale, 0.004f, 0.12f);
            p.abdomenWidth = std::clamp(p.abdomenWidth * widthScale, 0.08f, 1.35f);
            p.wingSpan = std::clamp(p.wingSpan * wingScale, 0.40f, 3.60f);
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
        eyeMat.roughness = 0.15f;
        eyeMat.clear = false;
        built.materials.push_back(eyeMat);

        if (p.wingPairs > 0) {
            SkinMaterial wingMat;
            wingMat.name = "wing";
            wingMat.image = 0;
            wingMat.roughness = p.wingClear ? 0.22f : 0.45f;
            wingMat.clear = p.wingClear;
            built.materials.push_back(wingMat);
        }

        const RigLayout rig = buildRig(p, built);
        for (int lod = 0; lod < 3; ++lod) {
            buildLevelMesh(p, rig, lod, built.levels[lod]);
        }

        const float strideM = (std::max)(0.001f, p.bodyLength * p.strideRatio);
        built.clips.push_back(makeClip(built, p, rig, Clip::Idle, 2.4f, 0.0f, 20));
        built.clips.push_back(makeClip(built, p, rig, Clip::Walk, 0.45f, strideM, 16));
        built.clips.push_back(makeClip(built, p, rig, Clip::Rest, 2.0f, 0.0f, 12));
        built.clips.push_back(makeClip(built, p, rig, Clip::Alert, 1.2f, 0.0f, 16));
        built.clips.push_back(makeClip(built, p, rig, Clip::Graze, 2.0f, 0.0f, 16));
        if (p.wingPairs > 0) {
            const float flySec = std::clamp(1.0f / p.wingbeatHz, 0.012f, 0.35f);
            built.clips.push_back(makeClip(built, p, rig, Clip::Fly, flySec, 0.0f, 16));
            built.clips.push_back(makeClip(built, p, rig, Clip::Glide, 1.5f, 0.0f, 12));
        } else {
            built.clips.push_back(
                makeClip(built, p, rig, Clip::Run, 0.28f, strideM * 1.35f, 12));
        }

        if (!checkSource(built, BodyPlan::Arthropod, error)) {
            return false;
        }

        out = std::move(built);
        error.clear();
        return true;
    }
};

} // namespace

const Family& arthropodFamily() {
    static const ArthropodFamilyImpl instance;
    return instance;
}

} // namespace Fauna::Authoring
