#include "AuthoringKit.h"
#include "CreatureSkin.h"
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
using namespace Kit;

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
    const Point t = cross(u, v) * 2.0f;
    return v + t * q.w + cross(u, t);
}

Quat axisAngle(Point axis, float radians) {
    const Point n = unit(axis);
    if (dot(n, n) < 0.5f) {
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
    const Point na = unit(a);
    const Point nb = unit(b);
    const float d = std::clamp(dot(na, nb), -1.0f, 1.0f);
    if (d > 0.9999f) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    if (d < -0.9999f) {
        Point ortho = cross({1.0f, 0.0f, 0.0f}, na);
        if (dot(ortho, ortho) < 1e-4f) {
            ortho = cross({0.0f, 1.0f, 0.0f}, na);
        }
        return axisAngle(ortho, kPi);
    }
    const Point c = cross(na, nb);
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

struct BirdParams {
    float length = 0.16f;
    float span = 0.22f;
    float chest = 0.154f;
    float head = 0.112f;
    float bill = 0.087f;
    float leg = 0.153f;
    float rise = 0.18f;

    // Silhouette-defining anatomy (Kalan 2)
    float billHook = 0.0f;      // 0 straight .. 1 raptor hook
    float billWidth = 0.85f;    // >1.5 broad flat duck bill
    float faceDisc = 0.0f;      // >0.5 owl wide flat facial disc + forward eyes
    float neckLength = 1.0f;    // >1.4 duck long S-curved neck
    float wingTipBroad = 0.45f; // >0.8 hawk broad slotted tips
    bool webbedFeet = false;    // duck webbed toe pad

    std::string pattern = "streaked";
    std::array<float, 3> coatColor{0.54f, 0.39f, 0.26f};
    std::array<float, 3> bellyColor{0.82f, 0.76f, 0.66f};
    std::array<float, 3> wingColor{0.18f, 0.14f, 0.11f};
    std::array<float, 3> billColor{0.38f, 0.22f, 0.06f};

    float strideRatio = 0.26f;
    float wingbeatHz = 12.0f;
};

const std::vector<std::string>& birdPresets() {
    static const std::vector<std::string> list{
        "sparrow", "crow", "hawk", "owl", "duck", "gull"
    };
    return list;
}

const std::vector<Parameter>& birdParameters() {
    using T = Parameter::Type;
    static const std::vector<Parameter> list{
        {"length", "Body Length", "Body", "m", T::Number, 0.16, 0.08, 0.90, {}},
        {"wingspan", "Wingspan", "Wings", "m", T::Number, 0.22, 0.12, 1.90, {}},
        {"chest_ratio", "Chest Ratio", "Body", "", T::Number, 0.154, 0.11, 0.22, {}},
        {"head_ratio", "Head Ratio", "Head", "", T::Number, 0.112, 0.08, 0.20, {}},
        {"bill_ratio", "Bill Ratio", "Head", "", T::Number, 0.087, 0.05, 0.22, {}},
        {"leg_ratio", "Leg Ratio", "Legs", "", T::Number, 0.153, 0.09, 0.24, {}},
        {"neck_rise", "Neck Rise", "Body", "", T::Number, 0.18, 0.12, 0.30, {}},

        {"bill_hook", "Bill Hook", "Head", "", T::Number, 0.0, 0.0, 1.0, {}},
        {"bill_width", "Bill Width", "Head", "", T::Number, 0.85, 0.4, 2.2, {}},
        {"face_disc", "Facial Disc", "Head", "", T::Number, 0.0, 0.0, 1.0, {}},
        {"neck_length", "Neck Length", "Body", "", T::Number, 1.0, 0.6, 2.0, {}},
        {"wing_tip_broad", "Wing Tip Breadth", "Wings", "", T::Number, 0.45, 0.15, 1.0, {}},
        {"webbed_feet", "Webbed Feet", "Legs", "", T::Toggle, false, 0.0, 1.0, {}},

        {"pattern", "Plumage Pattern", "Coat", "", T::Choice, "streaked", 0.0, 1.0,
         {"solid", "streaked", "barred", "hooded"}},
        {"coat_color", "Coat Colour", "Coat", "", T::Colour,
         Json::array({0.54, 0.39, 0.26}), 0.0, 1.0, {}},
        {"belly_color", "Belly Colour", "Coat", "", T::Colour,
         Json::array({0.82, 0.76, 0.66}), 0.0, 1.0, {}},
        {"wing_color", "Wing Colour", "Coat", "", T::Colour,
         Json::array({0.18, 0.14, 0.11}), 0.0, 1.0, {}},
        {"bill_color", "Bill Colour", "Head", "", T::Colour,
         Json::array({0.38, 0.22, 0.06}), 0.0, 1.0, {}},

        {"stride_ratio", "Walk Stride", "Motion", "", T::Number, 0.26, 0.15, 0.45, {}},
        {"wingbeat_hz", "Wingbeat Rate", "Motion", "Hz", T::Number, 12.0, 2.5, 24.0, {}}
    };
    return list;
}

// Length, wingspan and wingbeat_hz align with scripts/fauna/creature_reference.json.
Json presetOverrides(const std::string& preset) {
    if (preset.empty() || preset == "sparrow") {
        return {
            {"length", 0.16}, {"wingspan", 0.22}, {"chest_ratio", 0.154},
            {"head_ratio", 0.112}, {"bill_ratio", 0.072}, {"leg_ratio", 0.153},
            {"neck_rise", 0.175}, {"bill_hook", 0.0}, {"bill_width", 0.85},
            {"face_disc", 0.0}, {"neck_length", 0.88}, {"wing_tip_broad", 0.45},
            {"webbed_feet", false}, {"pattern", "streaked"},
            {"coat_color", {0.54, 0.39, 0.26}}, {"belly_color", {0.82, 0.77, 0.68}},
            {"wing_color", {0.20, 0.14, 0.10}}, {"bill_color", {0.36, 0.24, 0.10}},
            {"stride_ratio", 0.24}, {"wingbeat_hz", 20.5}
        };
    }
    if (preset == "crow") {
        return {
            {"length", 0.49}, {"wingspan", 0.92}, {"chest_ratio", 0.144},
            {"head_ratio", 0.102}, {"bill_ratio", 0.148}, {"leg_ratio", 0.192},
            {"neck_rise", 0.195}, {"bill_hook", 0.10}, {"bill_width", 0.72},
            {"face_disc", 0.0}, {"neck_length", 1.10}, {"wing_tip_broad", 0.65},
            {"webbed_feet", false}, {"pattern", "solid"},
            {"coat_color", {0.13, 0.15, 0.20}}, {"belly_color", {0.15, 0.17, 0.22}},
            {"wing_color", {0.09, 0.10, 0.14}}, {"bill_color", {0.10, 0.10, 0.11}},
            {"stride_ratio", 0.28}, {"wingbeat_hz", 4.6}
        };
    }
    if (preset == "hawk") {
        return {
            {"length", 0.55}, {"wingspan", 1.28}, {"chest_ratio", 0.162},
            {"head_ratio", 0.096}, {"bill_ratio", 0.092}, {"leg_ratio", 0.180},
            {"neck_rise", 0.220}, {"bill_hook", 0.92}, {"bill_width", 0.70},
            {"face_disc", 0.0}, {"neck_length", 1.05}, {"wing_tip_broad", 0.95},
            {"webbed_feet", false}, {"pattern", "barred"},
            {"coat_color", {0.47, 0.33, 0.20}}, {"belly_color", {0.84, 0.78, 0.66}},
            {"wing_color", {0.26, 0.18, 0.12}}, {"bill_color", {0.26, 0.22, 0.14}},
            {"stride_ratio", 0.25}, {"wingbeat_hz", 3.8}
        };
    }
    if (preset == "owl") {
        return {
            {"length", 0.40}, {"wingspan", 0.89}, {"chest_ratio", 0.192},
            {"head_ratio", 0.185}, {"bill_ratio", 0.060}, {"leg_ratio", 0.135},
            {"neck_rise", 0.235}, {"bill_hook", 0.70}, {"bill_width", 0.68},
            {"face_disc", 1.0}, {"neck_length", 0.72}, {"wing_tip_broad", 0.85},
            {"webbed_feet", false}, {"pattern", "barred"},
            {"coat_color", {0.62, 0.49, 0.37}}, {"belly_color", {0.82, 0.76, 0.66}},
            {"wing_color", {0.34, 0.25, 0.18}}, {"bill_color", {0.52, 0.44, 0.20}},
            {"stride_ratio", 0.22}, {"wingbeat_hz", 4.4}
        };
    }
    if (preset == "duck") {
        return {
            {"length", 0.58}, {"wingspan", 0.90}, {"chest_ratio", 0.156},
            {"head_ratio", 0.092}, {"bill_ratio", 0.168}, {"leg_ratio", 0.102},
            {"neck_rise", 0.245}, {"bill_hook", 0.0}, {"bill_width", 1.95},
            {"face_disc", 0.0}, {"neck_length", 1.75}, {"wing_tip_broad", 0.35},
            {"webbed_feet", true}, {"pattern", "hooded"},
            {"coat_color", {0.42, 0.38, 0.32}}, {"belly_color", {0.74, 0.71, 0.66}},
            {"wing_color", {0.22, 0.28, 0.34}}, {"bill_color", {0.72, 0.62, 0.14}},
            {"stride_ratio", 0.20}, {"wingbeat_hz", 8.6}
        };
    }
    if (preset == "gull") {
        return {
            {"length", 0.61}, {"wingspan", 1.41}, {"chest_ratio", 0.130},
            {"head_ratio", 0.090}, {"bill_ratio", 0.128}, {"leg_ratio", 0.198},
            {"neck_rise", 0.190}, {"bill_hook", 0.25}, {"bill_width", 0.62},
            {"face_disc", 0.0}, {"neck_length", 1.20}, {"wing_tip_broad", 0.20},
            {"webbed_feet", true}, {"pattern", "solid"},
            {"coat_color", {0.78, 0.81, 0.84}}, {"belly_color", {0.94, 0.95, 0.96}},
            {"wing_color", {0.46, 0.50, 0.55}}, {"bill_color", {0.86, 0.68, 0.14}},
            {"stride_ratio", 0.28}, {"wingbeat_hz", 3.2}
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
    const auto& presets = birdPresets();
    return std::find(presets.begin(), presets.end(), name) != presets.end();
}

bool resolveParams(const Recipe& recipe, BirdParams& out, std::string& error) {
    if (recipe.plan != BodyPlan::Bird) {
        error = "plan";
        return false;
    }
    const std::string basePreset = recipe.preset.empty() ? "sparrow" : recipe.preset;
    if (!isKnownPreset(basePreset)) {
        error = "preset";
        return false;
    }

    const auto& schema = birdParameters();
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

    BirdParams p;
    p.length = resolved["length"].get<float>();
    p.span = resolved["wingspan"].get<float>();
    p.chest = resolved["chest_ratio"].get<float>();
    p.head = resolved["head_ratio"].get<float>();
    p.bill = resolved["bill_ratio"].get<float>();
    p.leg = resolved["leg_ratio"].get<float>();
    p.rise = resolved["neck_rise"].get<float>();
    p.billHook = resolved["bill_hook"].get<float>();
    p.billWidth = resolved["bill_width"].get<float>();
    p.faceDisc = resolved["face_disc"].get<float>();
    p.neckLength = resolved["neck_length"].get<float>();
    p.wingTipBroad = resolved["wing_tip_broad"].get<float>();
    p.webbedFeet = resolved["webbed_feet"].get<bool>();
    p.pattern = resolved["pattern"].get<std::string>();
    for (size_t c = 0; c < 3; ++c) {
        p.coatColor[c] = resolved["coat_color"][c].get<float>();
        p.bellyColor[c] = resolved["belly_color"][c].get<float>();
        p.wingColor[c] = resolved["wing_color"][c].get<float>();
        p.billColor[c] = resolved["bill_color"][c].get<float>();
    }
    p.strideRatio = resolved["stride_ratio"].get<float>();
    p.wingbeatHz = resolved["wingbeat_hz"].get<float>();

    out = std::move(p);
    return true;
}

struct BirdBuilder {
    CreatureSource source;
    SkinSettings skin;
    std::vector<SkinPart> parts;
    std::vector<Point> points; // normalized by p.length
    const BirdParams& p;
    float y;

    uint16_t root = 0, pelvis = 0, spine = 0, chest = 0, neck = 0, head = 0;
    uint16_t tail = 0, tailMid = 0;
    struct LegIds {
        uint16_t thigh = 0, knee = 0, ankle = 0, toe = 0;
        Point kneeM{}, ankleM{}, toeM{};
    };
    LegIds legs[2]{};
    struct WingIds {
        uint16_t shoulder = 0, elbow = 0, wrist = 0, tip = 0;
        std::vector<uint16_t> feathers;
    };
    WingIds wings[2]{};
    float foldedWingReachM = 0.0f; // max -Z extent from shoulder in metres (for exact span unfolding)
    float shoulderXM = 0.0f;

    explicit BirdBuilder(const BirdParams& params) : p(params), y(params.leg + params.chest) {}

    uint16_t add(std::string name, int parent, Point at, std::string role) {
        const auto local = parent < 0 ? at : at - points[parent];
        points.push_back(at);
        return joint(source, std::move(name), parent, local * p.length, std::move(role));
    }

    void link(uint16_t from, uint16_t to, float r0, float r1, float flatten = 1.0f,
              Point flatAxis = {1, 0, 0}) {
        parts.push_back({points[from] * p.length,
                         points[to] * p.length,
                         r0 * p.length,
                         r1 * p.length,
                         from,
                         uint16_t(skin.regions.size() - 1),
                         flatAxis,
                         flatten});
    }

    void feather(Point a, Point b, Point lateral, float width, uint16_t bone, uint32_t material,
                 unsigned level, float flatRatio = 0.23f) {
        auto& mesh = source.levels[level];
        const auto axis = unit(b - a);
        const auto normal = unit(cross(axis, lateral));
        const auto side = unit(cross(normal, axis));
        const unsigned rings = (level == 0) ? 7u : 3u;
        const unsigned sides = (level == 0) ? 8u : 4u;
        const auto first = uint32_t(mesh.vertices.size());
        for (unsigned i = 0; i <= rings; ++i) {
            const float t = float(i) / float(rings);
            const float radius = width * (0.09f + 0.91f * std::sin(kPi * std::pow(t, 1.32f)));
            const auto centre = a + (b - a) * t + normal * (width * 0.18f * t * (1.0f - t));
            for (unsigned j = 0; j < sides; ++j) {
                const float angle = 2.0f * kPi * float(j) / float(sides);
                const float c = std::cos(angle);
                const float s = std::sin(angle);
                const auto q = centre + (side * c + normal * (s * flatRatio)) * radius;
                vertex(mesh, q * p.length, side * (c * flatRatio) + normal * s,
                       float(j) / float(sides), t, bone);
            }
        }
        for (unsigned i = 0; i < rings; ++i) {
            for (unsigned j = 0; j < sides; ++j) {
                const auto l = first + i * sides + j;
                const auto r = first + i * sides + (j + 1) % sides;
                triangle(mesh, material, l, r, l + sides);
                triangle(mesh, material, r, r + sides, l + sides);
            }
        }
        for (unsigned k = 1; k + 1 < sides; ++k) {
            const auto last = first + rings * sides;
            triangle(mesh, material, first, first + k + 1, first + k);
            triangle(mesh, material, last, last + k, last + k + 1);
        }
    }

    void materials() {
        source.materials.push_back({"body", -1, {1, 1, 1, 1}, 0.65f, false});
        source.materials.push_back({"eye", -1, {0.01f, 0.009f, 0.007f, 1.0f}, 0.12f, false});
        source.materials.push_back(
            {"bill", -1, {p.billColor[0], p.billColor[1], p.billColor[2], 1.0f}, 0.42f, false});
        source.materials.push_back(
            {"primary", -1,
             {p.wingColor[0] * 0.65f, p.wingColor[1] * 0.65f, p.wingColor[2] * 0.65f, 1.0f},
             0.58f, false});
        source.materials.push_back(
            {"coverts", -1, {p.wingColor[0], p.wingColor[1], p.wingColor[2], 1.0f}, 0.60f, false});
    }

    bool paint(float headZPos, std::string& error) {
        if (!paintSkin(
                source, 0, 256,
                [&](const SkinSample& v) {
                    const float bellyMix = std::clamp(-v.normal.y * 0.85f + 0.15f, 0.0f, 1.0f);
                    float r = p.coatColor[0] + (p.bellyColor[0] - p.coatColor[0]) * bellyMix;
                    float g = p.coatColor[1] + (p.bellyColor[1] - p.coatColor[1]) * bellyMix;
                    float b = p.coatColor[2] + (p.bellyColor[2] - p.coatColor[2]) * bellyMix;
                    if (p.pattern == "streaked") {
                        const float streak = 0.86f + 0.14f * std::sin(v.position.z / p.length * 54.0f);
                        r *= streak;
                        g *= streak;
                        b *= streak;
                    } else if (p.pattern == "barred") {
                        const float bar = std::sin(v.position.z / p.length * 42.0f);
                        if (bar > 0.2f && v.normal.y > -0.2f) {
                            r *= 0.72f;
                            g *= 0.72f;
                            b *= 0.72f;
                        }
                    } else if (p.pattern == "hooded" && v.position.z > headZPos) {
                        r = 0.10f;
                        g = 0.34f;
                        b = 0.22f;
                    }
                    return Paint{std::clamp(r, 0.0f, 1.0f), std::clamp(g, 0.0f, 1.0f),
                                 std::clamp(b, 0.0f, 1.0f), 1.0f};
                },
                error)) {
            return false;
        }
        return true;
    }

    bool generate(uint64_t seed, const LiveWorld::EntityKey& key, std::string& error) {
        materials();

        skin.regions.push_back({"trunk", 0.035f * p.length, {1, 0, 0}});
        skin.triangles = {8200, 540, 420};

        // Silhouette-specific posture & neck curve (Kalan 2):
        const float neckZ = 0.172f + 0.055f * (p.neckLength - 1.0f);
        const float headZ = 0.224f + 0.095f * (p.neckLength - 1.0f);
        const float headY = y + p.rise * (0.85f + 0.15f * p.neckLength);

        root = add("Root", -1, {}, "root");
        pelvis = add("Pelvis", root, {0, y, -0.102f}, "pelvis");
        spine = add("Spine", pelvis, {0, y + 0.015f, 0}, "spine.lower");
        chest = add("Chest", spine, {0, y + 0.041f, 0.114f}, "spine.upper");
        neck = add("Neck", chest, {0, y + p.rise * 0.62f, neckZ}, "neck");
        head = add("Head", neck, {0, headY, headZ}, "head");
        const auto crown = add("HeadEnd", head,
                               points[head] + Point{0, 0.026f + 0.015f * p.faceDisc, 0.016f}, "head.tip");
        const auto beak = add("Beak", head,
                              points[head] + Point{0, -0.009f, p.head * (0.72f - 0.12f * p.faceDisc)},
                              "beak.base");
        const auto tip = add("BeakEnd", beak,
                             points[beak] + Point{0, -0.014f - 0.030f * p.billHook, p.bill},
                             "beak.tip");

        link(pelvis, spine, p.chest * 0.77f, p.chest, 0.81f);
        link(spine, chest, p.chest, p.chest * 0.89f, 0.81f);
        const float neckR = p.head * (0.78f - 0.16f * std::clamp(p.neckLength - 1.0f, 0.0f, 1.0f));
        link(chest, neck, p.chest * 0.75f, neckR);
        link(neck, head, neckR, p.head);
        // Owl wide flat facial disc: flatten head slightly along Z so it is broad across X.
        if (p.faceDisc > 0.3f) {
            link(head, crown, p.head * (1.0f + 0.18f * p.faceDisc), p.head * 0.92f,
                 1.0f - 0.25f * p.faceDisc, {0, 0, 1});
        } else {
            link(head, crown, p.head, p.head * 0.87f);
        }

        tail = add("TailBase", pelvis, {0, y, -0.19f}, "tail.base");
        tailMid = add("TailMid", tail, {0, y + 0.02f, -0.34f}, "tail.middle");
        const auto tailEnd = add("TailEnd", tailMid, {0, y + 0.065f, points[tip].z - 1.0f}, "tail.tip");

        for (int side = 0; side < 2; ++side) {
            const float x = side ? -1.0f : 1.0f;
            const std::string label = side ? "Right" : "Left";
            const std::string role = side ? "right_leg." : "left_leg.";
            const float gap = (p.webbedFeet ? 0.066f : 0.058f) * x;
            auto thigh = add(label + "Thigh", pelvis, {gap, y, -0.04f}, role + "upper");
            auto knee = add(label + "Knee", thigh, {gap, p.leg + 0.036f, 0.044f}, role + "knee");
            auto ankle = add(label + "Ankle", knee, {gap, p.leg * 0.53f, -0.05f}, role + "ankle");
            auto toe = add(label + "Toe", ankle, {gap, 0.0f, 0.017f}, role + "toe");
            auto toeEnd = add(label + "ToeEnd", toe, {gap, 0.0f, 0.108f}, role + "toe_tip");
            legs[side] = {thigh, knee, ankle, toe,
                          points[knee] * p.length, points[ankle] * p.length, points[toe] * p.length};

            skin.regions.push_back({label + "Leg", p.length * 0.008f, {1, 0, 0}});
            link(thigh, knee, 0.042f, 0.029f);
            link(knee, ankle, 0.021f, 0.015f);
            link(ankle, toe, 0.015f, 0.014f);
            parts.back().b.y = 0.014f * p.length;
            link(toe, toeEnd, 0.014f, 0.012f);
            parts.back().a.y = 0.014f * p.length;
            parts.back().b.y = 0.012f * p.length;
        }

        SkinReport report;
        if (!creatureSkin(source, parts, skin, error, &report)) {
            return false;
        }
        if (report.handles != 0) {
            error = "bird.skin: fused limbs";
            return false;
        }

        const float headZPos = points[neck].z * p.length;
        if (!paint(headZPos, error)) {
            return false;
        }

        const float width = p.chest * 0.82f;
        shoulderXM = width * 0.74f * p.length;
        foldedWingReachM = 0.0f;

        for (int side = 0; side < 2; ++side) {
            const float x = side ? -1.0f : 1.0f;
            const std::string label = side ? "Right" : "Left";
            const std::string role = side ? "right_wing." : "left_wing.";
            const Point shPt{x * width * 0.74f, y + 0.09f, 0.098f};
            auto shoulder = add(label + "WingShoulder", chest, shPt, role + "shoulder");
            auto elbow = add(label + "WingElbow", shoulder, {x * width, y + 0.08f, -0.086f},
                             role + "elbow");
            auto wrist = add(label + "WingWrist", elbow, {x * width, y + 0.059f, 0.069f},
                             role + "wrist");
            auto wingTip = add(label + "WingTip", wrist, {x * width, y + 0.06f, -0.21f},
                               role + "tip");
            add(label + "WingEnd", wingTip, {x * width * 0.53f, y + 0.08f, -0.38f}, role + "end");
            wings[side].shoulder = shoulder;
            wings[side].elbow = elbow;
            wings[side].wrist = wrist;
            wings[side].tip = wingTip;

            for (unsigned i = 0; i < 14; ++i) {
                const bool covert = i >= 9;
                const float u = covert ? float(i - 9) / 4.0f : float(i) / 8.0f;
                const float jitter = 0.005f * LiveWorld::random01(seed, key, 10u + i);
                const float rootX = x * width * (covert ? (0.82f - 0.08f * u) : (0.78f - 0.06f * u));
                const Point a{rootX, y + 0.108f - u * 0.088f, 0.105f - u * 0.048f};
                const float reach = covert ? 0.23f : (0.29f + 0.085f * p.span / p.length);
                const float tipX = x * width * (covert ? (0.78f - 0.16f * u) : (0.30f + 0.26f * u));
                const Point b{tipX, y + 0.106f - u * 0.126f,
                              a.z - reach * (1.0f - 0.28f * u) - jitter};
                const float localBack = (shPt.z - b.z) * p.length;
                if (!covert) {
                    foldedWingReachM = (std::max)(foldedWingReachM, localBack);
                }
                const auto bone = add(label + "Feather" + std::to_string(i), covert ? elbow : wingTip,
                                      a, role + "feather" + std::to_string(i));
                wings[side].feathers.push_back(bone);
                const float fWidth = covert ? 0.038f : (0.025f + 0.014f * p.wingTipBroad);
                for (unsigned lod = 0; lod < 2; ++lod) {
                    if (!lod || i == 0 || i == 4 || i == 8 || i == 11) {
                        feather(a, b, {0, 1, 0}, lod ? 0.048f : fWidth, bone,
                                covert ? 4 : 3, lod);
                    }
                }
            }

            // Eyes: forward-facing on owl facial disc, lateral on other birds.
            for (unsigned lod = 0; lod < 2; ++lod) {
                const Point eye = (p.faceDisc > 0.3f)
                    ? (points[head] + Point{x * p.head * 0.44f, p.head * 0.12f, p.head * 0.78f})
                    : (points[head] + Point{x * p.head * 0.865f, p.head * 0.205f, p.head * 0.38f});
                const float er = (0.019f + 0.014f * p.faceDisc) * p.length;
                ellipsoid(source.levels[lod], 1, head, eye * p.length,
                          Point{er, er, er}, lod ? 5 : 10, lod ? 3 : 6);
            }

            // Duck/gull webbed foot pad (LOD 0 & 1).
            if (p.webbedFeet) {
                for (unsigned lod = 0; lod < 2; ++lod) {
                    const Point toeP = points[legs[side].toe];
                    const Point webA = toeP + Point{0.0f, 0.008f, 0.005f};
                    const Point webB = toeP + Point{0.0f, 0.006f, 0.115f};
                    feather(webA, webB, {1, 0, 0}, 0.052f, legs[side].toe, 2, lod, 0.14f);
                }
            }
        }

        // Beak: straight/conical, broad flat duck bill, or 2-segment hooked raptor bill (Kalan 2).
        for (unsigned lod = 0; lod < 2; ++lod) {
            const float bw = 0.036f * p.billWidth;
            const float bFlat = (p.billWidth > 1.3f) ? 0.28f : 0.65f;
            if (p.billHook > 0.4f) {
                const Point mid = points[beak] + (points[tip] - points[beak]) * 0.55f +
                                  Point{0.0f, 0.012f * p.billHook, 0.0f};
                feather(points[beak], mid, {0, 1, 0}, bw, beak, 2, lod, 0.70f);
                feather(mid, points[tip], {0, 1, 0}, bw * 0.62f, beak, 2, lod, 0.65f);
            } else {
                feather(points[beak], points[tip], {1, 0, 0}, bw, beak, 2, lod, bFlat);
            }
            const int count = lod ? 1 : 7;
            for (int i = 0; i < count; ++i) {
                const float f = lod ? 0.0f : float(i - 3) / 3.0f;
                feather(points[tail] + Point{0.032f * f, 0, 0},
                        points[tailEnd] + Point{0.073f * f, -f * f * 0.02f, 0}, {1, 0, 0},
                        lod ? 0.08f : 0.03f, tailMid, 3, lod);
            }
        }

        // Deliberate LOD 2 (48 tris <= 60 budget): distant silhouette without sub-pixel legs.
        {
            auto& lod2 = source.levels[2];
            lod2.vertices.clear();
            lod2.indices.clear();
            lod2.slices.clear();
            const Point trunkC = (points[pelvis] + points[chest]) * (0.5f * p.length);
            const Point trunkR{p.chest * 0.85f * p.length, p.chest * 0.95f * p.length,
                               0.19f * p.length};
            ellipsoid(lod2, 0, spine, trunkC, trunkR, 6, 3);
            const Point headC = points[head] * p.length;
            const Point headR{p.head * 0.95f * p.length, p.head * 0.95f * p.length,
                              (p.head + p.bill * 0.55f) * p.length};
            ellipsoid(lod2, 0, head, headC, headR, 5, 3);
            const Point tBase = points[tail] * p.length;
            const Point tTip = points[tailEnd] * p.length;
            const float tw = 0.06f * p.length;
            const uint32_t a = vertex(lod2, tBase + Point{-tw * 0.5f, 0, 0}, {0, 1, 0}, 0.2f, 0.2f, tailMid);
            const uint32_t b = vertex(lod2, tBase + Point{tw * 0.5f, 0, 0}, {0, 1, 0}, 0.8f, 0.2f, tailMid);
            const uint32_t c = vertex(lod2, tTip + Point{tw, 0, 0}, {0, 1, 0}, 0.8f, 0.8f, tailMid);
            const uint32_t d = vertex(lod2, tTip + Point{-tw, 0, 0}, {0, 1, 0}, 0.2f, 0.8f, tailMid);
            triangle(lod2, 3, a, b, c);
            triangle(lod2, 3, a, c, d);
            const uint32_t a2 = vertex(lod2, tBase + Point{-tw * 0.5f, 0, 0}, {0, -1, 0}, 0.2f, 0.2f, tailMid);
            const uint32_t b2 = vertex(lod2, tBase + Point{tw * 0.5f, 0, 0}, {0, -1, 0}, 0.8f, 0.2f, tailMid);
            const uint32_t c2 = vertex(lod2, tTip + Point{tw, 0, 0}, {0, -1, 0}, 0.8f, 0.8f, tailMid);
            const uint32_t d2 = vertex(lod2, tTip + Point{-tw, 0, 0}, {0, -1, 0}, 0.2f, 0.8f, tailMid);
            triangle(lod2, 3, a2, c2, b2);
            triangle(lod2, 3, a2, d2, c2);
        }
        return true;
    }

    ClipTrack makeClip(Clip clip, float seconds, float strideM, uint32_t frames) const {
        ClipTrack track;
        track.clip = clip;
        track.seconds = seconds;
        track.strideM = strideM;
        track.frames = frames;
        const size_t jc = source.joints.size();
        track.poses.resize(size_t(frames) * jc);

        // Exact unfolded wing extension along shoulder-local -Z (which rotates to +-X when
        // shoulder rotates by -sg*90 deg) so Fly & Glide achieve p.span within +-5% (Kalan 1).
        const float targetHalfSpan = p.span * 0.5f;
        const float rawUnfoldedHalf = shoulderXM + foldedWingReachM;
        const float wingExtendM = (std::max)(0.0f, targetHalfSpan - rawUnfoldedHalf);

        for (uint32_t f = 0; f < frames; ++f) {
            const float t = float(f) / float(frames);
            std::vector<JointPose> frame(jc);
            for (size_t j = 0; j < jc; ++j) {
                frame[j] = rest(source.joints[j]);
            }

            float pelvisPitch = 0.0f;
            float pelvisY = 0.0f;
            float headPitch = 0.0f;
            float headYaw = 0.0f;
            float tailPitch = 0.0f;
            float wingOpen = 0.0f;
            float wingFlap = 0.0f;
            bool tuckLegs = false;
            bool walkGait = false;
            bool swimPaddle = false;

            switch (clip) {
            case Clip::Idle:
                pelvisY = p.length * 0.005f * wave(2.0f, t);
                headYaw = 14.0f * wave(1.0f, t, 0.2f);
                headPitch = 5.0f * wave(2.0f, t);
                tailPitch = 4.0f * wave(2.0f, t, 0.1f);
                break;
            case Clip::Rest:
                pelvisY = -p.length * 0.025f + p.length * 0.003f * wave(1.0f, t);
                headPitch = 12.0f;
                headYaw = 18.0f;
                tailPitch = -4.0f;
                break;
            case Clip::Alert: {
                const float pulse = bump(t, 0.10f, 0.85f);
                pelvisPitch = -10.0f * pulse;
                headPitch = -10.0f * pulse;
                headYaw = 16.0f * wave(2.0f, t);
                tailPitch = 10.0f * pulse;
                wingOpen = 0.18f * pulse;
                break;
            }
            case Clip::Graze:
                pelvisPitch = 18.0f + 8.0f * wave(2.0f, t);
                headPitch = 22.0f + 10.0f * wave(3.0f, t);
                tailPitch = -12.0f;
                break;
            case Clip::Walk:
                walkGait = true;
                headPitch = 4.0f * wave(2.0f, t);
                tailPitch = 3.0f * wave(2.0f, t, 0.25f);
                break;
            case Clip::Fly:
                tuckLegs = true;
                pelvisPitch = 18.0f;
                pelvisY = -p.length * 0.02f * wave(1.0f, t, 0.2f);
                wingOpen = 1.0f;
                // Passes cleanly through 0 deg (full horizontal wingspan) at t = 0 and 0.5.
                wingFlap = 44.0f * wave(1.0f, t);
                tailPitch = -6.0f + 4.0f * wave(1.0f, t);
                break;
            case Clip::Glide:
                tuckLegs = true;
                pelvisPitch = 12.0f;
                wingOpen = 1.0f;
                wingFlap = 3.0f + 2.5f * wave(2.0f, t);
                tailPitch = -4.0f;
                break;
            case Clip::Swim:
                swimPaddle = true;
                pelvisY = -p.leg * 0.55f * p.length + p.length * 0.006f * wave(2.0f, t);
                headYaw = 6.0f * wave(1.0f, t);
                tailPitch = 5.0f * wave(2.0f, t, 0.3f);
                break;
            default:
                break;
            }

            if (!walkGait) {
                frame[pelvis].position[1] += pelvisY;
                eulerXYZ(pelvisPitch, 0.0f, 0.0f).store(frame[pelvis].rotation);
            }
            eulerXYZ(headPitch, headYaw, 0.0f).store(frame[head].rotation);
            eulerXYZ(tailPitch, 0.0f, 0.0f).store(frame[tail].rotation);

            // Wing unfolding & flap: shoulder rotates -sg*90 deg so -Z maps to +-X, and
            // scaling shoulder along its local Z stretches the entire connected wing chain
            // continuously (zero gaps between body, coverts, and primaries) to exact p.span.
            for (int side = 0; side < 2; ++side) {
                const float sg = side ? -1.0f : 1.0f;
                eulerXYZ(0.0f, -sg * 90.0f * wingOpen, sg * wingFlap)
                    .store(frame[wings[side].shoulder].rotation);
                if (wingOpen > 0.0f && foldedWingReachM > 1e-5f) {
                    const float spanScale = 1.0f + (wingExtendM / foldedWingReachM) * wingOpen;
                    frame[wings[side].shoulder].scale[2] = spanScale;
                }
                for (size_t fi = 0; fi < wings[side].feathers.size(); ++fi) {
                    const bool covert = fi >= 9;
                    const float fan = covert ? 0.0f : (float(fi) / 8.0f);
                    // Subtle trailing-edge fan on inner primaries; outermost primary stays straight.
                    eulerXYZ(0.0f, sg * 14.0f * wingOpen * fan, 0.0f)
                        .store(frame[wings[side].feathers[fi]].rotation);
                }
            }

            for (int side = 0; side < 2; ++side) {
                const auto& leg = legs[side];
                if (tuckLegs) {
                    eulerXYZ(-48.0f, 0.0f, 0.0f).store(frame[leg.thigh].rotation);
                    eulerXYZ(62.0f, 0.0f, 0.0f).store(frame[leg.knee].rotation);
                    eulerXYZ(-45.0f, 0.0f, 0.0f).store(frame[leg.ankle].rotation);
                } else if (swimPaddle) {
                    const float pPhase = t + (side ? 0.5f : 0.0f);
                    const float kick = 28.0f * wave(1.0f, pPhase);
                    eulerXYZ(18.0f + kick * 0.4f, 0.0f, 0.0f).store(frame[leg.thigh].rotation);
                    eulerXYZ(-22.0f - kick, 0.0f, 0.0f).store(frame[leg.knee].rotation);
                    eulerXYZ(26.0f + kick * 0.8f, 0.0f, 0.0f).store(frame[leg.ankle].rotation);
                } else if (walkGait) {
                    const float q = std::fmod(t + (side ? 0.5f : 0.0f), 1.0f);
                    constexpr float kStance = 0.6f;
                    Point goal = leg.toeM;
                    if (q < kStance) {
                        goal.z = leg.toeM.z + strideM * (0.5f * kStance - q);
                        goal.y = 0.0f;
                    } else {
                        const float s = (q - kStance) / (1.0f - kStance);
                        goal.z = leg.toeM.z + strideM * (-0.5f * kStance + kStance * s);
                        goal.y = (std::max)(0.002f, strideM * 0.22f) * std::sin(kPi * s);
                    }
                    const Point hipW = leg.kneeM;
                    const float upper = std::sqrt(dot(leg.ankleM - leg.kneeM, leg.ankleM - leg.kneeM));
                    const float lower = std::sqrt(dot(leg.toeM - leg.ankleM, leg.toeM - leg.ankleM));
                    Point delta = goal - hipW;
                    const float d = std::sqrt(dot(delta, delta));
                    const float minD = std::abs(upper - lower) + upper * 0.02f;
                    const float maxD = (upper + lower) * 0.996f;
                    if (d > maxD && d > 1e-6f) {
                        goal = hipW + delta * (maxD / d);
                    } else if (d < minD && d > 1e-6f) {
                        goal = hipW + delta * (minD / d);
                    }
                    Point ankleNow = leg.ankleM;
                    if (solveLeg(hipW, goal, {0.0f, 0.0f, -1.0f}, upper, lower, ankleNow)) {
                        const Quat r1 = fromToQuat(leg.ankleM - leg.kneeM, ankleNow - hipW);
                        const Point rotLower = rotateVec(r1, leg.toeM - leg.ankleM);
                        const Quat r2World = fromToQuat(rotLower, goal - ankleNow);
                        const Quat r2Local = mulQuat(conjQuat(r1), mulQuat(r2World, r1));
                        r1.store(frame[leg.knee].rotation);
                        r2Local.store(frame[leg.ankle].rotation);
                    }
                }
            }

            std::copy(frame.begin(), frame.end(), track.poses.begin() + size_t(f) * jc);
        }
        return track;
    }
};

class BirdFamilyImpl final : public Family {
  public:
    BodyPlan plan() const override { return BodyPlan::Bird; }
    uint32_t version() const override { return 3; }
    std::vector<std::string> presets() const override { return birdPresets(); }
    std::vector<Parameter> parameters() const override { return birdParameters(); }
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
        BirdParams p;
        if (!resolveParams(recipe, p, error)) {
            return false;
        }

        LiveWorld::EntityKey key;
        key.source = LiveWorld::sourceId(recipe.id.empty() ? "bird" : recipe.id);
        key.candidate = 0;
        if (recipe.seed != 1) {
            const float sizeScale = 0.94f + 0.12f * LiveWorld::random01(recipe.seed, key, 1u);
            const float spanScale = 0.95f + 0.10f * LiveWorld::random01(recipe.seed, key, 2u);
            p.length = std::clamp(p.length * sizeScale, 0.08f, 0.90f);
            p.span = std::clamp(p.span * spanScale, 0.12f, 1.90f);
        }

        BirdBuilder builder(p);
        if (paintOnly) {
            builder.source = std::move(out);
            builder.source.images.clear();
            builder.source.materials.clear();
            builder.materials();
            const float neckZ = 0.172f + 0.055f * (p.neckLength - 1.0f);
            if (!builder.paint(neckZ * p.length, error)) {
                return false;
            }
            out = std::move(builder.source);
            return true;
        }
        if (!builder.generate(recipe.seed, key, error)) {
            return false;
        }

        const float strideM = (std::max)(0.01f, p.length * p.strideRatio);
        const float flySec = std::clamp(1.0f / p.wingbeatHz, 0.04f, 0.60f);
        builder.source.clips.push_back(builder.makeClip(Clip::Idle, 2.4f, 0.0f, 16));
        builder.source.clips.push_back(builder.makeClip(Clip::Walk, 0.55f, strideM, 16));
        builder.source.clips.push_back(builder.makeClip(Clip::Fly, flySec, 0.0f, 16));
        builder.source.clips.push_back(builder.makeClip(Clip::Glide, 1.8f, 0.0f, 12));
        builder.source.clips.push_back(builder.makeClip(Clip::Swim, 1.4f, 0.0f, 16));
        builder.source.clips.push_back(builder.makeClip(Clip::Rest, 2.4f, 0.0f, 12));
        builder.source.clips.push_back(builder.makeClip(Clip::Alert, 1.2f, 0.0f, 16));
        builder.source.clips.push_back(builder.makeClip(Clip::Graze, 2.0f, 0.0f, 16));

        if (!checkSource(builder.source, BodyPlan::Bird, error)) {
            return false;
        }

        out = std::move(builder.source);
        error.clear();
        return true;
    }
};

} // namespace

const Family& birdFamily() {
    static const BirdFamilyImpl instance;
    return instance;
}

} // namespace Fauna::Authoring
