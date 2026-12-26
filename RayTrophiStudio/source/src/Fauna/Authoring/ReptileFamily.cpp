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
    void store(float* dst) const { dst[0] = x; dst[1] = y; dst[2] = z; dst[3] = w; }
};

Quat normQ(Quat q) {
    const float l = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return (l > 1e-8f) ? Quat{q.x / l, q.y / l, q.z / l, q.w / l} : Quat{};
}

Quat mulQ(Quat a, Quat b) {
    return normQ({
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    });
}

Quat conjQ(Quat q) { return {-q.x, -q.y, -q.z, q.w}; }

Point rotV(Quat q, Point v) {
    const Point u{q.x, q.y, q.z};
    const Point t = Kit::cross(u, v) * 2.0f;
    return v + t * q.w + Kit::cross(u, t);
}

Quat axisQ(Point axis, float rad) {
    const Point n = Kit::unit(axis);
    if (Kit::dot(n, n) < 0.5f) return {};
    const float s = std::sin(rad * 0.5f);
    return normQ({n.x * s, n.y * s, n.z * s, std::cos(rad * 0.5f)});
}

Quat eulerXYZ(float rx, float ry, float rz) {
    return mulQ(axisQ({0, 0, 1}, rz * kDegToRad),
                mulQ(axisQ({0, 1, 0}, ry * kDegToRad), axisQ({1, 0, 0}, rx * kDegToRad)));
}

Quat fromToQ(Point a, Point b) {
    const Point na = Kit::unit(a), nb = Kit::unit(b);
    const float d = std::clamp(Kit::dot(na, nb), -1.0f, 1.0f);
    if (d > 0.9999f) return {};
    if (d < -0.9999f) {
        Point o = Kit::cross({1, 0, 0}, na);
        if (Kit::dot(o, o) < 1e-4f) o = Kit::cross({0, 1, 0}, na);
        return axisQ(o, kPi);
    }
    const Point c = Kit::cross(na, nb);
    return normQ({c.x, c.y, c.z, 1.0f + d});
}

float lerpF(float a, float b, float t) { return a + (b - a) * t; }
uint8_t toByte(float v) { return static_cast<uint8_t>(std::round(std::clamp(v, 0.0f, 1.0f) * 255.0f)); }

struct ReptileParams {
    float length = 0.24f;
    float bodyRadius = 0.06f; // relative to length
    float headRatio = 0.14f;
    bool hasLegs = true;
    float legSpan = 0.28f;
    std::string pattern = "diamond";
    std::array<float, 3> primaryColor{0.34f, 0.44f, 0.24f};
    std::array<float, 3> bellyColor{0.76f, 0.74f, 0.58f};
    std::array<float, 3> accentColor{0.18f, 0.22f, 0.12f};
    float roughness = 0.40f;
    float strideRatio = 0.24f;
};

const std::vector<std::string>& reptilePresets() {
    static const std::vector<std::string> list{"lizard", "gecko", "viper", "grass_snake"};
    return list;
}

const std::vector<Parameter>& reptileParameters() {
    using T = Parameter::Type;
    static const std::vector<Parameter> list{
        {"length", "Total Length", "Body", "m", T::Number, 0.24, 0.08, 2.20, {}},
        {"body_radius", "Body Radius Ratio", "Body", "", T::Number, 0.06, 0.015, 0.12, {}},
        {"head_ratio", "Head Ratio", "Head", "", T::Number, 0.14, 0.04, 0.24, {}},
        {"has_legs", "Has Legs", "Legs", "", T::Toggle, true, 0.0, 1.0, {}},
        {"leg_span", "Leg Span Ratio", "Legs", "", T::Number, 0.28, 0.10, 0.55, {}},
        {"pattern", "Scale Pattern", "Coat", "", T::Choice, "diamond", 0.0, 1.0,
         {"solid", "diamond", "striped", "spotted"}},
        {"primary_color", "Primary Colour", "Coat", "", T::Colour,
         Json::array({0.34, 0.44, 0.24}), 0.0, 1.0, {}},
        {"belly_color", "Belly Colour", "Coat", "", T::Colour,
         Json::array({0.76, 0.74, 0.58}), 0.0, 1.0, {}},
        {"accent_color", "Accent Colour", "Coat", "", T::Colour,
         Json::array({0.18, 0.22, 0.12}), 0.0, 1.0, {}},
        {"roughness", "Scale Roughness", "Coat", "", T::Number, 0.40, 0.18, 0.75, {}},
        {"stride_ratio", "Walk Stride", "Motion", "", T::Number, 0.24, 0.10, 0.45, {}}
    };
    return list;
}

Json presetOverrides(const std::string& preset) {
    if (preset.empty() || preset == "lizard") {
        return {
            {"length", 0.24}, {"body_radius", 0.062}, {"head_ratio", 0.14},
            {"has_legs", true}, {"leg_span", 0.28}, {"pattern", "striped"},
            {"primary_color", {0.34, 0.46, 0.24}}, {"belly_color", {0.76, 0.74, 0.58}},
            {"accent_color", {0.16, 0.22, 0.12}}, {"roughness", 0.42}, {"stride_ratio", 0.24}
        };
    }
    if (preset == "gecko") {
        return {
            {"length", 0.14}, {"body_radius", 0.078}, {"head_ratio", 0.19},
            {"has_legs", true}, {"leg_span", 0.36}, {"pattern", "spotted"},
            {"primary_color", {0.78, 0.64, 0.32}}, {"belly_color", {0.90, 0.86, 0.72}},
            {"accent_color", {0.26, 0.18, 0.10}}, {"roughness", 0.36}, {"stride_ratio", 0.28}
        };
    }
    if (preset == "viper") {
        return {
            {"length", 0.85}, {"body_radius", 0.026}, {"head_ratio", 0.065},
            {"has_legs", false}, {"leg_span", 0.12}, {"pattern", "diamond"},
            {"primary_color", {0.48, 0.42, 0.32}}, {"belly_color", {0.72, 0.68, 0.58}},
            {"accent_color", {0.16, 0.12, 0.09}}, {"roughness", 0.34}, {"stride_ratio", 0.20}
        };
    }
    if (preset == "grass_snake") {
        return {
            {"length", 1.05}, {"body_radius", 0.020}, {"head_ratio", 0.052},
            {"has_legs", false}, {"leg_span", 0.12}, {"pattern", "striped"},
            {"primary_color", {0.26, 0.38, 0.24}}, {"belly_color", {0.78, 0.80, 0.66}},
            {"accent_color", {0.12, 0.16, 0.11}}, {"roughness", 0.28}, {"stride_ratio", 0.22}
        };
    }
    return Json::object();
}

bool validVal(const Parameter& p, const Json& v) {
    using T = Parameter::Type;
    switch (p.type) {
    case T::Toggle: return v.is_boolean();
    case T::Choice:
        return v.is_string() && std::find(p.choices.begin(), p.choices.end(),
                                          v.get_ref<const std::string&>()) != p.choices.end();
    case T::Colour:
        return v.is_array() && v.size() == 3 &&
               std::all_of(v.begin(), v.end(), [](const Json& c) {
                   return c.is_number() && std::isfinite(c.get<double>()) &&
                          c.get<double>() >= 0.0 && c.get<double>() <= 1.0;
               });
    case T::Integer:
        if (!v.is_number_integer()) return false;
        [[fallthrough]];
    case T::Number:
        return v.is_number() && std::isfinite(v.get<double>()) &&
               v.get<double>() >= p.low && v.get<double>() <= p.high;
    }
    return false;
}

bool isKnown(const std::string& name) {
    const auto& ps = reptilePresets();
    return std::find(ps.begin(), ps.end(), name) != ps.end();
}

bool resolveParams(const Recipe& recipe, ReptileParams& out, std::string& error) {
    if (recipe.plan != BodyPlan::Reptile) { error = "plan"; return false; }
    const std::string base = recipe.preset.empty() ? "lizard" : recipe.preset;
    if (!isKnown(base)) { error = "preset"; return false; }
    const auto& schema = reptileParameters();
    Json defs = Json::object();
    for (const auto& p : schema) defs[p.id] = p.fallback;
    auto mapOf = [&](const std::string& name) {
        Json m = defs;
        const Json ov = presetOverrides(name);
        for (const auto& [k, v] : ov.items()) m[k] = v;
        return m;
    };
    Json res = mapOf(base);
    if (!recipe.mix.is_null() && !recipe.mix.empty()) {
        if (!recipe.mix.is_object()) { error = "mix"; return false; }
        double sum = 0.0;
        std::vector<std::pair<std::string, double>> ws;
        for (const auto& [k, v] : recipe.mix.items()) {
            if (!isKnown(k) || !v.is_number() || !std::isfinite(v.get<double>()) ||
                v.get<double>() < 0.0 || v.get<double>() > 1.0) {
                error = "mix." + k;
                return false;
            }
            sum += v.get<double>();
            ws.emplace_back(k, v.get<double>());
        }
        if (sum > 1.0001) { error = "mix"; return false; }
        const double bw = (std::max)(0.0, 1.0 - sum);
        Json bl = res;
        for (const auto& p : schema) {
            if (p.type == Parameter::Type::Number) {
                double a = res[p.id].get<double>() * bw;
                for (const auto& [k, w] : ws) a += mapOf(k)[p.id].get<double>() * w;
                bl[p.id] = std::clamp(a, p.low, p.high);
            } else if (p.type == Parameter::Type::Colour) {
                std::array<double, 3> a{};
                for (size_t c = 0; c < 3; ++c) a[c] = res[p.id][c].get<double>() * bw;
                for (const auto& [k, w] : ws) {
                    const Json o = mapOf(k)[p.id];
                    for (size_t c = 0; c < 3; ++c) a[c] += o[c].get<double>() * w;
                }
                bl[p.id] = Json::array({std::clamp(a[0], 0.0, 1.0),
                                        std::clamp(a[1], 0.0, 1.0),
                                        std::clamp(a[2], 0.0, 1.0)});
            }
        }
        res = std::move(bl);
    }
    if (!recipe.params.is_null()) {
        if (!recipe.params.is_object()) { error = "params"; return false; }
        for (const auto& [k, v] : recipe.params.items()) {
            const auto it = std::find_if(schema.begin(), schema.end(),
                                         [&](const Parameter& p) { return p.id == k; });
            if (it == schema.end() || !validVal(*it, v)) { error = "params." + k; return false; }
            res[k] = v;
        }
    }
    ReptileParams p;
    p.length = res["length"].get<float>();
    p.bodyRadius = res["body_radius"].get<float>();
    p.headRatio = res["head_ratio"].get<float>();
    p.hasLegs = res["has_legs"].get<bool>();
    p.legSpan = res["leg_span"].get<float>();
    p.pattern = res["pattern"].get<std::string>();
    for (size_t c = 0; c < 3; ++c) {
        p.primaryColor[c] = res["primary_color"][c].get<float>();
        p.bellyColor[c] = res["belly_color"][c].get<float>();
        p.accentColor[c] = res["accent_color"][c].get<float>();
    }
    p.roughness = res["roughness"].get<float>();
    p.strideRatio = res["stride_ratio"].get<float>();
    out = std::move(p);
    return true;
}

Image buildAtlas(const ReptileParams& p) {
    constexpr uint32_t kSize = 128;
    Image img{kSize, kSize, std::vector<uint8_t>(kSize * kSize * 4u, 255)};
    for (uint32_t y = 0; y < kSize; ++y) {
        const float v = (float(y) + 0.5f) / float(kSize);
        for (uint32_t x = 0; x < kSize; ++x) {
            const float u = (float(x) + 0.5f) / float(kSize);
            const float belly = std::pow(std::abs(u - 0.5f) * 2.0f, 1.8f);
            std::array<float, 3> col{};
            for (size_t k = 0; k < 3; ++k) col[k] = lerpF(p.primaryColor[k], p.bellyColor[k], belly);
            if (p.pattern == "diamond" && belly < 0.55f) {
                const float d = std::abs(std::fmod(v * 14.0f, 1.0f) - 0.5f) +
                                std::abs(u - 0.5f) * 2.2f;
                if (d < 0.38f) col = p.accentColor;
            } else if (p.pattern == "striped" && std::abs(u - 0.5f) < 0.14f) {
                col = p.accentColor;
            } else if (p.pattern == "spotted" && belly < 0.6f) {
                const float su = std::fmod(u * 9.0f, 1.0f) - 0.5f;
                const float sv = std::fmod(v * 12.0f, 1.0f) - 0.5f;
                if (su * su + sv * sv < 0.08f) col = p.accentColor;
            }
            const size_t idx = (size_t(y) * kSize + x) * 4u;
            img.rgba[idx + 0] = toByte(col[0]);
            img.rgba[idx + 1] = toByte(col[1]);
            img.rgba[idx + 2] = toByte(col[2]);
        }
    }
    return img;
}

void addSegTube(Level& lvl, uint32_t mat, uint16_t b0, uint16_t b1, Point a, Point b,
                float r0, float r1, unsigned sides) {
    const Point dir = Kit::unit(b - a);
    const Point ref = std::abs(dir.y) < 0.9f ? Point{0, 1, 0} : Point{1, 0, 0};
    const Point right = Kit::unit(Kit::cross(dir, ref));
    const Point up = Kit::unit(Kit::cross(right, dir));
    const uint32_t base = static_cast<uint32_t>(lvl.vertices.size());
    for (int ring = 0; ring < 2; ++ring) {
        const Point c = ring ? b : a;
        const float r = ring ? r1 : r0;
        const uint16_t bone = ring ? b1 : b0;
        for (unsigned s = 0; s <= sides; ++s) {
            const float ang = (s == sides) ? 0.0f : 2.0f * kPi * float(s) / float(sides);
            const Point n = right * std::sin(ang) + up * std::cos(ang);
            Kit::vertex(lvl, c + n * r, n, float(s) / float(sides), float(ring), bone);
        }
    }
    for (unsigned s = 0; s < sides; ++s) {
        const uint32_t a0 = base + s, a1 = a0 + 1;
        const uint32_t b0i = base + (sides + 1) + s, b1i = b0i + 1;
        Kit::triangle(lvl, mat, a0, a1, b1i);
        Kit::triangle(lvl, mat, a0, b1i, b0i);
    }
}

class ReptileFamilyImpl final : public Family {
  public:
    BodyPlan plan() const override { return BodyPlan::Reptile; }
    uint32_t version() const override { return 1; }
    std::vector<std::string> presets() const override { return reptilePresets(); }
    std::vector<Parameter> parameters() const override { return reptileParameters(); }
    Json presetParams(const std::string& preset) const override { return presetOverrides(preset); }

    bool build(const Recipe& recipe, CreatureSource& out, std::string& error) const override {
        return generate(recipe, out, false, error);
    }

    bool repaint(const Recipe& recipe, CreatureSource& out, std::string& error) const override {
        return generate(recipe, out, true, error);
    }

    bool generate(const Recipe& recipe, CreatureSource& out, bool paintOnly,
                  std::string& error) const {
        ReptileParams p;
        if (!resolveParams(recipe, p, error)) return false;

        LiveWorld::EntityKey key{LiveWorld::sourceId(recipe.id.empty() ? "reptile" : recipe.id), {}, 0};
        if (recipe.seed != 1) {
            p.length = std::clamp(p.length * (0.92f + 0.16f * LiveWorld::random01(recipe.seed, key, 1u)),
                                  0.08f, 2.20f);
        }

        if (paintOnly) {
            out.images.at(0) = buildAtlas(p);
            return true;
        }
        CreatureSource src;
        src.images.push_back(buildAtlas(p));
        src.materials.push_back({"body", 0, {1, 1, 1, 1}, p.roughness, false});
        src.materials.push_back({"eye", -1, {0.08f, 0.06f, 0.03f, 1.0f}, 0.12f, false});

        const float L = p.length;
        const float maxR = L * p.bodyRadius;
        const float spineY = p.hasLegs ? (maxR * 1.35f) : (maxR * 0.95f);

        constexpr int kSpineSegs = 8;
        std::array<uint16_t, kSpineSegs> spine{};
        std::array<float, kSpineSegs> spineZ{};
        const uint16_t root = Kit::joint(src, "root", -1, {0, 0, 0}, "root");
        for (int i = 0; i < kSpineSegs; ++i) {
            const float u = float(i) / float(kSpineSegs - 1);
            spineZ[i] = lerpF(L * 0.42f, -L * 0.58f, u);
            const int parent = (i == 0) ? int(root) : int(spine[i - 1]);
            const Point local = (i == 0) ? Point{0, spineY, spineZ[0]}
                                         : Point{0, 0, spineZ[i] - spineZ[i - 1]};
            const std::string role = (i == 0) ? "head"
                                   : (i == 2) ? "pelvis"
                                              : ("spine." + std::to_string(i));
            spine[i] = Kit::joint(src, "spine_" + std::to_string(i), parent, local, role);
        }

        struct Leg {
            uint16_t upper = 0, lower = 0, paw = 0;
            Point hipW{}, kneeW{}, pawW{};
            float side = 1.0f;
            bool hind = false;
        };
        std::vector<Leg> legs;
        if (p.hasLegs) {
            const std::array<const char*, 2> sideTag{"L", "R"};
            const std::array<const char*, 2> sideRole{"left", "right"};
            const float span = L * p.legSpan * 0.5f;
            for (int pair = 0; pair < 2; ++pair) {
                const bool hind = (pair == 1);
                const uint16_t parent = hind ? spine[3] : spine[1];
                const float zHip = hind ? spineZ[3] : spineZ[1];
                for (int s = 0; s < 2; ++s) {
                    const float sg = s ? -1.0f : 1.0f;
                    Leg l;
                    l.side = sg;
                    l.hind = hind;
                    l.hipW = {sg * maxR * 0.85f, spineY * 0.85f, zHip};
                    l.kneeW = {sg * (maxR + span * 0.55f), spineY * 0.95f,
                               zHip + (hind ? -span * 0.25f : span * 0.20f)};
                    l.pawW = {sg * (maxR + span * 0.85f), 0.0f,
                              zHip + (hind ? -span * 0.10f : span * 0.35f)};
                    const std::string pfx = std::string(sideRole[s]) + (hind ? "_hind_leg." : "_front_leg.");
                    l.upper = Kit::joint(src, std::string(hind ? "hind" : "front") + "Upper." + sideTag[s],
                                         parent, l.hipW - Point{0, spineY, zHip}, pfx + "upper");
                    l.lower = Kit::joint(src, std::string(hind ? "hind" : "front") + "Lower." + sideTag[s],
                                         l.upper, l.kneeW - l.hipW, pfx + "lower");
                    l.paw = Kit::joint(src, std::string(hind ? "hind" : "front") + "Paw." + sideTag[s],
                                       l.lower, l.pawW - l.kneeW, pfx + "paw");
                    legs.push_back(l);
                }
            }
        }

        for (int lod = 0; lod < 3; ++lod) {
            auto& lvl = src.levels[lod];
            const unsigned rings = (lod == 0) ? 20u : ((lod == 1) ? 10u : 5u);
            const unsigned sides = (lod == 0) ? 12u : ((lod == 1) ? 6u : 4u);
            std::vector<uint32_t> rStart(rings, 0);
            for (unsigned k = 0; k < rings; ++k) {
                const float u = float(k) / float(rings - 1);
                const float z = lerpF(L * 0.48f, -L * 0.58f, u);
                const float env = (u < 0.14f) ? (0.45f + 0.55f * std::sin(u / 0.14f * kPi * 0.5f))
                                              : std::pow(1.0f - (u - 0.14f) / 0.86f, 0.85f);
                const float rx = (std::max)(L * 0.004f, maxR * env);
                const float ry = rx * 0.82f;
                const int segIdx = std::clamp(int(u * float(kSpineSegs - 1)), 0, kSpineSegs - 1);
                rStart[k] = static_cast<uint32_t>(lvl.vertices.size());
                for (unsigned s = 0; s <= sides; ++s) {
                    const float ang = (s == sides) ? 0.0f : 2.0f * kPi * float(s) / float(sides);
                    const Point n{std::sin(ang), std::cos(ang), 0.0f};
                    Kit::vertex(lvl, {n.x * rx, spineY + n.y * ry, z}, n,
                                float(s) / float(sides), u, spine[segIdx]);
                }
            }
            for (unsigned k = 0; k + 1 < rings; ++k) {
                for (unsigned s = 0; s < sides; ++s) {
                    const uint32_t a0 = rStart[k] + s, a1 = a0 + 1;
                    const uint32_t b0 = rStart[k + 1] + s, b1 = b0 + 1;
                    Kit::triangle(lvl, 0, a0, b1, a1);
                    Kit::triangle(lvl, 0, a0, b0, b1);
                }
            }
            if (lod < 2) {
                const float headR = L * p.headRatio * 0.35f;
                const float er = headR * 0.28f;
                for (int s = 0; s < 2; ++s) {
                    const float sg = s ? -1.0f : 1.0f;
                    Kit::ellipsoid(lvl, 1, spine[0],
                                   {sg * maxR * 0.72f, spineY + maxR * 0.42f, spineZ[0] + headR * 0.35f},
                                   {er, er, er}, (lod == 0) ? 8u : 4u, (lod == 0) ? 6u : 3u);
                }
                const unsigned ls = (lod == 0) ? 6u : 4u;
                for (const auto& l : legs) {
                    addSegTube(lvl, 0, l.upper, l.lower, l.hipW, l.kneeW, maxR * 0.42f, maxR * 0.32f, ls);
                    addSegTube(lvl, 0, l.lower, l.paw, l.kneeW, l.pawW, maxR * 0.30f, maxR * 0.20f, ls);
                }
            }
        }

        const float strideM = (std::max)(0.01f, L * p.strideRatio);
        auto buildClip = [&](Clip clip, float sec, float stride, uint32_t frames) {
            ClipTrack tr;
            tr.clip = clip;
            tr.seconds = sec;
            tr.strideM = stride;
            tr.frames = frames;
            const size_t jc = src.joints.size();
            tr.poses.resize(size_t(frames) * jc);
            for (uint32_t f = 0; f < frames; ++f) {
                const float t = float(f) / float(frames);
                std::vector<JointPose> fr(jc);
                for (size_t j = 0; j < jc; ++j) fr[j] = Kit::rest(src.joints[j]);

                const float amp = (clip == Clip::Swim) ? 26.0f
                                : (clip == Clip::Alert) ? 14.0f
                                : (clip == Clip::Rest) ? 3.0f
                                                       : 8.0f;
                if (clip != Clip::Walk && clip != Clip::Run) {
                    for (int i = 0; i < kSpineSegs; ++i) {
                        const float along = float(i) / float(kSpineSegs - 1);
                        const float yaw = Kit::spineWave(t, along, 1.2f, amp * (0.35f + 0.65f * along));
                        eulerXYZ(0.0f, yaw, 0.0f).store(fr[spine[i]].rotation);
                    }
                } else {
                    for (int i = 4; i < kSpineSegs; ++i) {
                        const float along = float(i) / float(kSpineSegs - 1);
                        eulerXYZ(0.0f, Kit::spineWave(t, along, 1.0f, 16.0f), 0.0f)
                            .store(fr[spine[i]].rotation);
                    }
                    for (const auto& l : legs) {
                        const float off = ((l.hind ? 1 : 0) + (l.side < 0 ? 1 : 0)) % 2 ? 0.5f : 0.0f;
                        const float q = std::fmod(t + off, 1.0f);
                        constexpr float kSt = 0.6f;
                        Point goal = l.pawW;
                        if (q < kSt) {
                            goal.z = l.pawW.z + stride * (0.5f * kSt - q);
                            goal.y = 0.0f;
                        } else {
                            const float s = (q - kSt) / (1.0f - kSt);
                            goal.z = l.pawW.z + stride * (-0.5f * kSt + kSt * s);
                            goal.y = (std::max)(0.002f, stride * 0.22f) * std::sin(kPi * s);
                        }
                        const float u = std::sqrt(Kit::dot(l.kneeW - l.hipW, l.kneeW - l.hipW));
                        const float lo = std::sqrt(Kit::dot(l.pawW - l.kneeW, l.pawW - l.kneeW));
                        Point delta = goal - l.hipW;
                        const float d = std::sqrt(Kit::dot(delta, delta));
                        const float maxD = (u + lo) * 0.995f, minD = std::abs(u - lo) + u * 0.02f;
                        if (d > maxD && d > 1e-6f) goal = l.hipW + delta * (maxD / d);
                        else if (d < minD && d > 1e-6f) goal = l.hipW + delta * (minD / d);
                        Point kneeNow = l.kneeW;
                        if (Kit::solveLeg(l.hipW, goal, {l.side, 0.5f, 0.0f}, u, lo, kneeNow)) {
                            const Quat r1 = fromToQ(l.kneeW - l.hipW, kneeNow - l.hipW);
                            const Quat r2w = fromToQ(rotV(r1, l.pawW - l.kneeW), goal - kneeNow);
                            r1.store(fr[l.upper].rotation);
                            mulQ(conjQ(r1), mulQ(r2w, r1)).store(fr[l.lower].rotation);
                        }
                    }
                }
                std::copy(fr.begin(), fr.end(), tr.poses.begin() + size_t(f) * jc);
            }
            return tr;
        };

        src.clips.push_back(buildClip(Clip::Idle, 2.2f, 0.0f, 16));
        src.clips.push_back(buildClip(Clip::Swim, 0.9f, 0.0f, 16));
        src.clips.push_back(buildClip(Clip::Rest, 2.4f, 0.0f, 12));
        src.clips.push_back(buildClip(Clip::Alert, 1.2f, 0.0f, 12));
        if (p.hasLegs) {
            src.clips.push_back(buildClip(Clip::Walk, 0.55f, strideM, 16));
            src.clips.push_back(buildClip(Clip::Run, 0.30f, strideM * 1.45f, 12));
        }

        if (!checkSource(src, BodyPlan::Reptile, error)) return false;
        out = std::move(src);
        error.clear();
        return true;
    }
};

} // namespace

const Family& reptileFamily() {
    static const ReptileFamilyImpl instance;
    return instance;
}

} // namespace Fauna::Authoring
