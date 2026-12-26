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

struct AmphibianParams {
    float length = 0.085f;
    float bodyWidth = 0.55f;
    float headRatio = 0.34f;
    float eyeBulge = 0.28f;
    float tailRatio = 0.0f;
    float hindLegRatio = 1.15f;
    std::string pattern = "spotted";
    std::array<float, 3> primaryColor{0.22f, 0.52f, 0.18f};
    std::array<float, 3> bellyColor{0.82f, 0.84f, 0.68f};
    std::array<float, 3> spotColor{0.12f, 0.24f, 0.09f};
    float roughness = 0.22f;
    float strideRatio = 0.32f;
};

const std::vector<std::string>& amphibianPresets() {
    static const std::vector<std::string> list{"frog", "toad", "tree_frog", "salamander"};
    return list;
}

const std::vector<Parameter>& amphibianParameters() {
    using T = Parameter::Type;
    static const std::vector<Parameter> list{
        {"length", "Body Length", "Body", "m", T::Number, 0.085, 0.03, 0.28, {}},
        {"body_width", "Body Width", "Body", "", T::Number, 0.55, 0.18, 0.85, {}},
        {"head_ratio", "Head Ratio", "Head", "", T::Number, 0.34, 0.16, 0.48, {}},
        {"eye_bulge", "Eye Bulge", "Head", "", T::Number, 0.28, 0.10, 0.45, {}},
        {"tail_ratio", "Tail Ratio", "Body", "", T::Number, 0.0, 0.0, 0.65, {}},
        {"hind_leg_ratio", "Hind Leg Ratio", "Legs", "", T::Number, 1.15, 0.55, 1.65, {}},
        {"pattern", "Pattern", "Coat", "", T::Choice, "spotted", 0.0, 1.0,
         {"solid", "spotted", "striped"}},
        {"primary_color", "Primary Colour", "Coat", "", T::Colour,
         Json::array({0.22, 0.52, 0.18}), 0.0, 1.0, {}},
        {"belly_color", "Belly Colour", "Coat", "", T::Colour,
         Json::array({0.82, 0.84, 0.68}), 0.0, 1.0, {}},
        {"spot_color", "Spot Colour", "Coat", "", T::Colour,
         Json::array({0.12, 0.24, 0.09}), 0.0, 1.0, {}},
        {"roughness", "Skin Roughness", "Coat", "", T::Number, 0.22, 0.12, 0.78, {}},
        {"stride_ratio", "Walk Stride", "Motion", "", T::Number, 0.32, 0.15, 0.55, {}}
    };
    return list;
}

Json presetOverrides(const std::string& preset) {
    if (preset.empty() || preset == "frog") {
        return {
            {"length", 0.085}, {"body_width", 0.54}, {"head_ratio", 0.35}, {"eye_bulge", 0.30},
            {"tail_ratio", 0.0}, {"hind_leg_ratio", 1.25}, {"pattern", "spotted"},
            {"primary_color", {0.22, 0.52, 0.18}}, {"belly_color", {0.82, 0.84, 0.68}},
            {"spot_color", {0.11, 0.24, 0.09}}, {"roughness", 0.20}, {"stride_ratio", 0.34}
        };
    }
    if (preset == "toad") {
        return {
            {"length", 0.105}, {"body_width", 0.74}, {"head_ratio", 0.34}, {"eye_bulge", 0.26},
            {"tail_ratio", 0.0}, {"hind_leg_ratio", 0.92}, {"pattern", "spotted"},
            {"primary_color", {0.38, 0.31, 0.22}}, {"belly_color", {0.68, 0.62, 0.50}},
            {"spot_color", {0.22, 0.17, 0.12}}, {"roughness", 0.64}, {"stride_ratio", 0.28}
        };
    }
    if (preset == "tree_frog") {
        return {
            {"length", 0.045}, {"body_width", 0.44}, {"head_ratio", 0.34}, {"eye_bulge", 0.38},
            {"tail_ratio", 0.0}, {"hind_leg_ratio", 1.42}, {"pattern", "striped"},
            {"primary_color", {0.26, 0.74, 0.20}}, {"belly_color", {0.88, 0.90, 0.72}},
            {"spot_color", {0.14, 0.36, 0.10}}, {"roughness", 0.16}, {"stride_ratio", 0.36}
        };
    }
    if (preset == "salamander") {
        return {
            {"length", 0.18}, {"body_width", 0.22}, {"head_ratio", 0.18}, {"eye_bulge", 0.16},
            {"tail_ratio", 0.48}, {"hind_leg_ratio", 0.65}, {"pattern", "spotted"},
            {"primary_color", {0.09, 0.09, 0.10}}, {"belly_color", {0.16, 0.15, 0.14}},
            {"spot_color", {0.94, 0.76, 0.08}}, {"roughness", 0.24}, {"stride_ratio", 0.26}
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
    const auto& ps = amphibianPresets();
    return std::find(ps.begin(), ps.end(), name) != ps.end();
}

bool resolveParams(const Recipe& recipe, AmphibianParams& out, std::string& error) {
    if (recipe.plan != BodyPlan::Amphibian) { error = "plan"; return false; }
    const std::string base = recipe.preset.empty() ? "frog" : recipe.preset;
    if (!isKnown(base)) { error = "preset"; return false; }
    const auto& schema = amphibianParameters();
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
    AmphibianParams p;
    p.length = res["length"].get<float>();
    p.bodyWidth = res["body_width"].get<float>();
    p.headRatio = res["head_ratio"].get<float>();
    p.eyeBulge = res["eye_bulge"].get<float>();
    p.tailRatio = res["tail_ratio"].get<float>();
    p.hindLegRatio = res["hind_leg_ratio"].get<float>();
    p.pattern = res["pattern"].get<std::string>();
    for (size_t c = 0; c < 3; ++c) {
        p.primaryColor[c] = res["primary_color"][c].get<float>();
        p.bellyColor[c] = res["belly_color"][c].get<float>();
        p.spotColor[c] = res["spot_color"][c].get<float>();
    }
    p.roughness = res["roughness"].get<float>();
    p.strideRatio = res["stride_ratio"].get<float>();
    out = std::move(p);
    return true;
}

Image buildAtlas(const AmphibianParams& p) {
    constexpr uint32_t kSize = 128;
    Image img{kSize, kSize, std::vector<uint8_t>(kSize * kSize * 4u, 255)};
    for (uint32_t y = 0; y < kSize; ++y) {
        const float v = (float(y) + 0.5f) / float(kSize);
        for (uint32_t x = 0; x < kSize; ++x) {
            const float u = (float(x) + 0.5f) / float(kSize);
            const float belly = std::pow(std::abs(u - 0.5f) * 2.0f, 1.6f);
            std::array<float, 3> col{};
            for (size_t k = 0; k < 3; ++k) col[k] = lerpF(p.primaryColor[k], p.bellyColor[k], belly);
            if (p.pattern == "spotted" && belly < 0.6f) {
                const float su = std::fmod(u * 8.0f, 1.0f) - 0.5f;
                const float sv = std::fmod(v * 10.0f, 1.0f) - 0.5f;
                if (su * su + sv * sv < 0.08f) col = p.spotColor;
            } else if (p.pattern == "striped" && std::abs(u - 0.5f) < 0.14f) {
                col = p.spotColor;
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

class AmphibianFamilyImpl final : public Family {
  public:
    BodyPlan plan() const override { return BodyPlan::Amphibian; }
    uint32_t version() const override { return 1; }
    std::vector<std::string> presets() const override { return amphibianPresets(); }
    std::vector<Parameter> parameters() const override { return amphibianParameters(); }
    Json presetParams(const std::string& preset) const override { return presetOverrides(preset); }

    bool build(const Recipe& recipe, CreatureSource& out, std::string& error) const override {
        return generate(recipe, out, false, error);
    }

    bool repaint(const Recipe& recipe, CreatureSource& out, std::string& error) const override {
        return generate(recipe, out, true, error);
    }

    bool generate(const Recipe& recipe, CreatureSource& out, bool paintOnly,
                  std::string& error) const {
        AmphibianParams p;
        if (!resolveParams(recipe, p, error)) return false;

        LiveWorld::EntityKey key{LiveWorld::sourceId(recipe.id.empty() ? "amphibian" : recipe.id), {}, 0};
        if (recipe.seed != 1) {
            p.length = std::clamp(p.length * (0.93f + 0.14f * LiveWorld::random01(recipe.seed, key, 1u)),
                                  0.03f, 0.28f);
        }

        if (paintOnly) {
            out.images.at(0) = buildAtlas(p);
            return true;
        }
        CreatureSource src;
        src.images.push_back(buildAtlas(p));
        src.materials.push_back({"body", 0, {1, 1, 1, 1}, p.roughness, false});
        src.materials.push_back({"eye", -1, {0.06f, 0.05f, 0.04f, 1.0f}, 0.12f, false});

        const float L = p.length;
        const float bodyLen = L * (1.0f - p.tailRatio);
        const float bodyW = bodyLen * p.bodyWidth * 0.5f;
        const float bodyH = bodyW * 0.72f;
        const float bodyY = bodyH * 0.85f + L * 0.08f;

        const uint16_t root = Kit::joint(src, "root", -1, {0, 0, 0}, "root");
        const uint16_t pelvis = Kit::joint(src, "pelvis", root, {0, bodyY, 0}, "pelvis");
        const uint16_t head = Kit::joint(src, "head", pelvis, {0, bodyH * 0.18f, bodyLen * 0.36f}, "head");
        const uint16_t tail = Kit::joint(src, "tail", pelvis, {0, -bodyH * 0.1f, -bodyLen * 0.45f}, "tail.base");

        struct Leg {
            uint16_t upper = 0, lower = 0, paw = 0;
            Point hipW{}, kneeW{}, pawW{};
            float side = 1.0f;
            bool hind = false;
        };
        std::vector<Leg> legs;
        const std::array<const char*, 2> sideTag{"L", "R"};
        const std::array<const char*, 2> sideRole{"left", "right"};
        for (int pair = 0; pair < 2; ++pair) {
            const bool hind = (pair == 1);
            const float zHip = hind ? -bodyLen * 0.30f : bodyLen * 0.24f;
            const float reach = hind ? (bodyLen * 0.32f * p.hindLegRatio) : (bodyLen * 0.28f);
            for (int s = 0; s < 2; ++s) {
                const float sg = s ? -1.0f : 1.0f;
                Leg l;
                l.side = sg;
                l.hind = hind;
                l.hipW = {sg * bodyW * 0.82f, bodyY * 0.78f, zHip};
                l.kneeW = {sg * (bodyW * 0.92f + reach * 0.52f), bodyY * (hind ? 1.15f : 0.65f),
                           zHip + (hind ? -reach * 0.32f : reach * 0.25f)};
                l.pawW = {sg * (bodyW * 0.90f + reach * 0.48f), 0.0f,
                          zHip + (hind ? reach * 0.18f : reach * 0.45f)};
                const std::string pfx = std::string(sideRole[s]) + (hind ? "_hind_leg." : "_front_leg.");
                l.upper = Kit::joint(src, std::string(hind ? "hind" : "front") + "Upper." + sideTag[s],
                                     pelvis, l.hipW - Point{0, bodyY, 0}, pfx + "upper");
                l.lower = Kit::joint(src, std::string(hind ? "hind" : "front") + "Lower." + sideTag[s],
                                     l.upper, l.kneeW - l.hipW, pfx + "lower");
                l.paw = Kit::joint(src, std::string(hind ? "hind" : "front") + "Paw." + sideTag[s],
                                   l.lower, l.pawW - l.kneeW, pfx + "paw");
                legs.push_back(l);
            }
        }

        for (int lod = 0; lod < 3; ++lod) {
            auto& lvl = src.levels[lod];
            const unsigned sec = (lod == 0) ? 14u : ((lod == 1) ? 8u : 5u);
            const unsigned bnd = (lod == 0) ? 10u : ((lod == 1) ? 5u : 3u);
            Kit::ellipsoid(lvl, 0, pelvis, {0, bodyY, 0}, {bodyW, bodyH, bodyLen * 0.46f}, sec, bnd);
            const float headR = bodyLen * p.headRatio * 0.45f;
            Kit::ellipsoid(lvl, 0, head, {0, bodyY + bodyH * 0.18f, bodyLen * 0.40f},
                           {headR * 1.1f, headR * 0.72f, headR * 1.05f}, sec, bnd);
            if (p.tailRatio > 0.05f) {
                const float tailLen = L * p.tailRatio;
                addSegTube(lvl, 0, tail, tail, {0, bodyY * 0.7f, -bodyLen * 0.40f},
                           {0, bodyY * 0.45f, -bodyLen * 0.40f - tailLen},
                           bodyW * 0.45f, bodyW * 0.12f, (lod == 0) ? 8u : 4u);
            }
            if (lod < 2) {
                const float er = headR * p.eyeBulge;
                for (int s = 0; s < 2; ++s) {
                    const float sg = s ? -1.0f : 1.0f;
                    Kit::ellipsoid(lvl, 1, head,
                                   {sg * headR * 0.65f, bodyY + bodyH * 0.55f, bodyLen * 0.44f},
                                   {er, er, er}, (lod == 0) ? 8u : 4u, (lod == 0) ? 6u : 3u);
                }
                const unsigned ls = (lod == 0) ? 6u : 4u;
                for (const auto& l : legs) {
                    const float r0 = bodyW * (l.hind ? 0.32f : 0.20f);
                    addSegTube(lvl, 0, l.upper, l.lower, l.hipW, l.kneeW, r0, r0 * 0.75f, ls);
                    addSegTube(lvl, 0, l.lower, l.paw, l.kneeW, l.pawW, r0 * 0.70f, r0 * 0.45f, ls);
                }
            }
        }

        const float strideM = (std::max)(0.008f, L * p.strideRatio);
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

                const float breath = std::sin(2.0f * kPi * t);
                if (clip == Clip::Idle || clip == Clip::Rest) {
                    fr[pelvis].position[1] += bodyH * 0.04f * breath;
                    eulerXYZ(3.0f * breath, 0.0f, 0.0f).store(fr[head].rotation);
                } else if (clip == Clip::Alert) {
                    eulerXYZ(-10.0f * std::abs(breath), 6.0f * breath, 0.0f).store(fr[head].rotation);
                } else if (clip == Clip::Swim) {
                    eulerXYZ(0.0f, Kit::spineWave(t, 0.6f, 1.0f, 18.0f), 0.0f).store(fr[tail].rotation);
                    for (const auto& l : legs) {
                        const float kick = l.hind ? (34.0f * breath) : (-12.0f * breath);
                        eulerXYZ(kick, 0.0f, 0.0f).store(fr[l.upper].rotation);
                    }
                } else if (clip == Clip::Walk || clip == Clip::Run) {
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
                            goal.y = (std::max)(0.002f, stride * 0.25f) * std::sin(kPi * s);
                        }
                        const float u = std::sqrt(Kit::dot(l.kneeW - l.hipW, l.kneeW - l.hipW));
                        const float lo = std::sqrt(Kit::dot(l.pawW - l.kneeW, l.pawW - l.kneeW));
                        Point delta = goal - l.hipW;
                        const float d = std::sqrt(Kit::dot(delta, delta));
                        const float maxD = (u + lo) * 0.995f, minD = std::abs(u - lo) + u * 0.02f;
                        if (d > maxD && d > 1e-6f) goal = l.hipW + delta * (maxD / d);
                        else if (d < minD && d > 1e-6f) goal = l.hipW + delta * (minD / d);
                        Point kneeNow = l.kneeW;
                        if (Kit::solveLeg(l.hipW, goal, {l.side, 0.6f, l.hind ? -0.4f : 0.3f}, u, lo, kneeNow)) {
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

        src.clips.push_back(buildClip(Clip::Idle, 2.0f, 0.0f, 16));
        src.clips.push_back(buildClip(Clip::Walk, 0.6f, strideM, 16));
        src.clips.push_back(buildClip(Clip::Run, 0.35f, strideM * 1.4f, 12));
        src.clips.push_back(buildClip(Clip::Swim, 0.8f, 0.0f, 16));
        src.clips.push_back(buildClip(Clip::Rest, 2.4f, 0.0f, 12));
        src.clips.push_back(buildClip(Clip::Alert, 1.2f, 0.0f, 12));

        if (!checkSource(src, BodyPlan::Amphibian, error)) return false;
        out = std::move(src);
        error.clear();
        return true;
    }
};

} // namespace

const Family& amphibianFamily() {
    static const AmphibianFamilyImpl instance;
    return instance;
}

} // namespace Fauna::Authoring
