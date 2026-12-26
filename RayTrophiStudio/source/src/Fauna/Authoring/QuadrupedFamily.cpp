#include "CreatureSkin.h"
#include "CreatureManeCards.h"
#include "RecipeBake.h"
#include "LiveWorld/EntityKey.h"
#include <string_view>

namespace Fauna::Authoring {
namespace {
using namespace Kit;
using Json = nlohmann::json;
using Type = Parameter::Type;

// Body lengths and available shoulder heights from scripts/fauna/creature_reference.json.
// Remaining ratios are art controls, not measured anatomy.
struct Shape {
    const char *id;
    float length, height, girth, neck, snout, ears, tail, plume, horns, mane, fur;
    std::array<double, 3> colour;
};

constexpr Shape shapes[] = {
    {"ungulate",
     2.15f,
     1.15f,
     .205f,
     .44f,
     .17f,
     .14f,
     .16f,
     .05f,
     .29f,
     .04f,
     .012f,
     {.51, .29, .16}},
    {"wolf", 1.15f, .75f, .215f, .23f, .19f, .16f, .58f, .09f, 0, .14f, .029f, {.47, .42, .36}},
    {"cat", 1.f, .63f, .22f, .18f, .09f, .14f, .65f, .052f, 0, .025f, .014f, {.66, .48, .32}},
    {"bear", 1.9f, 1.2f, .325f, .125f, .15f, .075f, .10f, .048f, 0, .18f, .046f, {.30, .20, .13}},
    {"boar", 1.35f, .8f, .32f, .05f, .245f, .115f, .22f, .038f, 0, .16f, .019f, {.32, .26, .21}},
    {"hare", .60f, .32f, .285f, .24f, .09f, .48f, .17f, .087f, 0, .02f, .009f, {.62, .48, .34}},
    {"goat", 1.52f, 1.f, .245f, .33f, .15f, .13f, .18f, .065f, .22f, .095f, .038f, {.88, .85, .76}},
    {"squirrel",
     .21f,
     .115f,
     .245f,
     .19f,
     .095f,
     .16f,
     1.18f,
     .16f,
     0,
     .02f,
     .005f,
     {.64, .32, .15}}};

struct Limb {
    Point hip, knee, foot;
    uint16_t upper, lower, paw;
    float bend;
};

struct Body {
    CreatureSource source;
    SkinSettings skin;
    std::vector<SkinPart> parts;
    std::vector<Point> origins;
    std::array<Limb, 4> legs{};
    uint16_t pelvis{}, neck{}, head{}, nose{}, tail{};
    float height = 1, coat = 0;

    uint16_t bone(std::string name, int parent, Point p, std::string role) {
        const Point local = parent < 0 ? p : p - origins[parent];
        origins.push_back(p);
        return joint(source, std::move(name), parent, local, std::move(role));
    }

    void region(const std::string &name, float soft) {
        skin.regions.push_back({name, height * soft, {1, 0, 0}});
    }

    void link(uint16_t from, uint16_t to, float r0, float r1, float flatten = 1) {
        parts.push_back({origins[from],
                         origins[to],
                         r0 * height,
                         r1 * height,
                         from,
                         static_cast<uint16_t>(skin.regions.size() - 1),
                         {1, 0, 0},
                         flatten,
                         coat});
    }

    void skeleton(const Json &p, float variation) {
        const float h = height = p.at("height").get<float>();
        const float length = p.at("length").get<float>();
        const float girth = p.at("girth").get<float>() * variation;
        const float half = length * .27f;
        const float centre = h * (1 - girth);
        const float neckRise = h * p.at("neck").get<float>();
        const float muzzle = h * p.at("snout").get<float>();
        const float ears = h * p.at("ears").get<float>();
        const float plume = std::max(.035f, p.at("plume").get<float>());
        const float tailLength = h * p.at("tail").get<float>();
        const float mane = p.at("mane").get<float>();
        coat = p.at("fur").get<float>();
        source.materials.push_back({"coat"});
        // Eye and nose share one wet surface to preserve the four-tile edit atlas.
        source.materials.push_back({"eye", -1, {.018f, .012f, .009f, 1}, .10f});
        source.materials.push_back({"horn", -1, {.28f, .22f, .14f, 1}, .53f});
        const auto root = bone("Root", -1, {}, "root");
        pelvis = bone("Pelvis", root, {0, centre, -half}, "pelvis");
        const auto spine = bone("Spine", pelvis, {0, centre, 0}, "spine.lower");
        const auto chest = bone("Chest", spine, {0, centre, half}, "spine.upper");
        neck = bone("Neck", chest, {0, centre + neckRise * .65f, half + .1f * length}, "neck");
        head = bone("Head", neck, {0, centre + neckRise, half + .185f * length}, "head");
        nose = bone("HeadEnd", head, origins[head] + Point{0, -.045f * h, muzzle}, "head.tip");
        region("trunk", .062f);
        link(pelvis, spine, girth, girth * .91f, .78f);
        link(spine, chest, girth * .91f, girth, .78f);
        link(chest, neck, girth * .87f, .132f + mane * .32f, .81f);
        link(neck, head, .13f + mane * .28f, .139f, .84f);
        link(head, nose, .139f, .077f, .86f);
        parts.back().detail = 3;
        parts.back().fur *= .3f;
        const float curl = std::clamp((plume - .085f) * 15, 0.f, 1.f);
        tail =
            bone("TailBase", pelvis, origins[pelvis] + Point{0, 0, -girth * h * .74f}, "tail.base");
        const auto mid =
            bone("TailMid", tail,
                 origins[tail] + Point{0, tailLength * (curl - .33f), -tailLength * .40f},
                 "tail.middle");
        const auto end = bone(
            "TailEnd", mid,
            origins[mid] + Point{0, tailLength * (curl - .42f), tailLength * (curl * .48f - .29f)},
            "tail.tip");
        region("tail", .035f);
        link(tail, mid, .052f, plume);
        parts.back().fur *= 1.18f;
        link(mid, end, plume, (std::max)(.035f, plume * .42f));
        parts.back().fur *= 1.35f;

        for (int side = 0; side < 2; ++side) {
            const float sign = side ? -1.f : 1.f;
            const std::string label = side ? "Right" : "Left";
            const std::string role = side ? "right" : "left";
            const auto ear =
                bone(label + "Ear", head, origins[head] + Point{sign * .065f * h, .085f * h, 0},
                     role + "_ear");
            const auto tip =
                bone(label + "EarTip", ear,
                     origins[ear] + Point{sign * .045f * h, ears, -ears * .26f}, role + "_ear.tip");
            region(label + "Ear", .018f);
            link(ear, tip, .052f, .031f, .70f);
            parts.back().fur *= .32f;
            for (int pair = 0; pair < 2; ++pair) {
                auto &leg = legs[side * 2 + pair];
                const auto parent = pair ? pelvis : chest;
                const auto prefix = label + (pair ? "Hind" : "Front");
                const auto chain = role + (pair ? "_hind_leg" : "_front_leg");
                leg.bend = pair ? 1.f : -1.f;
                leg.hip = origins[parent] + Point{sign * girth * .55f * h, 0, 0};
                leg.foot = {leg.hip.x, 0, leg.hip.z};
                leg.knee = (leg.hip + leg.foot) * .5f + Point{0, 0, leg.bend * .20f * h};
                leg.upper = bone(prefix + "Upper", parent, leg.hip, chain + ".upper");
                leg.lower = bone(prefix + "Lower", leg.upper, leg.knee, chain + ".lower");
                leg.paw = bone(prefix + "Paw", leg.lower, leg.foot, chain + ".paw");
                const auto toe = bone(prefix + "PawEnd", leg.paw, leg.foot + Point{0, 0, h * .10f},
                                      chain + ".paw_tip");
                region(prefix, .038f);
                link(leg.upper, leg.lower, girth * .47f, .058f);
                parts.back().fur *= .67f;
                link(leg.lower, leg.paw, .058f, .043f);
                // The rig pivot is on the sole, the skin centre is above it.
                parts.back().b.y += h * .043f;
                parts.back().fur *= .39f;
                link(leg.paw, toe, .048f, .044f);
                auto &pad = parts.back();
                pad.a.y = .048f * h;
                pad.b.y = .044f * h;
                pad.detail = 2;
                pad.fur *= .23f;
            }
        }
    }

    void shapeCoat(SkinVertex& vertex) const {
        // CreatureSkin already blends each part's length across joints. Restrict
        // the dorsal ridge to the torso, with a gradual falloff on either flank.
        float trunk = 0;
        for (unsigned k = 0; k < 4; ++k) {
            const auto& role = source.joints[vertex.joint[k]].role;
            if (role == "pelvis" || role.starts_with("spine.")) {
                trunk += vertex.weight[k];
            }
        }
        const float up = std::clamp(vertex.normal[1], 0.f, 1.f);
        const float ridge = std::clamp(1.f - std::abs(vertex.position[0]) / (.18f * height),
                                       0.f, 1.f);
        vertex.furMetres *= 1.f + .24f * trunk * ridge * up * up;

        // Taper the muzzle coat before it can protrude through the wet nose.
        const float gap = (origins[nose].z - vertex.position[2]) / height;
        vertex.furMetres *= std::clamp((gap + .024f) / .07f, 0.f, 1.f);
    }

    bool finish(const Json &params, float phase, std::string &error) {
        SkinReport report;
        if (!creatureSkin(source, parts, skin, error, &report)) {
            if (error.empty()) error = "wolf.creatureSkin";
            return false;
        }
        if (report.handles != 0) {
            error = "quadruped: intersecting body regions";
            return false;
        }
        const float horns = params.at("horns").get<float>() * height;
        for (size_t i = 0; i < 3; ++i) {
            auto &mesh = source.levels[i];
            float floor = mesh.vertices.front().position[1];
            for (const auto &v : mesh.vertices) {
                floor = (std::min)(floor, v.position[1]);
            }
            for (auto &v : mesh.vertices) {
                v.position[1] -= floor;
                shapeCoat(v);
            }
            const unsigned sectors = i == 0 ? 12 : i == 1 ? 8 : 5;
            const unsigned bands = i == 0 ? 8 : i == 1 ? 5 : 3;
            for (float side : {-1.f, 1.f}) {
                ellipsoid(mesh, 1, head, origins[head] + Point{side * .096f, .023f, .055f} * height,
                          Point{.023f, .022f, .025f} * height, sectors, bands);
            }
            // The muzzle ends in a rounded cap of radius .077 * height.
            // Embed the back of the nose in that cap, including at the coarsest LOD.
            const Point tip = origins[nose] + Point{0, .008f, .068f} * height;
            ellipsoid(mesh, 1, nose, tip, Point{.046f, .029f, .031f} * height,
                      sectors, bands);
            if (horns > 0) {
                for (float side : {-1.f, 1.f}) {
                    const auto base = origins[head] + Point{side * .051f, .106f, .046f} * height;
                    const auto offset = static_cast<uint32_t>(mesh.vertices.size());
                    for (unsigned ring = 0; ring < 5; ++ring) {
                        const float t = ring * .25f;
                        const auto centre = base + Point{side * t * .21f, t, -t * t * .44f} * horns;
                        for (unsigned j = 0; j < sectors; ++j) {
                            const float a = 6.2831853f * j / sectors;
                            Point n{std::cos(a), .12f, std::sin(a)};
                            vertex(mesh,
                                   centre + Point{n.x, 0, n.z} * (height * .034f * (1 - .96f * t)),
                                   n, float(j) / sectors, t, head);
                        }
                    }
                    for (unsigned k = 0; k < 4; ++k) {
                        for (unsigned j = 0; j < sectors; ++j) {
                            const auto a = offset + k * sectors + j;
                            const auto b = offset + k * sectors + (j + 1) % sectors;
                            triangle(mesh, 2, a, a + sectors, b);
                            triangle(mesh, 2, b, a + sectors, b + sectors);
                        }
                    }
                }
            }
        }
        return paint(source, height, skin.draft, params, phase, error);
    }

    static bool paint(CreatureSource& source, float height, bool quick,
                      const Json& params, float phase, std::string& error) {
        const auto colour = params.at("colour").get<std::array<float, 3>>();
        const float pattern = params.at("pattern").get<float>();
        return paintSkin(
            source, 0, quick ? 256 : 1024,
            [&](const SkinSample &sample) {
                const Point p = sample.position * (1 / height);
                const float stripe = std::sin(30 * p.z + 5 * std::sin(8 * p.y) + 6 * phase);
                const float belly = std::clamp(-sample.normal.y, 0.f, 1.f);
                const float value = .94f + .16f * belly - pattern * .35f * (std::max)(0.f, stripe);
                return Paint{(std::min)(1.f, colour[0] * value), (std::min)(1.f, colour[1] * value),
                             (std::min)(1.f, colour[2] * value), 1};
            },
            error);
    }

    static void pitch(JointPose &pose, float angle) {
        pose.rotation[0] = std::sin(angle * .5f);
        pose.rotation[3] = std::cos(angle * .5f);
    }

    // Rest transforms are translations only. Evaluate the weighted feet, belly and tail
    // after the rest clip folds the legs, including the two simplified meshes.
    void groundRest(JointPose *pose) const {
        struct Frame {
            Point origin;
            Point x, y, z;
            Point direction(Point v) const {
                return x * v.x + y * v.y + z * v.z;
            }
        };
        std::vector<Frame> frames;
        const Frame identity{{}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        for (size_t i = 0; i < origins.size(); ++i) {
            const auto parent = source.joints[i].parent;
            const auto &previous = parent < 0 ? identity : frames[parent];
            const auto *q = pose[i].rotation;
            const auto *t = pose[i].position;
            const Point axis{q[0], q[1], q[2]};
            auto rotate = [&](Point v) {
                const auto twice = cross(axis, v) * 2;
                return previous.direction(v + twice * q[3] + cross(axis, twice));
            };
            frames.push_back({previous.origin + previous.direction({t[0], t[1], t[2]}),
                              rotate(identity.x), rotate(identity.y), rotate(identity.z)});
        }
        float floor = 0;
        for (const auto &mesh : source.levels) {
            for (const auto &v : mesh.vertices) {
                const Point p{v.position[0], v.position[1], v.position[2]};
                float y = 0;
                for (size_t k = 0; k < 4; ++k) {
                    const auto j = v.joint[k];
                    y += v.weight[k] * (frames[j].origin.y + frames[j].direction(p - origins[j]).y);
                }
                floor = (std::min)(floor, y);
            }
        }
        pose[0].position[1] -= floor;
    }

    bool motion(Clip kind, std::string &error) {
        const bool run = kind == Clip::Run;
        const bool moving = run || kind == Clip::Walk;
        ClipTrack track;
        track.clip = kind;
        track.seconds = moving ? (run ? .45f : .86f) : 1.8f;
        track.strideM = moving ? height * (run ? 1.24f : .84f) : 0;
        track.frames = moving ? 24 : 12;
        for (unsigned frame = 0; frame < track.frames; ++frame) {
            const float t = float(frame) / track.frames;
            const float wave = std::sin(6.2831853f * t);
            const float drop = kind == Clip::Rest ? .245f : kind == Clip::Graze ? .07f : .01f;
            const float shift = height * (.009f * wave - drop);
            const size_t base = track.poses.size();
            for (const auto &j : source.joints) {
                track.poses.push_back(rest(j));
            }
            auto *pose = track.poses.data() + base;
            pose[pelvis].position[1] += shift;
            pitch(pose[neck], (kind == Clip::Graze   ? 1.1f
                               : kind == Clip::Alert ? -.32f
                                                     : 0) +
                                  .04f * wave);
            pitch(pose[head], (kind == Clip::Graze ? .35f : 0) + .075f * wave);
            const float swing = .14f * wave;
            pose[tail].rotation[1] = std::sin(swing);
            pose[tail].rotation[3] = std::cos(swing);
            for (size_t i = 0; i < legs.size(); ++i) {
                const auto &leg = legs[i];
                Point foot = leg.foot;
                if (moving) {
                    constexpr float walkPhase[]{0, .75f, .5f, .25f};
                    constexpr float runPhase[]{0, .5f, .5f, 0};
                    LegCycle cycle{foot, run ? runPhase[i] : walkPhase[i], run ? .375f : .625f,
                                   height * (run ? .15f : .09f)};
                    Step target;
                    if (!step(cycle, t, track.strideM, target)) {
                        error = "quadruped.step";
                        return false;
                    }
                    foot = target.foot;
                }
                const Point hip = leg.hip + Point{0, shift, 0};
                Point knee;
                const auto upper = leg.knee - leg.hip, lower = leg.foot - leg.knee;
                if (!solveLeg(hip, foot, {0, 0, leg.bend}, std::sqrt(dot(upper, upper)),
                              std::sqrt(dot(lower, lower)), knee)) {
                    error = "quadruped.stride: unreachable foot";
                    return false;
                }
                auto angle = [](Point v) { return std::atan2(-v.z, -v.y); };
                const float a = angle(knee - hip) - angle(upper);
                const float b = angle(foot - knee) - angle(lower);
                pitch(pose[leg.upper], a);
                pitch(pose[leg.lower], b - a);
                pitch(pose[leg.paw], -b);
            }
            if (kind == Clip::Rest) {
                groundRest(pose);
            }
        }
        source.clips.push_back(std::move(track));
        return true;
    }
};

class Quadruped final : public Family {
    bool quick;
  public:
    explicit Quadruped(bool draft = false) : quick(draft) {}
    BodyPlan plan() const override {
        return BodyPlan::Quadruped;
    }
    uint32_t version() const override {
        return 3;
    }
    std::vector<std::string> presets() const override {
        std::vector<std::string> names;
        for (const auto &shape : shapes) {
            names.emplace_back(shape.id);
        }
        return names;
    }

    std::vector<Parameter> parameters() const override {
        return {{"length", "Body length", "Body", "m", Type::Number, 1.15, .15, 3},
                {"height", "Shoulder height", "Body", "m", Type::Number, .75, .08, 2},
                {"girth", "Torso radius / height", "Body", "", Type::Number, .215, .16, .36},
                {"neck", "Neck rise / height", "Head", "", Type::Number, .23, 0, .6},
                {"snout", "Muzzle / height", "Head", "", Type::Number, .19, .06, .3},
                {"ears", "Ear length / height", "Head", "", Type::Number, .16, .055, .55},
                {"horns", "Horn length / height", "Head", "", Type::Number, 0, 0, .55},
                {"tail", "Tail length / height", "Body", "", Type::Number, .58, .08, 1.35},
                {"plume", "Tail thickness / height", "Body", "", Type::Number, .09, 0, .19},
                {"mane", "Neck ruff", "Coat", "", Type::Number, .14, 0, .25},
                {"fur", "Fur length", "Coat", "m", Type::Number, .029, 0, .08},
                {"colour", "Base colour", "Coat", "", Type::Colour, Json::array({.47, .42, .36})},
                {"pattern", "Stripe contrast", "Coat", "", Type::Number, 0, 0, 1}};
    }

    Json presetParams(const std::string &name) const override {
        for (const auto &s : shapes) {
            if (name == s.id || (name.empty() && std::string_view(s.id) == "wolf")) {
                return {{"length", s.length},
                        {"height", s.height},
                        {"girth", s.girth},
                        {"neck", s.neck},
                        {"snout", s.snout},
                        {"ears", s.ears},
                        {"tail", s.tail},
                        {"plume", s.plume},
                        {"horns", s.horns},
                        {"mane", s.mane},
                        {"fur", s.fur},
                        {"colour", s.colour},
                        {"pattern", name == "cat" ? .84 : .07}};
            }
        }
        return Json::object();
    }

    bool build(const Recipe &request, CreatureSource &out, std::string &error) const override {
        try {
            Recipe recipe;
            if (request.plan != plan()) {
                error = "recipe.plan: expected quadruped";
                return false;
            }
            if (!parseRecipe(recipeJson(request), recipe, error) ||
                !resolveMix(*this, recipe, error)) {
                return false;
            }
            Json p = presetParams(recipe.preset);
            p.update(recipe.params);
            const float ratio = p["length"].get<float>() / p["height"].get<float>();
            if (ratio < 1.25f || ratio > 2.6f) {
                error = "recipe.params.length: expected 1.25 to 2.6 times height";
                return false;
            }
            const LiveWorld::EntityKey key{LiveWorld::sourceId(recipe.id), {}, 0};
            const float variation = .975f + .05f * LiveWorld::random01(recipe.seed, key, 0);
            const float phase = LiveWorld::random01(recipe.seed, key, 1);
            Body body;
            body.skin.draft = quick;
            if (quick) {
                body.skin.triangles = {3500, 1600, 600};
            }
            body.skeleton(p, variation);
            if (!body.finish(p, phase, error)) {
                return false;
            }
            for (auto clip :
                 {Clip::Idle, Clip::Walk, Clip::Run, Clip::Graze, Clip::Rest, Clip::Alert}) {
                if (!body.motion(clip, error)) {
                    return false;
                }
            }
            if (!appendManeCards(body.source, p, static_cast<uint32_t>(recipe.seed), error) ||
                !checkSource(body.source, plan(), error)) {
                return false;
            }
            out = std::move(body.source);
            return true;
        } catch (const std::exception &ex) {
            error = std::string("quadruped: ") + ex.what();
            return false;
        }
    }
};
} // namespace

bool repaintQuadruped(const Recipe& recipe, bool quick, CreatureSource& source,
                      std::string& error) {
    auto params = Quadruped(quick).presetParams(recipe.preset);
    params.update(recipe.params);
    const LiveWorld::EntityKey key{LiveWorld::sourceId(recipe.id), {}, 0};
    const auto phase = LiveWorld::random01(recipe.seed, key, 1);
    const int slot = source.materials.at(0).image;
    if (!Body::paint(source, params.at("height").get<float>(), quick, params, phase, error)) {
        return false;
    }
    source.images.at(slot) = std::move(source.images.back());
    source.images.pop_back();
    source.materials[0].image = slot;
    tintManeCards(source, params);
    return true;
}

bool draftQuadruped(const Recipe& recipe, CreatureSource& out, std::string& error) {
    return Quadruped(true).build(recipe, out, error);
}

const Family &quadrupedFamily() {
    static const Quadruped family;
    return family;
}
} // namespace Fauna::Authoring
