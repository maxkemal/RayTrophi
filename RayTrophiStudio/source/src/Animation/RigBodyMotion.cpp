#include "Animation/RigBodyMotion.h"
#include "Animation/AnimationData.h"
#include "Animation/NodeHierarchy.h"
#include "Animation/RigAnatomy.h"
#include "Animation/RigMotionSolver.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <unordered_map>

namespace RigAuthoring {
namespace {
using json = nlohmann::json;

std::vector<json> readDocuments(const char *folder, const char *format) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path root = fs::path("assets/characters") / folder;
    if (!fs::is_directory(root, ec))
        root = fs::path("RayTrophiStudio") / root;
    std::vector<fs::path> files;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec))
        if (it->path().extension() == ".json")
            files.push_back(it->path());
    std::sort(files.begin(), files.end());
    std::vector<json> out;
    for (const auto &file : files) {
        std::ifstream stream(file, std::ios::binary);
        json doc = json::parse(stream, nullptr, false);
        if (doc.is_object() && doc.contains("format") && doc["format"] == format &&
            doc.contains("plan") && doc["plan"].is_string())
            out.push_back(std::move(doc));
    }
    return out;
}

std::string text(const json &doc, const char *key, const std::string &fallback) {
    return doc.contains(key) && doc[key].is_string() ? doc[key].get<std::string>() : fallback;
}
std::string libraryId(const json &library) { return text(library, "id", library["plan"].get<std::string>()); }

// A set with a "base" lists only what it changes or adds; nested base chains are resolved
// recursively (e.g. cat -> feline -> quadruped), with cycle protection.
const std::vector<json> &motionLibraries() {
    static const auto documents = [] {
        const auto files = readDocuments("motions", "raytrophi.motions");
        std::unordered_map<std::string, size_t> byKey;
        auto keyOf = [](const std::string &plan, const std::string &id) { return plan + "\n" + id; };
        for (size_t i = 0; i < files.size(); ++i)
            byKey[keyOf(files[i]["plan"].get<std::string>(), libraryId(files[i]))] = i;

        std::vector<json> resolved(files.size());
        std::vector<uint8_t> state(files.size(), 0); // 0=unvisited, 1=visiting, 2=done

        auto resolve = [&](auto &&self, size_t idx) -> bool {
            if (state[idx] == 2)
                return true;
            if (state[idx] == 1)
                return false; // Cycle in base chain.
            state[idx] = 1;
            json doc = files[idx];
            if (doc.contains("base")) {
                if (!doc["base"].is_string()) {
                    state[idx] = 0;
                    return false;
                }
                const auto it = byKey.find(keyOf(doc["plan"].get<std::string>(), doc["base"].get<std::string>()));
                if (it == byKey.end() || !self(self, it->second)) {
                    state[idx] = 0;
                    return false;
                }
                const json &baseDoc = resolved[it->second];
                for (const char *group : {"gaits", "actions"}) {
                    json merged = baseDoc.contains(group) && baseDoc[group].is_object()
                                      ? baseDoc[group]
                                      : json::object();
                    if (doc.contains(group) && doc[group].is_object())
                        merged.update(doc[group]);
                    doc[group] = std::move(merged);
                }
            }
            resolved[idx] = std::move(doc);
            state[idx] = 2;
            return true;
        };

        std::vector<json> out;
        out.reserve(files.size());
        for (size_t i = 0; i < files.size(); ++i) {
            if (resolve(resolve, i))
                out.push_back(resolved[i]);
        }
        return out;
    }();
    return documents;
}
const json *libraryFor(const json &definition) {
    const auto id = text(definition, "motions", definition["plan"].get<std::string>());
    for (const auto &library : motionLibraries())
        if (libraryId(library) == id && library["plan"] == definition["plan"])
            return &library;
    return nullptr;
}

// The character in solver space: metres of the reference size, ground at 0, rest rotations removed.
struct Binding {
    RigMotion::Motion motion;
    std::vector<int> node;                 // Solver joint -> hierarchy node.
    std::vector<Matrix4x4> restWorld;      // Per hierarchy node.
    std::string definition;
    Vec3 origin;
    double size = 1;
};

const json *findDefinition(const std::string &id, const std::string &family) {
    for (const auto &doc : characterRigDefinitions())
        if (id.empty() ? doc["plan"] == family : doc["id"] == id)
            return &doc;
    return nullptr;
}

bool bindMotion(const RayTrophi::NodeHierarchy &h, const RigAnatomy &anatomy,
                const BodyMotionSettings &settings, Binding &out, std::string &error) {
    if (!std::isfinite(settings.fps) || settings.fps < 1 || settings.fps > 240 || settings.cycles < 1 ||
        settings.cycles > 64) {
        error = "invalid_rig_motion_settings";
        return false;
    }
    const json *document = findDefinition(settings.definition, anatomy.family);
    if (!document) {
        error = "rig_motion_no_definition_for_family";
        return false;
    }
    const json *library = libraryFor(*document);
    if (!library) {
        error = "rig_motion_library_missing";
        return false;
    }
    RigMotion::Rig rig;
    if (!RigMotion::readRig(*document, rig, error))
        return false;
    out.definition = (*document)["id"].get<std::string>();

    out.restWorld.resize(h.size());
    for (size_t i = 0; i < h.size(); ++i) {
        const auto &node = h.nodes[i];
        if (node.parent >= static_cast<int>(i)) {
            error = "rig_motion_unordered_hierarchy";
            return false;
        }
        Vec3 position, scale;
        Quaternion rotation;
        RayTrophi::decomposeTRS(node.localBind, position, rotation, scale);
        if (std::fabs(scale.x - 1) > 1e-3f || std::fabs(scale.y - 1) > 1e-3f || std::fabs(scale.z - 1) > 1e-3f) {
            error = "rig_motion_requires_rigid_rest";
            return false;
        }
        out.restWorld[i] = node.parent < 0 ? node.localBind : out.restWorld[node.parent] * node.localBind;
    }
    std::unordered_map<std::string, int> roles;
    for (const auto &role : anatomy.roles)
        for (size_t i = 0; i < h.size(); ++i)
            if (h.nodes[i].uniqueName == role.bone)
                roles[role.role] = static_cast<int>(i);
    for (size_t i = 0; i < rig.names.size(); ++i) {
        const auto found = roles.find(rig.names[i]);
        if (found == roles.end() && (rig.names[i].find("_eye") != std::string::npos ||
            rig.names[i].find("_lid.") != std::string::npos || rig.names[i].starts_with("tongue."))) {
            out.node.push_back(-1);
            continue;
        }
        if (found == roles.end()) {
            error = "rig_motion_missing_role:" + rig.names[i];
            return false;
        }
        out.node.push_back(found->second);
        if (rig.parent[i] >= 0 && h.nodes[found->second].parent != out.node[rig.parent[i]]) {
            error = "rig_motion_broken_chain:" + rig.names[i];
            return false;
        }
    }
    auto world = [&](const std::string &name) {
        const auto &m = out.restWorld[out.node[rig.index(name)]];
        return Vec3(m.m[0][3], m.m[1][3], m.m[2][3]);
    };
    if (rig.isBird) {
        double topRest = 0.0;
        for (const auto &r : rig.rest)
            topRest = (std::max)(topRest, r.y);
        double topWorld = 0.0;
        for (size_t i = 0; i < rig.names.size(); ++i) {
            if (out.node[i] >= 0)
                topWorld = (std::max)(topWorld, static_cast<double>(out.restWorld[out.node[i]].m[1][3]));
        }
        out.size = topRest > 1e-4 ? (topWorld / topRest) : 1.0;
        out.origin = Vec3(0.0f, 0.0f, 0.0f);
        return out.motion.prepare(rig, *library, settings.motion, 1.0 / out.size, error,
                                  settings.variation, settings.seed, settings.mirror, settings.cycles);
    }
    const Vec3 pelvis = world("pelvis"), chest = world("chest"), paw = world("left_front.tip");
    if (chest.z <= pelvis.z || paw.x <= world("right_front.tip").x) {
        error = "rig_motion_requires_plus_z_forward";
        return false;
    }
    const double pelvisRest = rig.rest[rig.index("pelvis")].y, pawRest = rig.rest[rig.index("left_front.tip")].y;
    out.size = (pelvis.y - paw.y) / (pelvisRest - pawRest);
    if (!(out.size > 1e-4)) {
        error = "rig_motion_requires_standing_rest";
        return false;
    }
    const Vec3 root = world(rig.names[0]);
    out.origin = Vec3(root.x, static_cast<float>(paw.y - pawRest * out.size), root.z);
    for (size_t i = 0; i < rig.names.size(); ++i) {
        if (out.node[i] < 0) continue;
        const auto &m = out.restWorld[out.node[i]];
        rig.rest[i] = {(m.m[0][3] - out.origin.x) / out.size, (m.m[1][3] - out.origin.y) / out.size,
                       (m.m[2][3] - out.origin.z) / out.size};
    }
    if (!out.motion.prepare(rig, *library, settings.motion, 1 / out.size, error,
                            settings.variation, settings.seed, settings.mirror, settings.cycles)) {
        return false;
    }
    if (settings.slopeDegrees == 0 && settings.turnRadius == 0 && settings.transition.empty()) {
        return true;
    }
    RigMotion::Motion destination;
    const bool join = !settings.transition.empty();
    if (join && !destination.prepare(rig, *library, settings.transition, 1 / out.size, error,
                                     settings.variation, settings.seed, settings.mirror)) {
        return false;
    }
    return out.motion.route(settings.slopeDegrees, settings.turnRadius / out.size,
                            settings.cycles, join ? &destination : nullptr, error);
}

int clipFrames(const RigMotion::Motion &motion, const BodyMotionSettings &settings) {
    const double seconds = motion.seconds() * (motion.loops() ? settings.cycles : 1);
    const int count = static_cast<int>(std::lround(seconds * settings.fps));
    return motion.loops() ? (std::max)(4, count) : count + 1; // A loop closes on its first frame.
}
} // namespace

float lungeBiteSeconds() {
    for (const auto& library : motionLibraries()) {
        if (libraryId(library) != "quadruped" || !library.contains("actions")) {
            continue;
        }
        const auto& actions = library["actions"];
        if (!actions.contains("lunge_bite") || !actions["lunge_bite"].contains("events")) {
            continue;
        }
        for (const auto& event : actions["lunge_bite"]["events"]) {
            if (event.contains("name") && event["name"] == "bite" &&
                event.contains("joint") && event["joint"] == "jaw.tip" &&
                event.contains("time") && event["time"].is_number()) {
                const float t = event["time"].get<float>();
                return t > 0.f && t <= 10.f ? t : 0.f;
            }
        }
    }
    return 0.f;
}

const std::vector<json> &characterRigDefinitions() {
    static const auto documents = [] {
        auto all = readDocuments("rigs", "raytrophi.rig");
        all.erase(std::remove_if(all.begin(), all.end(),
                                 [](const json &doc) {
                                     RigMotion::Rig rig;
                                     std::string error;
                                     return !doc.contains("id") || !doc["id"].is_string() ||
                                            !RigMotion::readRig(doc, rig, error);
                                 }),
                  all.end());
        return all;
    }();
    return documents;
}

json listBodyMotions(const std::string &definition) {
    json out = json::array();
    const json *document = definition.empty() ? nullptr : findDefinition(definition, "");
    if (!definition.empty() && !document)
        return nullptr;
    const json *only = document ? libraryFor(*document) : nullptr;
    // One species has its own timing: ask the solver rather than repeat its hip-height scaling.
    RigMotion::Rig species;
    std::string error;
    const bool scaled = document && RigMotion::readRig(*document, species, error);
    for (const auto &library : motionLibraries()) {
        if (document ? &library != only : library.contains("base"))
            continue;
        for (const char *group : {"gaits", "actions"}) {
            if (!library.contains(group) || !library[group].is_object())
                continue;
            for (auto it = library[group].begin(); it != library[group].end(); ++it) {
                json row = {{"motion", it.key()}, {"family", library["plan"]}, {"library", libraryId(library)},
                            {"loops", group[0] == 'g'}};
                for (const char *key : {"seconds", "stride", "phases"})
                    if (it.value().contains(key))
                        row[key] = it.value()[key];
                RigMotion::Motion motion;
                if (scaled && motion.prepare(species, library, it.key(), 1.0, error)) {
                    if (row.contains("seconds") && row["seconds"].is_number()) {
                        const double ratio = motion.seconds() / row["seconds"].get<double>();
                        row["seconds"] = motion.seconds();
                        if (row.contains("phases") && row["phases"].is_array())
                            for (auto &phase : row["phases"])
                                if (phase.is_array() && !phase.empty() && phase[0].is_number())
                                    phase[0] = phase[0].get<double>() * ratio;
                    }
                    if (row.contains("stride"))
                        row["stride"] = motion.stride();
                }
                out.push_back(std::move(row));
            }
        }
    }
    return out;
}

bool inspectBodyMotion(const RayTrophi::NodeHierarchy &h, const RigAnatomy &anatomy,
                       const BodyMotionSettings &settings, double poseSeconds, json &output, std::string &error) {
    Binding b;
    if (!bindMotion(h, anatomy, settings, b, error))
        return false;
    output = {{"motion", settings.motion},
              {"definition", b.definition},
              {"size", b.size},
              {"cycles", settings.cycles},
              {"variation", settings.variation}, {"seed", settings.seed},
              {"mirror", settings.mirror}, {"slope_degrees", settings.slopeDegrees},
              {"turn_radius", settings.turnRadius}, {"transition", settings.transition},
              {"loops", b.motion.loops()},
              {"seconds", b.motion.seconds()},
              {"frames", clipFrames(b.motion, settings)},
              {"units", "metrics in metres of the reference size; multiply by size for scene units"},
              {"metrics", b.motion.report()}};
    if (b.motion.loops())
        output["speed_world"] = b.motion.stride() / b.motion.seconds() * b.size;
    if (poseSeconds >= 0) {
        const auto frame = b.motion.sample(poseSeconds);
        for (size_t i = 0; i < b.node.size(); ++i) {
            if (b.node[i] < 0) continue;
            const auto &p = frame.position[i];
            for (const auto &role : anatomy.roles)
                if (role.bone == h.nodes[b.node[i]].uniqueName)
                    output["pose"][role.role] = {p.x, p.y, p.z};
        }
    }
    return true;
}

bool buildBodyMotionClip(const RayTrophi::NodeHierarchy &h, const RigAnatomy &anatomy,
                         const BodyMotionSettings &settings, AnimationData &output, std::string &error) {
    Binding b;
    if (!bindMotion(h, anatomy, settings, b, error))
        return false;
    const int frames = clipFrames(b.motion, settings);
    AnimationData clip;
    clip.rigAuthoring = true;
    clip.ticksPerSecond = settings.fps;
    clip.duration = frames;
    clip.startFrame = 0;
    clip.endFrame = frames - 1;
    std::vector<int> joint(h.size(), -1);
    for (size_t i = 0; i < b.node.size(); ++i)
        if (b.node[i] >= 0) joint[b.node[i]] = static_cast<int>(i);

    for (int k = 0; k < frames; ++k) {
        const double phase = double(k) / frames * settings.cycles;
        const double time = b.motion.loops() ? phase * b.motion.seconds() : double(k) / settings.fps;
        const auto frame = b.motion.sample(time);
        std::vector<Matrix4x4> world(h.size());
        for (size_t i = 0; i < h.size(); ++i) {
            const auto &node = h.nodes[i];
            const Matrix4x4 parent = node.parent < 0 ? Matrix4x4::identity() : world[node.parent];
            Matrix4x4 local = node.localBind;
            if (joint[i] >= 0) {
                // The solver's rotation is relative to rest: apply it in world space, over the rest.
                Matrix4x4 posed = Matrix4x4::identity();
                const auto &r = frame.rotation[joint[i]];
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column)
                        for (int inner = 0; inner < 3; ++inner)
                            posed.m[row][column] = (inner == 0 ? 0.f : posed.m[row][column]) +
                                                   float(r.m[row][inner]) * b.restWorld[i].m[inner][column];
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column) {
                        local.m[row][column] = 0;
                        for (int inner = 0; inner < 3; ++inner)
                            local.m[row][column] += parent.m[inner][row] * posed.m[inner][column];
                    }
                if (b.motion.isBird() || joint[i] == 0) { // Birds move child feather/covert origins too.
                    const auto &p = frame.position[joint[i]];
                    const double forward = (joint[i] == 0 && settings.travel && b.motion.loops()) ? b.motion.stride() * phase : 0;
                    const Vec3 at(float(p.x * b.size) + b.origin.x - parent.m[0][3],
                                  float(p.y * b.size) + b.origin.y - parent.m[1][3],
                                  float((p.z + forward) * b.size) + b.origin.z - parent.m[2][3]);
                    for (int row = 0; row < 3; ++row)
                        local.m[row][3] =
                            parent.m[0][row] * at.x + parent.m[1][row] * at.y + parent.m[2][row] * at.z;
                }
            }
            world[i] = parent * local;
            Vec3 position, scale;
            Quaternion rotation;
            RayTrophi::decomposeTRS(local, position, rotation, scale);
            rotation.normalize();
            auto &turns = clip.rotationKeys[node.uniqueName];
            if (!turns.empty()) { // Same hemisphere, so interpolation takes the short way.
                const auto &last = turns.back().value;
                if (last.w * rotation.w + last.x * rotation.x + last.y * rotation.y + last.z * rotation.z < 0)
                    rotation = Quaternion(-rotation.w, -rotation.x, -rotation.y, -rotation.z);
            }
            turns.push_back({double(k), rotation});
            clip.positionKeys[node.uniqueName].push_back({double(k), position});
        }
    }
    output = std::move(clip);
    error.clear();
    return true;
}
} // namespace RigAuthoring
