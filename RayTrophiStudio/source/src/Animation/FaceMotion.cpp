#include "Animation/FaceMotion.h"
#include "Animation/RigBodyMotion.h"
#include "FaceMotionInternal.h"
#include "AnimationController.h"
#include "TriangleMesh.h"
#include <algorithm>
#include <cmath>
#include <mutex>

namespace PhysicalAnimation {
namespace {
using Json = nlohmann::json;
using Model = SceneData::ImportedModelContext;
// Keyed by character name. Animator swaps, clip changes, play/scrub and rig
// revisions keep the setting; only scene replacement (clear) drops it.
struct FaceState {
    std::string templateId;
    bool dirty = true;
    int frame = -1; // Timeline frame of the last published pose.
    Matrix4x4 lastHead;
    std::vector<Matrix4x4> shown; // Palette slots last published, to report real changes.
    float shownRaise = 0;
    bool enabled = false, gaze = false, applied = false;
    Vec3 target{0.f};
    std::string expression = "calm", tongue = "rest";
    float strength = 1, jaw = 0, ear = 0, lip = 0;
    float open = 0, fold = 0, raise = 0, yaw = 0, nod = 0, eyeX = 0, eyeY = 0;
    double time = 0;
    Vec3 lidAxis{1, 0, 0}; // Hinge of the left eye's lids; from the rig file, like the two angles.
    float lidUpper = 38, lidLower = 12;
    std::unordered_map<std::string, std::string> bones;
};
std::unordered_map<std::string, FaceState> faces;
std::mutex faceMutex;

const Json* expressions(const Model& model) {
    for (const auto& doc : RigAuthoring::characterRigDefinitions()) {
        if (doc["id"] == model.rigTemplateId && doc.contains("face") && doc["face"].is_object()) {
            return &doc["face"];
        }
    }
    return nullptr;
}

void readLids(const Model& model, FaceState& f) {
    for (const auto& doc : RigAuthoring::characterRigDefinitions()) {
        if (doc["id"] != model.rigTemplateId || !doc.contains("lids") || !doc["lids"].is_object()) continue;
        const auto& lids = doc["lids"];
        const auto number = [&](const char* key) { return lids.contains(key) && lids[key].is_number(); };
        if (!lids.contains("axis") || !lids["axis"].is_array() || lids["axis"].size() != 3 || !number("upper") || !number("lower")) return;
        for (const auto& v : lids["axis"])
            if (!v.is_number()) return;
        const Vec3 axis(lids["axis"][0].get<float>(), lids["axis"][1].get<float>(), lids["axis"][2].get<float>());
        if (!(axis.length() > .5f)) return;
        f.lidAxis = axis.normalize();
        f.lidUpper = std::clamp(lids["upper"].get<float>(), 0.f, 110.f);
        f.lidLower = std::clamp(lids["lower"].get<float>(), 0.f, 60.f);
        return;
    }
}

void lips(Model& model, float weight) {
    for (const auto& item : model.members) {
        auto* mesh = dynamic_cast<TriangleMesh*>(item.get());
        if (!mesh || !mesh->geometry) continue;
        for (auto& shape : mesh->geometry->shapes) {
            if (shape.name == "lip_raise") shape.weight = weight;
        }
    }
}
}

bool faceCommand(SceneData& scene, const std::string& op, const Json& p, Json& out,
                 std::string& error) {
    std::lock_guard<std::mutex> lock(faceMutex);
    error = "invalid_face_settings";
    if (!p.is_object() || !p.contains("character") || !p["character"].is_string() ||
        (op != "get" && op != "set")) return false;
    const auto& characterName = p["character"].get_ref<const std::string&>();
    for (auto& model : scene.importedModelContexts) {
        if (model.importName != characterName) continue;
        const auto* presets = expressions(model);
        FaceState next;
        const auto existing = faces.find(model.importName);
        if (existing != faces.end() && existing->second.templateId == model.rigTemplateId)
            next = existing->second;
        next.templateId = model.rigTemplateId;
        next.bones.clear();
        for (const auto& role : model.rigAnatomy.roles) next.bones[role.role] = role.bone;
        readLids(model, next);
        const bool ready = presets && next.bones.count("left_eye") && next.bones.count("right_eye")
            && next.bones.count("jaw") && next.bones.count("tongue.1");
        if (op == "set") {
            if (!ready) {
                error = "face_missing_joints";
                return false;
            }
            for (const auto& field : p.items()) {
                const auto& key = field.key();
                if (key != "character" && key != "enabled" && key != "target" &&
                    key != "expression" && key != "strength" && key != "jaw" &&
                    key != "tongue") return false;
            }
            if (p.contains("enabled") && !p["enabled"].is_boolean()) return false;
            next.enabled = p.value("enabled", true);
            if (p.contains("expression")) {
                if (!p["expression"].is_string()) return false;
                next.expression = p["expression"].get<std::string>();
                if (!presets->contains(next.expression)) return false;
                const auto& row = presets->at(next.expression);
                if (!row.is_array() || row.size() != 4 || !row[0].is_number() ||
                    !row[1].is_number() || !row[2].is_number() || !row[3].is_string()) return false;
                next.jaw = row[0].get<float>();
                next.ear = row[1].get<float>();
                next.lip = row[2].get<float>();
                next.tongue = row[3].get<std::string>();
            }
            if (p.contains("target")) {
                const auto& t = p["target"];
                next.gaze = !t.is_null();
                if (next.gaze) {
                    if (!t.is_array() || t.size() != 3 || !t[0].is_number() ||
                        !t[1].is_number() || !t[2].is_number()) return false;
                    next.target = Vec3(t[0].get<float>(), t[1].get<float>(), t[2].get<float>());
                    if (!finite(next.target)) return false;
                }
            }
            if (p.contains("strength") && !p["strength"].is_number()) return false;
            if (p.contains("jaw") && !p["jaw"].is_number()) return false;
            if (p.contains("tongue") && !p["tongue"].is_string()) return false;
            next.strength = p.value("strength", next.strength);
            next.jaw = p.value("jaw", next.jaw);
            next.tongue = p.value("tongue", next.tongue);
            if (!(next.strength >= 0 && next.strength <= 1 && next.jaw >= 0 && next.jaw <= 35 &&
                  next.lip >= 0 && next.lip <= 1 && std::abs(next.ear) <= 90)) return false;
            if (next.tongue != "rest" && next.tongue != "pant" && next.tongue != "lick") return false;
            next.dirty = true;
            faces[model.importName] = next;
        }
        out = {{"character", model.importName}, {"enabled", ready && next.enabled},
               {"status", ready ? "ready" : "missing_joints"}, {"expression", next.expression},
               {"strength", next.strength}, {"jaw", next.jaw}, {"tongue", next.tongue},
               {"eye_degrees", {next.eyeX, next.eyeY}}, {"lip_raise", next.raise},
               {"target", next.gaze ? Json::array({next.target.x, next.target.y, next.target.z})
                                    : Json(nullptr)}};
        error.clear();
        return true;
    }
    error = "unknown_character";
    return false;
}

namespace Face {
bool evaluate(Model& model, const Matrix4x4& world, float dt, Pose& pose,bool authoredClock) {
    std::lock_guard<std::mutex> lock(faceMutex);
    auto found = faces.find(model.importName);
    if (found == faces.end()) return false;
    auto& f = found->second;
    if (f.templateId != model.rigTemplateId) {
        faces.erase(found);
        return false;
    }
    if (!f.enabled) {
        if (!f.applied) return false;
        lips(model, 0.f);
        f.applied = false;
        f.dirty = true;
        f.open = f.fold = f.raise = f.yaw = f.nod = f.eyeX = f.eyeY = 0;
        return true;
    }
    if (f.bones.empty()) {
        for (const auto& role : model.rigAnatomy.roles) f.bones[role.role] = role.bone;
        readLids(model, f);
    }
    if (!std::isfinite(dt) || dt < 0 || (!authoredClock&&model.animator && model.animator->isPaused())) dt = 0;
    f.time += dt;
    auto matrix = [&](const std::string& role, Matrix4x4& result) {
        const auto key = f.bones.find(role);
        if (key == f.bones.end()) return false;
        const auto joint = model.rigJointGlobals.find(key->second);
        if (joint == model.rigJointGlobals.end()) return false;
        result = world * joint->second;
        return true;
    };
    Matrix4x4 head;
    if (!matrix("head", head)) return false;
    constexpr float rad = .01745329252f;
    // Without elapsed time (paused, scrub, fresh setting) jump to the target;
    // between playback frames (same base pose) hold.
    bool snap = false;
    if (dt == 0) {
        snap = f.dirty;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) snap = snap || head.m[r][c] != f.lastHead.m[r][c];
    }
    f.dirty = false;
    f.lastHead = head;
    const float mix = snap ? 1.f : 1 - std::exp(-dt * 14);
    const float lag = snap ? 1.f : 1 - std::exp(-dt * 6);
    f.open += (f.jaw * f.strength - f.open) * mix;
    f.fold += (f.ear * f.strength - f.fold) * mix;
    f.raise += (f.lip * f.strength - f.raise) * mix;
    float x = 0, y = 0;
    if (f.gaze) {
        const Vec3 d = head.inverse().transform_point(f.target);
        x = std::atan2(d.x, d.z) / rad;
        y = -std::atan2(d.y, std::hypot(d.x, d.z)) / rad;
        if (std::abs(x) > 155 && std::abs(f.yaw) > 1) x = std::copysign(std::abs(x), f.yaw);
    }
    f.yaw += (std::clamp(x - std::clamp(x, -25.f, 25.f), -65.f, 65.f) - f.yaw) * lag;
    f.nod += (std::clamp(y - std::clamp(y, -15.f, 15.f), -30.f, 30.f) - f.nod) * lag;
    const float time = static_cast<float>(f.time);
    const float dart = .5f * std::sin(std::floor(time * 2.3f) * 17.f);
    f.eyeX = std::clamp(x - f.yaw + dart, -25.f, 25.f);
    f.eyeY = std::clamp(y - f.nod, -15.f, 15.f);
    auto rotate = [&](const std::string& role, float yaw, float pitch) {
        Matrix4x4 at;
        if (!matrix(role, at)) return;
        const auto p = origin(at);
        const auto axis = [&](Vec3 v) { return at.transform_vector(v).normalize(); };
        pose[f.bones.at(role)] = around(p, axis(Vec3(0, 1, 0)), yaw * rad) *
                                 around(p, axis(Vec3(1, 0, 0)), pitch * rad);
    };
    rotate("neck.1", .4f * f.yaw, .4f * f.nod);
    rotate("head", .6f * f.yaw, .6f * f.nod);
    const float blink = (std::max)(0.f, 1.f - std::abs(std::fmod(time, 3.7f) - 2.6f) / .09f);
    for (const std::string side : {"left_", "right_"}) {
        rotate(side + "eye", f.eyeX, f.eyeY);
        const Vec3 hinge = side == "left_" ? f.lidAxis : Vec3(f.lidAxis.x, -f.lidAxis.y, -f.lidAxis.z);
        for (const auto& [lid, degrees] : {std::pair<const char*, float>{"lid.upper", f.lidUpper}, {"lid.lower", -f.lidLower}}) {
            Matrix4x4 at;
            if (matrix(side + lid, at))
                pose[f.bones.at(side + lid)] = around(origin(at), at.transform_vector(hinge).normalize(), degrees * blink * rad);
        }
        rotate(side + "ear", 0, -f.fold);
    }
    rotate("jaw", 0, f.open);
    const float tongue = f.tongue == "pant" ? 10 + 7 * std::sin(time * 11) :
                         f.tongue == "lick" ? -28 * std::sin(time * 5) : 0;
    rotate("tongue.1", 0, tongue * f.strength);
    rotate("tongue.2", 0, .6f * tongue * f.strength);
    lips(model, f.raise);
    f.applied = true;
    return true;
}

bool active(const std::string& name) {
    std::lock_guard<std::mutex> lock(faceMutex);
    const auto found = faces.find(name);
    return found != faces.end() && (found->second.enabled || found->second.applied);
}

bool needsEvaluation(int frame) {
    std::lock_guard<std::mutex> lock(faceMutex);
    for (const auto& item : faces) {
        const auto& f = item.second;
        if (f.enabled ? (f.dirty || f.frame != frame) : f.applied) return true;
    }
    return false;
}

bool anyActive() {
    std::lock_guard<std::mutex> lock(faceMutex);
    for (const auto& item : faces)
        if (item.second.enabled || item.second.applied) return true;
    return false;
}

bool poseChanged(const Model& model, const std::vector<Matrix4x4>& palette, int frame) {
    std::lock_guard<std::mutex> lock(faceMutex);
    const auto found = faces.find(model.importName);
    if (found == faces.end()) return true;
    auto& f = found->second;
    f.frame = frame;
    std::vector<Matrix4x4> now;
    now.reserve(model.skeletonNodes.size());
    for (const auto& joint : model.skeletonNodes)
        if (joint.boneIndex >= 0 && static_cast<size_t>(joint.boneIndex) < palette.size())
            now.push_back(palette[joint.boneIndex]);
    bool changed = now.size() != f.shown.size() || f.raise != f.shownRaise;
    for (size_t i = 0; !changed && i < now.size(); ++i)
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) changed = changed || now[i].m[r][c] != f.shown[i].m[r][c];
    f.shown = std::move(now);
    f.shownRaise = f.raise;
    return changed;
}

void clear() {
    std::lock_guard<std::mutex> lock(faceMutex);
    faces.clear();
}
}

nlohmann::json serializeFace(const std::string& characterName) {
    std::lock_guard<std::mutex> lock(faceMutex);
    const auto it = faces.find(characterName);
    if (it == faces.end()) return Json(nullptr);
    const FaceState& f = it->second;
    if (!f.enabled && !f.gaze && f.expression == "calm" && f.jaw == 0.0f &&
        f.strength == 1.0f && f.tongue == "rest") {
        return Json(nullptr);
    }
    return Json{
        {"templateId", f.templateId},
        {"enabled", f.enabled},
        {"gaze", f.gaze},
        {"target", Json::array({f.target.x, f.target.y, f.target.z})},
        {"expression", f.expression},
        {"tongue", f.tongue},
        {"strength", f.strength},
        {"jaw", f.jaw},
        {"ear", f.ear},
        {"lip", f.lip}
    };
}

void deserializeFace(const std::string& characterName, const nlohmann::json& j) {
    if (!j.is_object() || characterName.empty()) return;
    std::lock_guard<std::mutex> lock(faceMutex);
    FaceState f;
    f.templateId = j.value("templateId", std::string());
    f.enabled = j.value("enabled", false);
    f.gaze = j.value("gaze", false);
    if (j.contains("target") && j["target"].is_array() && j["target"].size() >= 3) {
        f.target = Vec3(j["target"][0].get<float>(), j["target"][1].get<float>(),
                        j["target"][2].get<float>());
    }
    f.expression = j.value("expression", std::string("calm"));
    f.tongue = j.value("tongue", std::string("rest"));
    f.strength = std::clamp(j.value("strength", 1.0f), 0.0f, 1.0f);
    f.jaw = std::clamp(j.value("jaw", 0.0f), 0.0f, 35.0f);
    f.ear = std::clamp(j.value("ear", 0.0f), -90.0f, 90.0f);
    f.lip = std::clamp(j.value("lip", 0.0f), 0.0f, 1.0f);
    f.dirty = true;
    f.applied = false;
    faces[characterName] = std::move(f);
}
}
