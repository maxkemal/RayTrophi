#include "Animation/BoneAttachment.h"

#include "Matrix4x4.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_set>

namespace BoneAttachment {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDegToRad = kPi / 180.0f;
constexpr float kRadToDeg = 180.0f / kPi;
constexpr float kMatrixEps = 1e-6f;

std::mutex g_mutex;
std::vector<Entry> g_entries;

bool isFiniteVec3(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool parseVec3Json(const nlohmann::json& j, Vec3& out) {
    if (!j.is_array() || j.size() != 3 || !j[0].is_number() ||
        !j[1].is_number() || !j[2].is_number()) {
        return false;
    }
    Vec3 v(j[0].get<float>(), j[1].get<float>(), j[2].get<float>());
    if (!isFiniteVec3(v)) {
        return false;
    }
    out = v;
    return true;
}

Matrix4x4 composeLocalTransform(const Vec3& offset,
                                const Vec3& rotationDeg,
                                const Vec3& scale) {
    const float rx = rotationDeg.x * kDegToRad;
    const float ry = rotationDeg.y * kDegToRad;
    const float rz = rotationDeg.z * kDegToRad;
    const Matrix4x4 t = Matrix4x4::translation(offset);
    const Matrix4x4 r = Matrix4x4::rotationZ(rz) *
                        Matrix4x4::rotationY(ry) *
                        Matrix4x4::rotationX(rx);
    const Matrix4x4 s = Matrix4x4::scaling(scale);
    return t * r * s;
}

void decomposeLocalTransform(const Matrix4x4& mat,
                             Vec3& outOffset,
                             Vec3& outRotationDeg,
                             Vec3& outScale) {
    outOffset = Vec3(mat.m[0][3], mat.m[1][3], mat.m[2][3]);

    Vec3 col0(mat.m[0][0], mat.m[1][0], mat.m[2][0]);
    Vec3 col1(mat.m[0][1], mat.m[1][1], mat.m[2][1]);
    Vec3 col2(mat.m[0][2], mat.m[1][2], mat.m[2][2]);

    float sx = col0.length();
    float sy = col1.length();
    float sz = col2.length();
    if (sx < 1e-6f) sx = 1.0f;
    if (sy < 1e-6f) sy = 1.0f;
    if (sz < 1e-6f) sz = 1.0f;
    outScale = Vec3(sx, sy, sz);

    const float r00 = col0.x / sx;
    const float r10 = col0.y / sx;
    const float r20 = col0.z / sx;
    const float r11 = col1.y / sy;
    const float r21 = col1.z / sy;
    const float r12 = col2.y / sz;
    const float r22 = col2.z / sz;

    const float syVal = std::clamp(-r20, -1.0f, 1.0f);
    const float ry = std::asin(syVal);
    float rx = 0.0f;
    float rz = 0.0f;
    if (std::cos(ry) > 1e-5f) {
        rx = std::atan2(r21, r22);
        rz = std::atan2(r10, r00);
    } else {
        rx = std::atan2(-r12, r11);
        rz = 0.0f;
    }

    outRotationDeg = Vec3(rx * kRadToDeg, ry * kRadToDeg, rz * kRadToDeg);
}

bool matricesDiffer(const Matrix4x4& a, const Matrix4x4& b) {
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            if (std::fabs(a.m[r][c] - b.m[r][c]) > kMatrixEps) {
                return true;
            }
        }
    }
    return false;
}

const SceneData::ImportedModelContext* findCharacterContext(
    const SceneData& scene,
    const std::string& character) {
    for (const auto& ctx : scene.importedModelContexts) {
        if (ctx.importName == character) {
            return &ctx;
        }
    }
    return nullptr;
}

using SkeletonNodeType = decltype(SceneData::ImportedModelContext::skeletonNodes)::value_type;

const SkeletonNodeType* findSkeletonNode(
    const SceneData::ImportedModelContext& ctx,
    const std::string& boneName) {
    for (const auto& node : ctx.skeletonNodes) {
        if (node.name == boneName) {
            return &node;
        }
    }
    if (!ctx.importName.empty()) {
        const std::string prefixed = ctx.importName + "_" + boneName;
        for (const auto& node : ctx.skeletonNodes) {
            if (node.name == prefixed) {
                return &node;
            }
        }
    }
    return nullptr;
}

Matrix4x4 stripScale(const Matrix4x4& m) {
    Matrix4x4 out = m;
    for (int col = 0; col < 3; ++col) {
        const float x = out.m[0][col];
        const float y = out.m[1][col];
        const float z = out.m[2][col];
        const float len = std::sqrt(x * x + y * y + z * z);
        if (len > 1e-6f) {
            out.m[0][col] = x / len;
            out.m[1][col] = y / len;
            out.m[2][col] = z / len;
        }
    }
    return out;
}

// Mirrors PhysicalAnimation::placement(): character live world placement
// multiplied by per-model inverse converts raw rigJointGlobals to world space.
Matrix4x4 computeCharacterPlacement(const SceneData& scene,
                                    const SceneData::ImportedModelContext& ctx) {
    Matrix4x4 world = ctx.authoringOwned ? ctx.rigSceneTransform : Matrix4x4::identity();
    bool foundMesh = false;

    for (const auto& member : ctx.members) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(member);
        if (mesh && mesh->transform && mesh->hasSkinWeights()) {
            world = mesh->transform->getFinal();
            foundMesh = true;
            break;
        }
    }

    if (!foundMesh && !ctx.importName.empty()) {
        const std::string prefix = ctx.importName + "_";
        for (const auto& obj : scene.world.objects) {
            auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj);
            if (mesh && mesh->transform && mesh->hasSkinWeights() &&
                (mesh->nodeName == ctx.importName ||
                 mesh->nodeName.rfind(prefix, 0) == 0)) {
                world = mesh->transform->getFinal();
                break;
            }
        }
    }

    const auto& bones = scene.boneData;
    const auto found = bones.perModelInverses.find(ctx.importName);
    const Matrix4x4& modelInv = (found == bones.perModelInverses.end())
        ? bones.globalInverseTransform
        : found->second;
    return world * modelInv;
}

bool computeBoneWorldTransform(const SceneData& scene,
                               const SceneData::ImportedModelContext& ctx,
                               const std::string& boneName,
                               Matrix4x4& outBoneWorld) {
    const auto* node = findSkeletonNode(ctx, boneName);
    if (!node) {
        return false;
    }
    const Matrix4x4 placement = computeCharacterPlacement(scene, ctx);
    const auto it = ctx.rigJointGlobals.find(node->name);
    const Matrix4x4& jointGlobal = (it != ctx.rigJointGlobals.end())
        ? it->second
        : node->globalBindTransform;
    // Strip bone scale (e.g. Mixamo 0.01 cm->m hierarchy scale) so attached
    // meter-scale props/weapons use natural [1, 1, 1] scale and meter offsets.
    outBoneWorld = stripScale(placement * jointGlobal);
    return true;
}

bool objectBelongsToCharacterSkin(const SceneData& scene,
                                  const SceneData::ImportedModelContext& ctx,
                                  const std::string& objectName) {
    for (const auto& member : ctx.members) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(member);
        if (mesh && mesh->hasSkinWeights() && mesh->nodeName == objectName) {
            return true;
        }
    }
    const std::string prefix = ctx.importName + "_";
    for (const auto& obj : scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj);
        if (mesh && mesh->hasSkinWeights() && mesh->nodeName == objectName &&
            (mesh->nodeName == ctx.importName ||
             mesh->nodeName.rfind(prefix, 0) == 0)) {
            return true;
        }
    }
    return false;
}

bool applySingleEntry(SceneData& scene, const Entry& entry) {
    if (!entry.enabled || entry.object_name.empty() ||
        entry.character.empty() || entry.bone_name.empty()) {
        return false;
    }

    const auto* ctx = findCharacterContext(scene, entry.character);
    if (!ctx) {
        return false;
    }

    Matrix4x4 boneWorld = Matrix4x4::identity();
    if (!computeBoneWorldTransform(scene, *ctx, entry.bone_name, boneWorld)) {
        return false;
    }

    const Matrix4x4 localMat = composeLocalTransform(
        entry.offset, entry.rotation_deg, entry.scale);
    const Matrix4x4 targetWorld = boneWorld * localMat;

    bool anyMoved = false;
    std::unordered_set<Transform*> updatedTransforms;

    for (const auto& obj : scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj);
        if (!mesh || !mesh->transform || mesh->nodeName != entry.object_name) {
            continue;
        }
        Transform* tf = mesh->transform.get();
        if (!updatedTransforms.insert(tf).second) {
            continue;
        }
        const Matrix4x4 nextCurrent = targetWorld * tf->base.inverse();
        if (matricesDiffer(tf->current, nextCurrent)) {
            tf->setCurrent(nextCurrent);
            anyMoved = true;
        }
    }

    return anyMoved;
}

} // namespace

bool attach(SceneData& scene,
            const Entry& input,
            bool keepWorldPose,
            Entry* outEntry,
            std::string& error) {
    error.clear();
    if (input.object_name.empty()) {
        error = "object_name is required";
        return false;
    }
    if (input.character.empty()) {
        error = "character is required";
        return false;
    }
    if (input.bone_name.empty()) {
        error = "bone_name is required";
        return false;
    }
    if (!isFiniteVec3(input.offset) ||
        !isFiniteVec3(input.rotation_deg) ||
        !isFiniteVec3(input.scale)) {
        error = "offset, rotation_deg, and scale must be finite";
        return false;
    }
    if (std::fabs(input.scale.x) < 1e-6f ||
        std::fabs(input.scale.y) < 1e-6f ||
        std::fabs(input.scale.z) < 1e-6f) {
        error = "scale components must be non-zero";
        return false;
    }

    const auto* ctx = findCharacterContext(scene, input.character);
    if (!ctx) {
        error = "unknown_character: " + input.character;
        return false;
    }
    if (ctx->skeletonNodes.empty()) {
        error = "character_has_no_skeleton: " + input.character;
        return false;
    }
    const auto* matchedNode = findSkeletonNode(*ctx, input.bone_name);
    if (!matchedNode) {
        error = "unknown_bone: " + input.bone_name;
        return false;
    }
    if (objectBelongsToCharacterSkin(scene, *ctx, input.object_name)) {
        error = "cannot attach a character's own skinned mesh to its own skeleton";
        return false;
    }

    TriangleMesh* targetMesh = scene.getFlatNodeMesh(input.object_name);
    if (!targetMesh || !targetMesh->transform) {
        error = "unknown_object: " + input.object_name;
        return false;
    }

    Entry resolved = input;
    resolved.bone_name = matchedNode->name;
    if (keepWorldPose) {
        Matrix4x4 boneWorld = Matrix4x4::identity();
        if (computeBoneWorldTransform(scene, *ctx, resolved.bone_name, boneWorld)) {
            const Matrix4x4 objWorld = targetMesh->transform->getFinal();
            const Matrix4x4 localMat = boneWorld.inverse() * objWorld;
            decomposeLocalTransform(
                localMat, resolved.offset, resolved.rotation_deg, resolved.scale);
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = std::find_if(g_entries.begin(), g_entries.end(),
                               [&](const Entry& e) {
                                   return e.object_name == resolved.object_name;
                               });
        if (it != g_entries.end()) {
            *it = resolved;
        } else {
            g_entries.push_back(resolved);
        }
    }

    if (applySingleEntry(scene, resolved)) {
        g_gpu_refit_pending = true;
    }

    if (outEntry) {
        *outEntry = resolved;
    }
    return true;
}

bool detach(const std::string& objectName, std::string& error) {
    error.clear();
    if (objectName.empty()) {
        error = "object_name is required";
        return false;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto oldSize = g_entries.size();
    g_entries.erase(
        std::remove_if(g_entries.begin(), g_entries.end(),
                       [&](const Entry& e) { return e.object_name == objectName; }),
        g_entries.end());
    if (g_entries.size() == oldSize) {
        error = "attachment_not_found: " + objectName;
        return false;
    }
    return true;
}

std::vector<Entry> list(const std::string& characterFilter) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (characterFilter.empty()) {
        return g_entries;
    }
    std::vector<Entry> out;
    for (const auto& e : g_entries) {
        if (e.character == characterFilter) {
            out.push_back(e);
        }
    }
    return out;
}

bool hasAny() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return !g_entries.empty();
}

void clear(const std::string& characterFilter) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (characterFilter.empty()) {
        g_entries.clear();
        return;
    }
    g_entries.erase(
        std::remove_if(g_entries.begin(), g_entries.end(),
                       [&](const Entry& e) { return e.character == characterFilter; }),
        g_entries.end());
}

bool apply(SceneData& scene) {
    std::vector<Entry> snapshot;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (g_entries.empty()) {
            return false;
        }
        snapshot = g_entries;
    }

    bool anyMoved = false;
    for (const auto& entry : snapshot) {
        if (applySingleEntry(scene, entry)) {
            anyMoved = true;
        }
    }
    if (anyMoved) {
        g_gpu_refit_pending = true;
    }
    return anyMoved;
}

nlohmann::json entryToJson(const Entry& e) {
    return nlohmann::json{
        {"object_name", e.object_name},
        {"character", e.character},
        {"bone_name", e.bone_name},
        {"offset", {e.offset.x, e.offset.y, e.offset.z}},
        {"rotation_deg", {e.rotation_deg.x, e.rotation_deg.y, e.rotation_deg.z}},
        {"scale", {e.scale.x, e.scale.y, e.scale.z}},
        {"enabled", e.enabled}
    };
}

bool entryFromJson(const nlohmann::json& j, Entry& out, std::string& error) {
    error.clear();
    if (!j.is_object()) {
        error = "attachment entry must be a JSON object";
        return false;
    }
    Entry e;
    if (j.contains("object_name") && j["object_name"].is_string()) {
        e.object_name = j["object_name"].get<std::string>();
    }
    if (j.contains("character") && j["character"].is_string()) {
        e.character = j["character"].get<std::string>();
    }
    if (j.contains("bone_name") && j["bone_name"].is_string()) {
        e.bone_name = j["bone_name"].get<std::string>();
    }
    if (j.contains("offset")) {
        if (!parseVec3Json(j["offset"], e.offset)) {
            error = "offset must be a 3-number array";
            return false;
        }
    }
    if (j.contains("rotation_deg")) {
        if (!parseVec3Json(j["rotation_deg"], e.rotation_deg)) {
            error = "rotation_deg must be a 3-number array";
            return false;
        }
    }
    if (j.contains("scale")) {
        if (!parseVec3Json(j["scale"], e.scale)) {
            error = "scale must be a 3-number array";
            return false;
        }
    }
    if (j.contains("enabled") && j["enabled"].is_boolean()) {
        e.enabled = j["enabled"].get<bool>();
    }
    out = std::move(e);
    return true;
}

nlohmann::json serialize() {
    std::lock_guard<std::mutex> lock(g_mutex);
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& e : g_entries) {
        arr.push_back(entryToJson(e));
    }
    return arr;
}

void deserialize(const nlohmann::json& j) {
    std::vector<Entry> parsed;
    if (j.is_array()) {
        for (const auto& item : j) {
            Entry e;
            std::string err;
            if (entryFromJson(item, e, err) &&
                !e.object_name.empty() && !e.character.empty() && !e.bone_name.empty()) {
                parsed.push_back(std::move(e));
            }
        }
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    g_entries = std::move(parsed);
}

} // namespace BoneAttachment
