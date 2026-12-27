#include "Hair/BodyMane.h"

#include "Animation/BodyCage.h"
#include "Animation/RigBodyMotion.h"
#include "Animation/RigTemplates.h"
#include "Hair/BodyScaleHelper.h"
#include "Hair/HairSystem.h"
#include "Renderer.h"
#include "Triangle.h"
#include "scene_ui.h"

#include <algorithm>
#include <cmath>

namespace Hair {
namespace {

std::string uniqueManeName(const HairSystem& system, const std::string& requested) {
    const std::string base = requested.empty() ? "HairGroom_mane" : requested;
    std::string candidate = base;
    for (int suffix = 1; system.exists(candidate); ++suffix) {
        candidate = base + "_" + std::to_string(suffix);
    }
    return candidate;
}

} // namespace

void maybeCreateBodyManeGroom(UIContext& ctx,
                              const std::string& mesh_name,
                              const std::string& base_groom_name,
                              const HairGenerationParams& base_params,
                              const std::vector<std::shared_ptr<Triangle>>& triangles,
                              std::vector<HairGroom>* out_created) {
    if (!base_params.useMeshMap || mesh_name.size() <= 5 ||
        mesh_name.compare(mesh_name.size() - 5, 5, "_Body") != 0) {
        return;
    }

    const std::string charName = mesh_name.substr(0, mesh_name.size() - 5);
    std::string rigTemplateId;
    for (const auto& model : ctx.scene.importedModelContexts) {
        if (model.importName == charName) {
            rigTemplateId = model.rigTemplateId;
            break;
        }
    }
    if (rigTemplateId.empty()) {
        SCENE_LOG_WARN("[BodyMane] Could not resolve rigTemplateId for character '" + charName + "'");
        return;
    }

    const nlohmann::json* bodyDef = nullptr;
    for (const auto& def : RigBody::definitions()) {
        if (def.value("rig", std::string()) == rigTemplateId) {
            bodyDef = &def;
            break;
        }
    }
    if (!bodyDef) {
        SCENE_LOG_WARN("[BodyMane] No body definition matches rigTemplateId '" + rigTemplateId + "'");
        return;
    }
    if (!bodyDef->contains("mane") || !(*bodyDef)["mane"].is_object()) {
        return; // Species without a mane (e.g. wolf, fox, puma)
    }

    const auto& maneDoc = (*bodyDef)["mane"];
    if (!maneDoc.contains("crest") || !maneDoc["crest"].is_array() || maneDoc["crest"].size() < 2) {
        SCENE_LOG_WARN("[BodyMane] Invalid mane.crest for rig '" + rigTemplateId + "'");
        return;
    }

    const float tmplH = Hair::templateBindHeightOf(rigTemplateId);
    const float bodyH = Hair::meshBindHeightOf(triangles);
    const float scale = (tmplH > 1e-4f && bodyH > 1e-4f) ? std::clamp(bodyH / tmplH, 0.1f, 5.0f) : 1.0f;

    const auto& crest = maneDoc["crest"];
    const float tailZ = maneDoc.value("tail_z", -999.0f) * scale;
    const float tailLen = maneDoc.value("tail_length", 0.0f) * scale;
    const float crestRadius = 0.045f * scale;
    const float tailRadius = 0.03f * scale;

    auto readV3 = [](const nlohmann::json& j, const char* k, Vec3 def) -> Vec3 {
        if (j.contains(k) && j[k].is_array() && j[k].size() >= 3) {
            return Vec3(j[k][0].get<float>(), j[k][1].get<float>(), j[k][2].get<float>());
        }
        return def;
    };
    const Vec3 sideDir = readV3(maneDoc, "side", Vec3(0.85f, -0.52f, 0.0f)).normalize();
    const Vec3 foreDir = readV3(maneDoc, "forelock_dir", Vec3(0.0f, -0.75f, 0.66f)).normalize();
    const Vec3 tailDir = readV3(maneDoc, "tail_dir", Vec3(0.0f, -0.96f, -0.28f)).normalize();
    const Vec3 maneColor = readV3(maneDoc, "color", Vec3(0.04f, 0.03f, 0.025f));
    const float forelockZ = crest.size() >= 2 ? crest[crest.size() - 2][0].get<float>() * scale : 999.0f;

    std::vector<std::shared_ptr<Triangle>> maneTris;
    for (const auto& tri : triangles) {
        const Vec3 c = (tri->getOriginalVertexPosition(0) +
                        tri->getOriginalVertexPosition(1) +
                        tri->getOriginalVertexPosition(2)) * (1.0f / 3.0f);
        float bestD2 = 1e9f;
        for (size_t i = 0; i + 1 < crest.size(); ++i) {
            const float z0 = crest[i][0].get<float>() * scale, y0 = crest[i][1].get<float>() * scale;
            const float z1 = crest[i + 1][0].get<float>() * scale, y1 = crest[i + 1][1].get<float>() * scale;
            const float dz = z1 - z0, dy = y1 - y0;
            const float seg2 = dz * dz + dy * dy;
            const float t = seg2 > 1e-8f ? std::clamp(((c.z - z0) * dz + (c.y - y0) * dy) / seg2, 0.0f, 1.0f) : 0.0f;
            const float pz = z0 + dz * t, py = y0 + dy * t;
            const float d2 = c.x * c.x + (c.z - pz) * (c.z - pz) + (c.y - py) * (c.y - py);
            if (d2 < bestD2) bestD2 = d2;
        }
        if ((bestD2 <= crestRadius * crestRadius && (c.z < forelockZ || std::abs(c.x) <= 0.025f * scale)) ||
            (tailLen > 0.01f * scale && c.z <= tailZ + tailRadius)) {
            maneTris.push_back(tri);
        }
    }
    if (maneTris.empty()) {
        SCENE_LOG_WARN("[BodyMane] No crest/tail triangles found on '" + mesh_name + "'");
        return;
    }

    auto& system = ctx.renderer.getHairSystem();
    const std::string maneName = uniqueManeName(system, base_groom_name + "_mane");
    HairGenerationParams mp = base_params;
    mp.useMeshMap = false;
    mp.guideCount = std::clamp<uint32_t>(static_cast<uint32_t>(maneTris.size() * 2u), 120u, 800u);
    mp.interpolatedPerGuide = (std::max)(base_params.interpolatedPerGuide, 2u);
    mp.length = 0.25f * scale;
    mp.clumpiness = 0.55f;
    mp.gravity = 0.35f;
    system.generateOnMesh(maneTris, mp, maneName);

    if (auto* mg = system.getGroom(maneName)) {
        for (size_t sIdx = 0; sIdx < mg->guides.size(); ++sIdx) {
            auto& strand = mg->guides[sIdx];
            strand.hasCoatColor = true;
            strand.coatColor = maneColor;
            if (strand.points.size() < 2) continue;
            Vec3 root = strand.points.front().position;
            const Vec3 rootN = strand.rootNormal.length() > 1e-4f
                ? strand.rootNormal.normalize()
                : Vec3(0.0f, 1.0f, 0.0f);

            bool isTail = false;
            float targetLen = 0.25f * scale;
            Vec3 targetDir = sideDir;
            if (tailLen > 0.01f * scale && root.z <= tailZ + tailRadius) {
                isTail = true;
                targetLen = tailLen;
                targetDir = tailDir;
            } else {
                float bestD2 = 1e9f;
                for (size_t i = 0; i + 1 < crest.size(); ++i) {
                    const float z0 = crest[i][0].get<float>() * scale;
                    const float y0 = crest[i][1].get<float>() * scale;
                    const float l0 = crest[i][2].get<float>() * scale;
                    const float z1 = crest[i + 1][0].get<float>() * scale;
                    const float y1 = crest[i + 1][1].get<float>() * scale;
                    const float l1 = crest[i + 1][2].get<float>() * scale;
                    const float dz = z1 - z0, dy = y1 - y0;
                    const float seg2 = dz * dz + dy * dy;
                    const float t = seg2 > 1e-8f ? std::clamp(((root.z - z0) * dz + (root.y - y0) * dy) / seg2, 0.0f, 1.0f) : 0.0f;
                    const float pz = z0 + dz * t, py = y0 + dy * t;
                    const float d2 = (root.z - pz) * (root.z - pz) + (root.y - py) * (root.y - py);
                    if (d2 < bestD2) {
                        bestD2 = d2;
                        targetLen = l0 + (l1 - l0) * t;
                    }
                }
                const uint32_t h = static_cast<uint32_t>(sIdx) * 2654435761u + 97u;
                const float lenVar = 0.875f + 0.25f * (static_cast<float>(h & 0xFFFFu) / 65535.0f);
                targetLen = std::clamp(targetLen * lenVar, 0.25f * scale, 0.32f * scale);
                if (root.z >= forelockZ) {
                    // Forelock starts between ears and falls onto forehead.
                    targetDir = Vec3(0.0f, -0.75f, 0.65f).normalize();
                    root.x *= 0.5f;
                } else {
                    // Shift mane root 1.5 cm laterally inward/downward from crest so cards don't form a blunt ridge.
                    const float sideSign = (sideDir.x >= 0.0f) ? 1.0f : -1.0f;
                    root.x += sideSign * (0.015f * scale);
                    root.y -= 0.010f * scale;
                }
                strand.points[0].position = root;
                if (!strand.groomedPositions.empty()) strand.groomedPositions[0] = root;
                if (!strand.restGroomedPositions.empty()) strand.restGroomedPositions[0] = root;
            }

            strand.baseLength = targetLen;
            const size_t n = strand.points.size();
            const float segLen = targetLen / static_cast<float>(n - 1);
            // Lift up/outward for at most the first 20%, then lie cleanly along the neck (1-2 cm off skin).
            const Vec3 liftVec = (Vec3(0.0f, 0.55f, 0.0f) + rootN * 0.80f).normalize();
            const Vec3 drapeVec = isTail
                ? (targetDir + Vec3(0.0f, -0.65f, 0.0f) + rootN * 0.15f).normalize()
                : (targetDir * 0.45f + Vec3(0.0f, -0.88f, 0.0f)).normalize();
            for (size_t i = 1; i < n; ++i) {
                const float f = static_cast<float>(i) / static_cast<float>(n - 1);
                const float archW = isTail
                    ? (1.0f - f) * 0.20f
                    : (f <= 0.20f ? (1.0f - f / 0.20f) : 0.0f);
                const Vec3 stepDir = (liftVec * archW + drapeVec * (1.0f - archW)).normalize();
                Vec3 nextPos = strand.points[i - 1].position + stepDir * segLen;
                if (!isTail) {
                    const float neckClear = 0.014f * scale;
                    const float intoSkin = Vec3::dot(nextPos - root, rootN);
                    if (intoSkin < neckClear) {
                        nextPos = nextPos + rootN * (neckClear - intoSkin);
                    }
                }
                strand.points[i].position = nextPos;
                strand.groomedPositions[i] = nextPos;
                if (i < strand.restGroomedPositions.size()) {
                    strand.restGroomedPositions[i] = nextPos;
                }
            }
            if (strand.restGroomedPositions.size() != strand.groomedPositions.size()) {
                strand.restGroomedPositions = strand.groomedPositions;
            }
        }
        mg->isDirty = true;
        system.regenerateInterpolated(maneName);
        if (out_created) out_created->push_back(*mg);
    }
}

} // namespace Hair
