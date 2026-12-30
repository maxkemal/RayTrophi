#include "Api/RtApiGameFur.h"

#include "Animation/BodyCage.h"
#include "Animation/RigBodyMotion.h"
#include "Animation/RigMotionSolver.h"
#include "Animation/RigTemplates.h"
#include "Api/RtApiHairCards.h"
#include "Api/RtApiInternal.h"
#include "DNA/GeometryDetail.h"
#include "GeometryNodesV2.h"
#include "Hair/BodyMane.h"
#include "../Hair/HairCinematicLighting.h"
#include "Hair/BodyScaleHelper.h"
#include "Hair/GameFurBaker.h"
#include "Hair/HairSystem.h"
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "ProjectManager.h"
#include "Renderer.h"
#include "SceneHistory.h"
#include "Texture.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "scene_ui.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

extern bool g_texture_pool_dirty;

namespace rtapi {
namespace {

std::shared_ptr<TriangleMesh> findBodyMesh(UIContext& ctx, const std::string& character) {
    const std::string want = character + "_Body";
    for (const auto& obj : ctx.scene.world.objects) {
        if (auto m = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
            if (m->nodeName == want) return m;
        }
    }
    return {};
}

std::shared_ptr<TriangleMesh> findMeshByName(UIContext& ctx, const std::string& name) {
    for (const auto& obj : ctx.scene.world.objects) {
        if (auto m = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
            if (m->nodeName == name) return m;
        }
    }
    return nullptr;
}

std::shared_ptr<TriangleMesh> buildStripTriangleMesh(const std::string& name,
                                                     const std::shared_ptr<TriangleMesh>& scalp,
                                                     const Hair::GameFurStripMesh& sm,
                                                     uint16_t materialId,
                                                     const std::vector<Matrix4x4>& finalBones) {
    auto mesh = std::make_shared<TriangleMesh>();
    mesh->nodeName = name;
    mesh->transform = std::make_shared<Transform>();
    if (scalp->transform) mesh->transform->setBase(scalp->transform->getFinal());
    auto& geom = *mesh->geometry;
    geom.resize_vertices(sm.positions.size());
    for (const char* attr : {"P", "P_orig", "N", "N_orig"}) geom.add_attribute<Vec3>(attr);
    geom.add_attribute<Vec2>("uv");
    geom.add_attribute<uint16_t>("materialID");
    auto* p = geom.get_attribute_data_mut<Vec3>("P");
    auto* p0 = geom.get_attribute_data_mut<Vec3>("P_orig");
    auto* n = geom.get_attribute_data_mut<Vec3>("N");
    auto* n0 = geom.get_attribute_data_mut<Vec3>("N_orig");
    auto* uv = geom.get_attribute_data_mut<Vec2>("uv");
    auto* ids = geom.get_attribute_data_mut<uint16_t>("materialID");
    for (size_t i = 0; i < sm.positions.size(); ++i) {
        p[i] = p0[i] = sm.positions[i];
        n[i] = n0[i] = sm.normals[i];
        uv[i] = sm.uvs[i];
        ids[i] = materialId;
    }
    geom.indices.assign(sm.indices.begin(), sm.indices.end());
    if (sm.skinWeights.size() == sm.positions.size()) {
        geom.skin_weights = sm.skinWeights;
    }
    GeometryNodesV2::rebakeFromOrig(*mesh);
    if (!geom.skin_weights.empty() && !finalBones.empty()) {
        mesh->applySkinning(finalBones);
    }
    return mesh;
}

class BakeGameFurCommand final : public SceneCommand {
  public:
    BakeGameFurCommand(std::shared_ptr<TriangleMesh> bodyMesh,
                       std::shared_ptr<DNA::GeometryDetail> afterGeom,
                       PrincipledBSDF* skinMat,
                       std::shared_ptr<Texture> afterAlbedo,
                       std::shared_ptr<Texture> afterNormal,
                       Vec3 afterBaseColor,
                       float afterRoughness,
                       std::vector<std::shared_ptr<TriangleMesh>> stripMeshes,
                       std::vector<std::shared_ptr<TriangleMesh>> replacedStripMeshes,
                       std::string description)
        : body_(std::move(bodyMesh)),
          beforeGeom_(body_ ? body_->geometry : nullptr),
          afterGeom_(std::move(afterGeom)),
          skinMat_(skinMat),
          afterAlbedo_(std::move(afterAlbedo)),
          afterNormal_(std::move(afterNormal)),
          afterColor_(afterBaseColor),
          afterRough_(afterRoughness),
          strips_(std::move(stripMeshes)),
          replacedStrips_(std::move(replacedStripMeshes)),
          desc_(std::move(description)) {
        if (skinMat_) {
            beforeAlbedo_ = skinMat_->albedoProperty.texture;
            beforeNormal_ = skinMat_->normalProperty.texture;
            beforeColor_ = skinMat_->albedoProperty.color;
            beforeRough_ = skinMat_->roughnessProperty.intensity;
        }
    }

    void execute(UIContext& ctx) override {
        if (body_ && afterGeom_) {
            body_->geometry = afterGeom_;
            GeometryNodesV2::rebakeFromOrig(*body_);
            if (body_->hasSkinWeights() && !ctx.renderer.finalBoneMatrices.empty()) {
                body_->applySkinning(ctx.renderer.finalBoneMatrices);
            }
        }
        if (skinMat_) {
            skinMat_->albedoProperty.texture = afterAlbedo_;
            skinMat_->normalProperty.texture = afterNormal_;
            skinMat_->albedoProperty.color = afterColor_;
            skinMat_->roughnessProperty.intensity = afterRough_;
            g_materials_dirty = true;
            g_texture_pool_dirty = true;
        }
        auto& objs = ctx.scene.world.objects;
        for (const auto& oldM : replacedStrips_) {
            if (ctx.selection.hasSelection() && ctx.selection.selected.mesh_object == oldM) {
                ctx.selection.clearSelection();
            }
            objs.erase(std::remove(objs.begin(), objs.end(), oldM), objs.end());
        }
        objs.insert(objs.end(), strips_.begin(), strips_.end());
        refresh(ctx);
    }

    void undo(UIContext& ctx) override {
        auto& objs = ctx.scene.world.objects;
        for (const auto& m : strips_) {
            if (ctx.selection.hasSelection() && ctx.selection.selected.mesh_object == m) {
                ctx.selection.clearSelection();
            }
            objs.erase(std::remove(objs.begin(), objs.end(), m), objs.end());
        }
        objs.insert(objs.end(), replacedStrips_.begin(), replacedStrips_.end());
        if (body_ && beforeGeom_) {
            body_->geometry = beforeGeom_;
            GeometryNodesV2::rebakeFromOrig(*body_);
            if (body_->hasSkinWeights() && !ctx.renderer.finalBoneMatrices.empty()) {
                body_->applySkinning(ctx.renderer.finalBoneMatrices);
            }
        }
        if (skinMat_) {
            skinMat_->albedoProperty.texture = beforeAlbedo_;
            skinMat_->normalProperty.texture = beforeNormal_;
            skinMat_->albedoProperty.color = beforeColor_;
            skinMat_->roughnessProperty.intensity = beforeRough_;
            g_materials_dirty = true;
            g_texture_pool_dirty = true;
        }
        refresh(ctx);
    }

    Type getType() const override { return Type::Heavy; }
    std::string getDescription() const override { return desc_; }

  private:
    static void refresh(UIContext& ctx) {
        scheduleSceneMutationRebuilds(ctx, true);
        ui.mesh_cache_valid = false;
        ctx.start_render = true;
        ProjectManager::getInstance().markModified();
    }

    std::shared_ptr<TriangleMesh> body_;
    std::shared_ptr<DNA::GeometryDetail> beforeGeom_, afterGeom_;
    PrincipledBSDF* skinMat_ = nullptr;
    std::shared_ptr<Texture> beforeAlbedo_, afterAlbedo_, beforeNormal_, afterNormal_;
    Vec3 beforeColor_{1, 1, 1}, afterColor_{1, 1, 1};
    float beforeRough_ = 0.75f, afterRough_ = 0.85f;
    std::vector<std::shared_ptr<TriangleMesh>> strips_;
    std::vector<std::shared_ptr<TriangleMesh>> replacedStrips_;
    std::string desc_;
};

class AutoManeGroomCommand final : public SceneCommand {
  public:
    AutoManeGroomCommand(Hair::HairGroom groom,unsigned bounces) : groom_(std::move(groom)), bounces_(bounces) {}
    void execute(UIContext& ctx) override {
        auto& sys = ctx.renderer.getHairSystem();
        if (!sys.exists(groom_.name)&&sys.appendGroom(Hair::HairGroom(groom_))) Hair::CinematicLighting::set(sys,groom_.name,bounces_);
        scheduleSceneMutationRebuilds(ctx, true);
        ctx.start_render = true;
        ProjectManager::getInstance().markModified();
    }
    void undo(UIContext& ctx) override {
        ctx.renderer.getHairSystem().removeGroom(groom_.name);
        scheduleSceneMutationRebuilds(ctx, true);
        ctx.start_render = true;
        ProjectManager::getInstance().markModified();
    }
    Type getType() const override { return Type::Heavy; }
    std::string getDescription() const override { return "Auto mane groom " + groom_.name; }
  private:
    Hair::HairGroom groom_;
    unsigned bounces_=0;
};

} // namespace

Result bakeGameFur(const GameFurRequest& request, nlohmann::json& out) {
    out = nlohmann::json::object();
    if (!g_ctx || !g_history) return Result::fail("api_not_bound");
    if (renderJobActive()) return Result::fail("scene_locked");
    if (request.character.empty()) return Result::fail("invalid_character");
    if (request.quality != "light" && request.quality != "cinematic_light") {
        return Result::fail("quality must be 'light' or 'cinematic_light'");
    }
    if (request.resolution < 256 || request.resolution > 4096) {
        return Result::fail("resolution must be between 256 and 4096");
    }

    const auto start = std::chrono::steady_clock::now();
    auto bodyMesh = findBodyMesh(*g_ctx, request.character);
    if (!bodyMesh || !bodyMesh->geometry) {
        return Result::fail("character body mesh not found: " + request.character + "_Body");
    }

    std::string rigTemplateId;
    for (const auto& model : g_ctx->scene.importedModelContexts) {
        if (model.importName == request.character) {
            rigTemplateId = model.rigTemplateId;
            break;
        }
    }
    const float tmplH = Hair::templateBindHeightOf(rigTemplateId);
    const float bodyH = Hair::meshBindHeightOf(*bodyMesh->geometry);
    const float bodyScale = std::clamp(bodyH / tmplH, 0.1f, 5.0f);

    Hair::GameFurBakedSkin skin;
    std::string error;
    if (!Hair::bakeGameFurSkin(*bodyMesh, uint32_t(request.resolution), skin, error,
                               rigTemplateId, bodyScale)) {
        return Result::fail(error);
    }

    const size_t boneCap = g_ctx->scene.boneData.getBoneIndexCapacity();
    std::vector<std::string> sceneBoneNames(boneCap);
    for (size_t bi = 0; bi < boneCap; ++bi) {
        sceneBoneNames[bi] = g_ctx->scene.boneData.getBoneNameByIndex(static_cast<unsigned int>(bi));
    }

    Hair::GameFurStripMesh lod0Strips, lod1Strips;
    Hair::GameFurStripTexture stripTex;
    if (!Hair::buildGameFurStripsAndWhiskers(*skin.unwrappedGeometry, rigTemplateId, bodyScale,
                                             12000u, true, lod0Strips, &stripTex, error,
                                             request.lods ? &lod1Strips : nullptr,
                                             request.lods ? 4000u : 0u,
                                             &sceneBoneNames, request.character)) {
        return Result::fail(error);
    }

    static std::atomic<uint64_t> s_bakeSeq{0};
    const uint64_t bakeSeq = ++s_bakeSeq;
    const std::string seqSuffix = "_" + std::to_string(bakeSeq);

    PrincipledBSDF* skinMat = nullptr;
    if (const uint16_t* mids = bodyMesh->geometry->get_material_ids(); mids && bodyMesh->num_vertices() > 0) {
        skinMat = dynamic_cast<PrincipledBSDF*>(MaterialManager::getInstance().getMaterial(mids[0]));
    }

    // Never pass an empty 0x0 buffer to Texture (fixes crash when body has no strips, e.g. puma).
    if (stripTex.rgba.empty() || stripTex.width == 0u || stripTex.height == 0u) {
        stripTex.width = 16u;
        stripTex.height = 16u;
        stripTex.rgba.resize(16u * 16u * 4u);
        for (size_t p = 0; p < 16u * 16u; ++p) {
            stripTex.rgba[p * 4 + 0] = 72u;
            stripTex.rgba[p * 4 + 1] = 56u;
            stripTex.rgba[p * 4 + 2] = 44u;
            stripTex.rgba[p * 4 + 3] = 255u;
        }
    }

    auto stripMat = skinMat
        ? std::make_shared<PrincipledBSDF>(*skinMat)
        : std::make_shared<PrincipledBSDF>();
    stripMat->albedoProperty.color = Vec3(1.0f);
    stripMat->albedoProperty.texture = std::make_shared<Texture>(
        int(stripTex.width), int(stripTex.height), 4, stripTex.rgba, TextureType::Albedo,
        "generated_tex_" + request.character + "_FurStrips" + seqSuffix + ".png");
    stripMat->normalProperty.texture = nullptr;
    stripMat->coverage.alphaCutout = true;
    stripMat->opacityProperty.texture = stripMat->albedoProperty.texture;
    stripMat->roughnessProperty.intensity = skinMat ? skinMat->roughnessProperty.intensity : 0.75f;
    stripMat->metallicProperty.intensity = 0.0f;
    stripMat->translucent = 0.0f;
    std::string stripMatName = request.character + "_FurStripsMat" + seqSuffix;
    const uint16_t stripMatId = MaterialManager::getInstance().addUniqueMaterial(stripMatName, stripMat);
    if (stripMatId == MaterialManager::INVALID_MATERIAL_ID) {
        return Result::fail("the material table is full");
    }

    auto skinAlbedo = std::make_shared<Texture>(
        int(skin.width), int(skin.height), 4, skin.albedoRgba, TextureType::Albedo,
        "generated_tex_" + request.character + "_FurSkin_albedo" + seqSuffix + ".png");
    auto skinNormal = std::make_shared<Texture>(
        int(skin.width), int(skin.height), 4, skin.normalRgba, TextureType::Normal,
        "generated_tex_" + request.character + "_FurSkin_normal" + seqSuffix + ".png");

    const std::string lod0Name = request.character + "_FurStrips_LOD0";
    const std::string lod1Name = request.character + "_FurStrips_LOD1";
    std::vector<std::shared_ptr<TriangleMesh>> replacedStripMeshes;
    if (auto existing0 = findMeshByName(*g_ctx, lod0Name)) replacedStripMeshes.push_back(existing0);
    if (auto existing1 = findMeshByName(*g_ctx, lod1Name)) replacedStripMeshes.push_back(existing1);

    std::vector<std::shared_ptr<TriangleMesh>> stripMeshes;
    if (!lod0Strips.indices.empty()) {
        stripMeshes.push_back(buildStripTriangleMesh(
            lod0Name, bodyMesh, lod0Strips, stripMatId, g_ctx->renderer.finalBoneMatrices));
    }
    if (request.lods && !lod1Strips.indices.empty()) {
        auto lod1Mesh = buildStripTriangleMesh(
            lod1Name, bodyMesh, lod1Strips, stripMatId, g_ctx->renderer.finalBoneMatrices);
        // Never render LOD0 and LOD1 simultaneously by default.
        lod1Mesh->visible = false;
        stripMeshes.push_back(std::move(lod1Mesh));
    }

    // Locate any existing body groom and mane groom for this character's _Body mesh.
    std::string bodyGroom, maneGroom;
    const auto& hairSys = g_ctx->renderer.getHairSystem();
    for (const auto& gname : hairSys.getGroomNames()) {
        const auto* g = hairSys.getGroom(gname);
        if (!g || g->boundMeshName != bodyMesh->nodeName) continue;
        if (gname.size() > 5 && gname.compare(gname.size() - 5, 5, "_mane") == 0) {
            if (maneGroom.empty()) maneGroom = gname;
        } else if (bodyGroom.empty()) {
            bodyGroom = gname;
        }
    }

    if (request.quality == "cinematic_light" && bodyGroom.empty()) {
        return Result::fail("body groom required for cinematic_light; run hair.create first");
    }

    // In light mode, if the species has a mane definition and no mane groom exists yet,
    // prepare it and record inside runAtomic so failure or single undo cleans it up.
    std::optional<Hair::HairGroom> autoCreatedMane;
    unsigned autoManeBounces=0;
    if (request.quality == "light" && maneGroom.empty()) {
        std::vector<std::shared_ptr<Triangle>> bodyTris;
        bodyTris.reserve(bodyMesh->num_triangles());
        for (size_t i = 0; i < bodyMesh->num_triangles(); ++i) {
            bodyTris.push_back(std::make_shared<Triangle>(bodyMesh, static_cast<uint32_t>(i)));
        }
        Hair::HairGenerationParams maneBaseParams;
        maneBaseParams.guideCount = 200;
        maneBaseParams.useMeshMap = true;
        std::vector<Hair::HairGroom> createdMane;
        Hair::maybeCreateBodyManeGroom(*g_ctx, bodyMesh->nodeName, request.character + "_Fur",
                                       maneBaseParams, bodyTris, &createdMane, false);
        if (!createdMane.empty()) {
            autoCreatedMane = std::move(createdMane.front());
            maneGroom = autoCreatedMane->name;
            autoManeBounces=Hair::CinematicLighting::get(g_ctx->renderer.getHairSystem(),maneGroom);
            // Remove until executed atomically inside runAtomic below.
            g_ctx->renderer.getHairSystem().removeGroom(maneGroom);
        }
    }

    const size_t steps = 1u
        + (autoCreatedMane.has_value() ? 1u : 0u)
        + (!maneGroom.empty() ? 1u : 0u)
        + (request.quality == "cinematic_light" && !bodyGroom.empty() ? 1u : 0u);

    nlohmann::json cardsReport = nlohmann::json::object();
    nlohmann::json maneReport = nlohmann::json::object();
    Result status = Result::success();
    const bool ok = g_history->runAtomic(*g_ctx, steps, [&] {
        if (autoCreatedMane.has_value()) {
            g_history->executeAndRecord(*g_ctx, std::make_unique<AutoManeGroomCommand>(*autoCreatedMane,autoManeBounces));
        }
        g_history->executeAndRecord(
            *g_ctx,
            std::make_unique<BakeGameFurCommand>(
                bodyMesh, skin.unwrappedGeometry, skinMat, skinAlbedo, skinNormal,
                Vec3(1.0f), 0.85f, stripMeshes, replacedStripMeshes,
                "Bake game fur " + request.character));

        // Mane/tail always bake cards in both light and cinematic_light.
        if (!maneGroom.empty()) {
            HairCardsRequest mr;
            mr.groom = maneGroom;
            mr.lods = request.lods;
            mr.hide_groom = request.hide_groom;
            status = bakeHairCards(mr, maneReport);
            if (!status.ok) return false;
        }
        // Body cards are only added in cinematic_light quality.
        if (request.quality == "cinematic_light" && !bodyGroom.empty()) {
            HairCardsRequest cr;
            cr.groom = bodyGroom;
            cr.lods = request.lods;
            cr.hide_groom = request.hide_groom;
            status = bakeHairCards(cr, cardsReport);
            if (!status.ok) return false;
        }
        return true;
    });
    if (!ok) return status.ok ? Result::fail("bake_game_fur_failed") : status;

    nlohmann::json usedTexJson = nlohmann::json::array();
    for (const auto& t : skin.texturesUsed) usedTexJson.push_back(t);
    for (const auto& t : stripTex.texturesUsed) {
        if (std::find(skin.texturesUsed.begin(), skin.texturesUsed.end(), t) == skin.texturesUsed.end()) {
            usedTexJson.push_back(t);
        }
    }

    out = {
        {"character", request.character},
        {"quality", request.quality},
        {"resolution", request.resolution},
        {"vertex_splits", skin.vertexSplits},
        {"textures_used", std::move(usedTexJson)},
        {"strips_lod0", {{"object", lod0Name}, {"strips", lod0Strips.stripCount},
                         {"whiskers", lod0Strips.whiskerCount},
                         {"triangles", lod0Strips.indices.size() / 3}}},
        {"strips_lod1", {{"object", request.lods && !lod1Strips.indices.empty() ? lod1Name : std::string()},
                         {"strips", lod1Strips.stripCount},
                         {"triangles", lod1Strips.indices.size() / 3}}},
        {"strips_lod2", {{"triangles", 0}}},
        {"milliseconds", std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count()},
    };
    if (!maneReport.empty()) out["mane_cards"] = std::move(maneReport);
    if (!cardsReport.empty()) out["body_cards"] = std::move(cardsReport);
    return Result::success();
}

} // namespace rtapi
