#include "Api/RtApiHairCards.h"

#include "GeometryNodesV2.h"
#include "Hair/HairCards.h"
#include "Hair/HairSystem.h"
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "ProjectManager.h"
#include "Renderer.h"
#include "RtApiInternal.h"
#include "SceneCommand.h"
#include "SceneHistory.h"
#include "Texture.h"
#include "Transform.h"
#include "Triangle.h"
#include "TriangleMesh.h"
#include "globals.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>

namespace rtapi {
namespace {
struct Frame { Vec3 root, tangent, side, normal; };

Frame frameOf(const Vec3& root, const Vec3& edge, const Vec3& normal) {
    const Vec3 n = normal.normalize(), side = Vec3::cross(n, edge.normalize()).normalize();
    return {root, Vec3::cross(side, n).normalize(), side, n};
}

// Cards are stored in the scalp's bind pose, or skinning would move them twice. The strands are
// either still at rest or already follow the pose: the engine refreshes them only on some paths.
struct Carrier {
    Frame bind, rest, posed;
    float restShrink = 1, posedShrink = 1; // bind metres per world metre
    std::vector<std::pair<int, float>> weights;

    float shrink(bool isPosed) const { return isPosed ? posedShrink : restShrink; }
    Vec3 toBind(const Vec3& offset, bool isPosed) const {
        const Frame& from = isPosed ? posed : rest;
        return bind.root + (bind.tangent * Vec3::dot(offset, from.tangent) + bind.side * Vec3::dot(offset, from.side) +
                            bind.normal * Vec3::dot(offset, from.normal)) * shrink(isPosed);
    }
};

// Same frame as HairSystem::updateSkinnedGroom.
Carrier carrierOf(const Triangle& tri, const Hair::HairStrand& guide, const Matrix4x4& initial,
                  const std::vector<Matrix4x4>& bones) {
    const float u = guide.barycentricUV.u, v = guide.barycentricUV.v;
    const float bary[3] = {1 - u - v, u, v};
    Vec3 p(0.f, 0.f, 0.f), n(0.f, 0.f, 0.f);
    std::map<int, float> sum;
    for (int i = 0; i < 3; ++i) {
        p = p + tri.getOriginalVertexPosition(i) * bary[i];
        n = n + tri.getOriginalVertexNormal(i) * bary[i];
        for (const auto& [bone, weight] : tri.getSkinBoneWeights(i)) {
            if (bone >= 0 && weight * bary[i] > 1e-6f) sum[bone] += weight * bary[i];
        }
    }
    const Vec3 edge = tri.getOriginalVertexPosition(1) - tri.getOriginalVertexPosition(0);
    Carrier c;
    c.bind = frameOf(p, edge, n);
    Matrix4x4 skin = Matrix4x4::zero();
    bool moved = false;
    for (const auto& [bone, weight] : sum) {
        if (bone >= int(bones.size())) continue;
        for (int r = 0; r < 4; ++r)
            for (int k = 0; k < 4; ++k) skin.m[r][k] += bones[bone].m[r][k] * weight;
        moved = true;
    }
    const Matrix4x4 world = moved ? tri.getTransformMatrix() * skin : tri.getTransformMatrix();
    const Vec3 worldEdge = world.transform_vector(edge);
    c.posed = frameOf(world.transform_point(p), worldEdge, world.inverse().transpose().transform_vector(n));
    c.posedShrink = worldEdge.length() > 1e-12f ? edge.length() / worldEdge.length() : 1.f;
    const Vec3 restEdge = initial.transform_vector(edge);
    c.rest = frameOf(guide.baseRootPos, restEdge, initial.inverse().transpose().transform_vector(n));
    c.restShrink = restEdge.length() > 1e-12f ? edge.length() / restEdge.length() : 1.f;

    std::vector<std::pair<float, int>> order;
    for (const auto& [bone, weight] : sum) order.push_back({-weight, bone});
    std::sort(order.begin(), order.end());
    if (order.size() > 4) order.resize(4);
    float kept = 0;
    for (const auto& [weight, bone] : order) kept -= weight;
    for (const auto& [weight, bone] : order) c.weights.push_back({bone, -weight / kept});
    return c;
}

// The groom's display colour, as in Renderer::uploadHairToGPU.
Vec3 hairColour(const Hair::HairMaterialParams& m) {
    using Mode = Hair::HairMaterialParams::ColorMode;
    const auto through = [](float a) { return std::exp(-a * 0.5f); };
    if (m.colorMode == Mode::MELANIN) {
        const float eu = m.melanin * (1 - m.melaninRedness), ph = m.melanin * m.melaninRedness;
        return Vec3(through(eu * 0.506f + ph * 0.343f), through(eu * 0.841f + ph * 0.733f), through(eu * 1.653f + ph * 1.924f));
    }
    if (m.colorMode == Mode::ABSORPTION) {
        const Vec3& a = m.absorptionCoefficient;
        return Vec3(through(a.x), through(a.y), through(a.z));
    }
    return m.color;
}

Vec3 srgb(const Vec3& linear, float gain) {
    const auto one = [gain](float v) {
        v = std::clamp(v * gain, 0.f, 1.f);
        return v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1 / 2.4f) - 0.055f;
    };
    return Vec3(one(linear.x), one(linear.y), one(linear.z));
}

uint16_t cardMaterial(const Hair::CardMesh& cards, float roughness, std::string& name) {
    uint64_t hash = 14695981039346656037ull;
    for (const auto byte : cards.rgba) hash = (hash ^ byte) * 1099511628211ull;
    name = "HairCards_" + std::to_string(hash);
    auto material = std::make_shared<PrincipledBSDF>();
    material->albedoProperty.color = Vec3(1.0f);
    material->albedoProperty.texture = std::make_shared<Texture>(
        int(cards.imageWidth), int(cards.imageHeight), 4, cards.rgba, TextureType::Albedo,
        "generated_tex_" + name + "_base.png");
    material->coverage.alphaCutout = true;
    material->opacityProperty.texture = material->albedoProperty.texture;
    material->roughnessProperty.intensity = std::clamp(roughness, 0.75f, 1.f);
    material->metallicProperty.intensity = 0.0f;
    material->translucent = 0.15f;
    const auto id = MaterialManager::getInstance().addUniqueMaterial(name, material);
    if (id != MaterialManager::INVALID_MATERIAL_ID) {
        name = MaterialManager::getInstance().getMaterialName(id);
        g_materials_dirty = true;
    }
    return id;
}

bool nameTaken(const std::string& name) {
    if (g_ctx->scene.isEditorPendingDeleteObjectName(name)) return true;
    for (const auto& object : g_ctx->scene.world.objects) {
        if (const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object)) {
            if (mesh->nodeName == name) return true;
        } else if (const auto tri = std::dynamic_pointer_cast<Triangle>(object)) {
            if (tri->getNodeName() == name) return true;
        }
    }
    return false;
}

// Adds the cards and hides the strands they replace; undo brings the strands back.
class BakeHairCardsCommand final : public SceneCommand {
  public:
    BakeHairCardsCommand(std::vector<std::shared_ptr<TriangleMesh>> meshes, std::string groom, bool hide)
        : groom_(std::move(groom)), hide_(hide) {
        adds_.reserve(meshes.size());
        for (auto& m : meshes) adds_.emplace_back(std::move(m));
    }
    void execute(UIContext& ctx) override {
        for (auto& a : adds_) a.execute(ctx);
        show(ctx, false);
    }
    void undo(UIContext& ctx) override {
        for (auto it = adds_.rbegin(); it != adds_.rend(); ++it) it->undo(ctx);
        show(ctx, true);
    }
    Type getType() const override { return Type::Heavy; }
    std::string getDescription() const override { return "Bake hair cards from " + groom_; }

  private:
    void show(UIContext& ctx, bool visible) const {
        auto* groom = ctx.renderer.getHairSystem().getGroom(groom_);
        if (!hide_ || !groom || groom->isVisible == visible) return;
        groom->isVisible = visible;
        ctx.renderer.getHairSystem().buildBVH(!ctx.renderer.hideInterpolatedHair);
        ctx.renderer.uploadHairToGPU();
        ctx.renderer.resetCPUAccumulation();
    }
    std::vector<AddObjectCommand> adds_;
    std::string groom_;
    bool hide_;
};
} // namespace

Result bakeHairCards(const HairCardsRequest& request, nlohmann::json& out) {
    out = nlohmann::json::object();
    if (!g_ctx || !g_history) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    const auto* groom = g_ctx->renderer.getHairSystem().getGroom(request.groom);
    if (!groom) return Result::fail("hair groom not found: " + request.groom);
    if (request.cards < 1 || request.segments < 1 || request.tiles < 1 || request.tile_width < 1)
        return Result::fail("cards, segments, tiles and tile_width must be positive");
    const auto start = std::chrono::steady_clock::now();

    const auto scalps = groom->bound.lockMeshes();
    std::vector<Carrier> carriers;
    std::vector<uint32_t> bound; // guide of each carrier
    std::vector<Hair::CardStrand> strands;
    std::shared_ptr<TriangleMesh> scalp;
    double fromRest = 0, fromPosed = 0;
    size_t segments = 0, unbound = 0;
    const uint32_t seed = 54321u + static_cast<uint32_t>(request.groom.length());
    for (uint32_t g = 0; g < groom->guides.size(); ++g) {
        const auto& guide = groom->guides[g];
        Triangle scratch;
        const Triangle* tri = guide.points.size() >= 2 ? groom->bound.resolve(scalps, guide.triangleIndex, scratch) : nullptr;
        if (!tri) {
            ++unbound;
            continue;
        }
        if (!scalp) scalp = tri->parentMesh;
        carriers.push_back(carrierOf(*tri, guide, groom->initialMeshTransform, g_ctx->renderer.finalBoneMatrices));
        bound.push_back(g);
        const Vec3 root = groom->transform.transform_point(guide.points.front().position);
        fromRest += (root - carriers.back().rest.root).length();
        fromPosed += (root - carriers.back().posed.root).length();
    }
    // One answer for the whole groom: its strands are always moved together.
    const bool posed = fromPosed <= fromRest;
    for (uint32_t owner = 0; owner < carriers.size(); ++owner) {
        const uint32_t g = bound[owner];
        const auto& guide = groom->guides[g];
        const Carrier& carrier = carriers[owner];
        const Vec3 root = groom->transform.transform_point(guide.points.front().position);
        const auto add = [&](const Hair::HairStrand& strand, uint32_t childIdx) {
            if (groom->params.useMeshMap && strand.points.size() >= 2) {
                const float len = (groom->transform.transform_point(strand.points.back().position) - root).length();
                if (len < 0.012f) return;
                if (len < 0.020f) {
                    const float keepProb = (len - 0.012f) / 0.008f;
                    uint32_t h = g * 2654435761u ^ childIdx * 2246822519u ^ 0x9E3779B9u;
                    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13;
                    const float r = float(h & 0xFFFFFFu) / 16777216.0f;
                    if (r > keepProb) return;
                }
            }
            Hair::CardStrand s;
            s.owner = owner;
            s.normal = carrier.bind.normal;
            s.rootRadius = strand.points.front().radius * carrier.shrink(posed);
            s.tipRadius = strand.points.back().radius * carrier.shrink(posed);
            s.coatColour = strand.coatColor;
            s.hasCoatColour = strand.hasCoatColor;
            for (const auto& point : strand.points)
                s.points.push_back(carrier.toBind(groom->transform.transform_point(point.position) - root, posed));
            segments += strand.points.size() - 1;
            strands.push_back(std::move(s));
        };
        add(guide, 0u);
        for (uint32_t c = 0; c < groom->params.interpolatedPerGuide; ++c) {
            Hair::HairStrand child;
            Hair::generateChildStrand(child, guide, g, c, groom->params, seed);
            add(child, c + 1u);
        }
    }
    if (strands.empty()) {
        for (uint32_t owner = 0; owner < carriers.size(); ++owner) {
            const auto& guide = groom->guides[bound[owner]];
            const Carrier& carrier = carriers[owner];
            const Vec3 root = groom->transform.transform_point(guide.points.front().position);
            Hair::CardStrand s;
            s.owner = owner;
            s.normal = carrier.bind.normal;
            s.rootRadius = guide.points.front().radius * carrier.shrink(posed);
            s.tipRadius = guide.points.back().radius * carrier.shrink(posed);
            s.coatColour = guide.coatColor;
            s.hasCoatColour = guide.hasCoatColor;
            for (const auto& point : guide.points)
                s.points.push_back(carrier.toBind(groom->transform.transform_point(point.position) - root, posed));
            segments += guide.points.size() - 1;
            strands.push_back(std::move(s));
        }
    }
    if (!scalp || !scalp->geometry) return Result::fail("hair groom has no live scalp mesh: " + request.groom);

    std::vector<int> lodCounts = request.lod_cards;
    // Game budget with the undercoat layer: about 80k / 24k / 6k triangles.
    const bool isManeGroom = request.groom.size() > 5 &&
        request.groom.compare(request.groom.size() - 5, 5, "_mane") == 0;
    const bool budgetLods = lodCounts.empty() && request.lods;
    if (budgetLods) {
        lodCounts = isManeGroom ? std::vector<int>{1300, 500, 250}
                                : std::vector<int>{8800, 3000, 1500};
    }
    if (lodCounts.empty()) lodCounts = {isManeGroom ? std::min(request.cards, 1300) : request.cards};
    for (int c : lodCounts) {
        if (c < 1 || c > 20000) return Result::fail("cards: 1..20000");
    }

    // The scalp's name in front keeps the cards with its character.
    std::string baseName = request.object;
    if (baseName.empty()) {
        const std::string stem = scalp->nodeName + "_HairCards";
        baseName = stem;
        for (int i = 2; nameTaken(baseName); ++i) baseName = stem + "_" + std::to_string(i);
    } else if (nameTaken(baseName)) {
        return Result::fail("object: \"" + baseName + "\" already exists; choose another name or leave it empty");
    }

    Hair::CardSettings settings;
    settings.segments = uint32_t(request.segments);
    settings.tiles = uint32_t(request.tiles);
    settings.tileWidth = uint32_t(request.tile_width);
    settings.widthScale = request.width_scale;
    settings.variation = request.variation;
    settings.undercoatLayer = request.undercoat || groom->params.useMeshMap;
    if (isManeGroom) {
        for (const char* cand : {"RayTrophiStudio/assets/characters/textures/strip_long.png",
                                 "assets/characters/textures/strip_long.png"}) {
            std::error_code ec;
            if (std::filesystem::exists(cand, ec)) {
                settings.stripSheetPath = cand;
                break;
            }
        }
        if (settings.stripSheetPath.empty()) {
            SCENE_LOG_WARN("[HairCards] strip_long.png not found for mane/tail groom '" + request.groom + "'");
        }
    }
    const Vec3 colour = hairColour(groom->material);
    settings.rootColour = srgb(colour, 0.5f);
    settings.tipColour = srgb(colour, 1.1f);

    const bool skinned = scalp->hasSkinWeights();
    const bool multiLod = lodCounts.size() > 1;
    std::vector<std::shared_ptr<TriangleMesh>> builtMeshes;
    nlohmann::json lodEntries = nlohmann::json::array();
    std::string materialName;
    uint16_t material = MaterialManager::INVALID_MATERIAL_ID;
    Hair::CardMesh firstCards;

    for (size_t li = 0; li < lodCounts.size(); ++li) {
        settings.cards = uint32_t(lodCounts[li]);
        if (budgetLods) {
            const uint32_t segBudget = li == 0 ? 3u : (li == 1 ? 2u : 1u);
            settings.segments = std::min<uint32_t>(uint32_t(request.segments), segBudget);
        }
        if (budgetLods) settings.segments = uint32_t((std::min)(request.segments, 3 - int(li)));
        Hair::CardMesh cards;
        std::string error;
        if (!Hair::buildHairCards(strands, settings, cards, error)) return Result::fail(error);
        if (li == 0) {
            material = cardMaterial(cards, groom->material.roughness, materialName);
            if (material == MaterialManager::INVALID_MATERIAL_ID) return Result::fail("the material table is full");
            firstCards = cards;
            settings.palette = firstCards.palette;
        }
        std::string objName = multiLod ? (baseName + "_LOD" + std::to_string(li)) : baseName;
        if (multiLod && nameTaken(objName)) {
            return Result::fail("object: \"" + objName + "\" already exists; choose another name");
        }
        auto mesh = std::make_shared<TriangleMesh>();
        mesh->nodeName = objName;
        if (multiLod && li > 0) {
            // Only LOD0 is visible by default; LOD1/LOD2 stay hidden like FurStrips.
            mesh->visible = false;
        }
        mesh->transform = std::make_shared<Transform>();
        if (scalp->transform) mesh->transform->setBase(scalp->transform->getFinal());
        auto& geometry = *mesh->geometry;
        geometry.resize_vertices(cards.positions.size());
        for (const char* attribute : {"P", "P_orig", "N", "N_orig"}) geometry.add_attribute<Vec3>(attribute);
        geometry.add_attribute<Vec2>("uv");
        geometry.add_attribute<uint16_t>("materialID");
        auto* p = geometry.get_attribute_data_mut<Vec3>("P");
        auto* p0 = geometry.get_attribute_data_mut<Vec3>("P_orig");
        auto* n = geometry.get_attribute_data_mut<Vec3>("N");
        auto* n0 = geometry.get_attribute_data_mut<Vec3>("N_orig");
        auto* uv = geometry.get_attribute_data_mut<Vec2>("uv");
        auto* ids = geometry.get_attribute_data_mut<uint16_t>("materialID");
        if (skinned) geometry.skin_weights.resize(cards.positions.size());
        for (size_t i = 0; i < cards.positions.size(); ++i) {
            p[i] = p0[i] = cards.positions[i];
            n[i] = n0[i] = cards.normals[i];
            uv[i] = Vec2(cards.uvs[i].u, 1.0f - cards.uvs[i].v); // image row 0 is v = 1
            ids[i] = material;
            if (skinned) geometry.skin_weights[i] = carriers[cards.owners[i]].weights;
        }
        geometry.indices.assign(cards.indices.begin(), cards.indices.end());
        GeometryNodesV2::rebakeFromOrig(*mesh);
        if (skinned && !g_ctx->renderer.finalBoneMatrices.empty()) mesh->applySkinning(g_ctx->renderer.finalBoneMatrices);
        builtMeshes.push_back(mesh);
        lodEntries.push_back({{"lod", int(li)}, {"object", objName}, {"cards", cards.cards},
                              {"triangles", cards.indices.size() / 3}, {"vertices", cards.positions.size()}});
    }

    auto command = std::make_unique<BakeHairCardsCommand>(builtMeshes, request.groom, request.hide_groom);
    command->execute(*g_ctx);
    g_history->record(std::move(command));
    ProjectManager::getInstance().markModified();

    const std::string primaryName = builtMeshes.front()->nodeName;
    out = {{"object", primaryName}, {"groom", request.groom}, {"scalp", scalp->nodeName}, {"material", materialName},
           {"cards", firstCards.cards}, {"triangles", firstCards.indices.size() / 3}, {"vertices", firstCards.positions.size()},
           {"strands", strands.size()}, {"strand_segments", segments}, {"skinned", skinned}, {"strands_posed", posed},
           {"undercoat", settings.undercoatLayer}, {"fur_map", !firstCards.palette.empty()},
           {"texture", {firstCards.imageWidth, firstCards.imageHeight}}, {"coverage", firstCards.coverage},
           {"milliseconds", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()}};
    if (multiLod) out["lods"] = std::move(lodEntries);
    nlohmann::json warnings = nlohmann::json::array();
    if (unbound) warnings.push_back(std::to_string(unbound) + " guides have no scalp triangle and were left out");
    if (!skinned) warnings.push_back("the scalp has no bone weights: parent the cards to it if it moves");
    if (firstCards.coverage < 0.3f) warnings.push_back("thin coverage: raise children_per_guide or strand radius");
    if (!warnings.empty()) out["warnings"] = std::move(warnings);
    return Result::success();
}
} // namespace rtapi
