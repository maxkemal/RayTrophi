#include "Api/RtApiRigBody.h"
#include "Api/RtApiCinematicAnatomy.h"
#include "Animation/CinematicAnatomy.h"
#include "Animation/BodyCage.h"
#include "Animation/ControlRig.h"
#include "Animation/RigPoseAuthoring.h"
#include "Animation/RigBinding.h"
#include "Animation/RigBodyMotion.h"
#include "Animation/RigTemplates.h"
#include "Api/RtApiCore.h"
#include "Api/RtApiInternal.h"
#include "Api/RtApiMaterial.h"
#include "Api/RtApiRigBinding.h"
#include "Api/RtApiRigEditing.h"
#include "Api/RtApiScene.h"
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "ProjectManager.h"
#include "Texture.h"
#include "SceneHistory.h"
#include "SceneSelection.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "scene_ui.h"
#include "stb_image.h"
#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <memory>
#include <unordered_map>
#include <utility>

namespace {
using json = nlohmann::json;

class AddBodyMeshes final : public SceneCommand {
  public:
    explicit AddBodyMeshes(std::vector<std::shared_ptr<TriangleMesh>> meshes) : meshes_(std::move(meshes)) {}
    void execute(UIContext& ctx) override {
        auto& objects = ctx.scene.world.objects;
        objects.insert(objects.end(), meshes_.begin(), meshes_.end());
        refresh(ctx);
    }
    void undo(UIContext& ctx) override {
        auto& objects = ctx.scene.world.objects;
        for (const auto& mesh : meshes_) {
            if (ctx.selection.hasSelection() && ctx.selection.selected.mesh_object == mesh)
                ctx.selection.clearSelection();
            objects.erase(std::remove(objects.begin(), objects.end(), mesh), objects.end());
        }
        refresh(ctx);
    }
    Type getType() const override { return Type::Heavy; }
    bool isHeavyGeometry() const override { return true; }
    size_t getTriangleCount() const override {
        size_t count = 0;
        for (const auto& mesh : meshes_) count += mesh->num_triangles();
        return count;
    }
    std::string getDescription() const override { return "Add character body"; }

  private:
    static void refresh(UIContext& ctx) {
        scheduleSceneMutationRebuilds(ctx, true);
        ui.mesh_cache_valid = false;
        ctx.start_render = true;
        ProjectManager::getInstance().markModified();
    }
    std::vector<std::shared_ptr<TriangleMesh>> meshes_;
};

uint8_t linearToSrgbByte(float v) {
    v = std::clamp(v, 0.0f, 1.0f);
    const float s = v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    return static_cast<uint8_t>(std::lround(std::clamp(s, 0.0f, 1.0f) * 255.0f));
}

void buildCoatPcaTexture(const std::vector<RigMotion::V3>& coatColors,
                         std::vector<Vec2>& outUvs,
                         std::vector<uint8_t>& outRgba) {
    const size_t n = coatColors.size();
    outUvs.assign(n, Vec2(0.5f, 0.5f));
    outRgba.assign(64u * 64u * 4u, 255u);
    if (n == 0) return;

    double mean[3] = {0.0, 0.0, 0.0};
    for (const auto& c : coatColors) {
        mean[0] += c.x;
        mean[1] += c.y;
        mean[2] += c.z;
    }
    mean[0] /= double(n);
    mean[1] /= double(n);
    mean[2] /= double(n);

    double cov[3][3] = {};
    for (const auto& c : coatColors) {
        const double d[3] = {c.x - mean[0], c.y - mean[1], c.z - mean[2]};
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k) cov[r][k] += d[r] * d[k];
    }
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k) cov[r][k] /= double(n);

    // 3x3 Jacobi eigensolver for the top 2 principal colour axes.
    double vecs[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sweep = 0; sweep < 20; ++sweep) {
        for (int p = 0; p < 2; ++p) {
            for (int q = p + 1; q < 3; ++q) {
                const double apq = cov[p][q];
                if (std::abs(apq) < 1e-14) continue;
                const double tau = (cov[q][q] - cov[p][p]) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                const double app = cov[p][p], aqq = cov[q][q];
                cov[p][p] = app - t * apq;
                cov[q][q] = aqq + t * apq;
                cov[p][q] = cov[q][p] = 0.0;
                for (int r = 0; r < 3; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = cov[r][p], arq = cov[r][q];
                    cov[r][p] = cov[p][r] = c * arp - s * arq;
                    cov[r][q] = cov[q][r] = s * arp + c * arq;
                }
                for (int r = 0; r < 3; ++r) {
                    const double vrp = vecs[r][p], vrq = vecs[r][q];
                    vecs[r][p] = c * vrp - s * vrq;
                    vecs[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }

    int order[3] = {0, 1, 2};
    std::sort(order, order + 3, [&](int a, int b) { return cov[a][a] > cov[b][b]; });
    double axis[2][3];
    for (int a = 0; a < 2; ++a) {
        int col = order[a];
        int maxIdx = 0;
        for (int r = 1; r < 3; ++r)
            if (std::abs(vecs[r][col]) > std::abs(vecs[maxIdx][col])) maxIdx = r;
        const double sign = vecs[maxIdx][col] < 0.0 ? -1.0 : 1.0;
        for (int r = 0; r < 3; ++r) axis[a][r] = vecs[r][col] * sign;
    }

    double minP[2] = {1e18, 1e18}, maxP[2] = {-1e18, -1e18};
    std::vector<double> p0(n), p1(n);
    for (size_t i = 0; i < n; ++i) {
        const double d[3] = {coatColors[i].x - mean[0], coatColors[i].y - mean[1], coatColors[i].z - mean[2]};
        p0[i] = d[0] * axis[0][0] + d[1] * axis[0][1] + d[2] * axis[0][2];
        p1[i] = d[0] * axis[1][0] + d[1] * axis[1][1] + d[2] * axis[1][2];
        minP[0] = (std::min)(minP[0], p0[i]);
        maxP[0] = (std::max)(maxP[0], p0[i]);
        minP[1] = (std::min)(minP[1], p1[i]);
        maxP[1] = (std::max)(maxP[1], p1[i]);
    }

    const double span0 = maxP[0] - minP[0];
    const double span1 = maxP[1] - minP[1];
    for (size_t i = 0; i < n; ++i) {
        const float u = span0 > 1e-6
            ? float((0.5 + ((p0[i] - minP[0]) / span0) * 63.0) / 64.0)
            : 0.5f;
        const float v = span1 > 1e-6
            ? float((0.5 + ((p1[i] - minP[1]) / span1) * 63.0) / 64.0)
            : 0.5f;
        outUvs[i] = Vec2(u, 1.0f - v);
    }

    for (uint32_t y = 0; y < 64u; ++y) {
        const double fy = double(y) / 63.0;
        const double py = span1 > 1e-6 ? (minP[1] + fy * span1) : 0.0;
        for (uint32_t x = 0; x < 64u; ++x) {
            const double fx = double(x) / 63.0;
            const double px = span0 > 1e-6 ? (minP[0] + fx * span0) : 0.0;
            const size_t idx = (size_t(y) * 64u + x) * 4u;
            for (int c = 0; c < 3; ++c) {
                const float lin = float(mean[c] + px * axis[0][c] + py * axis[1][c]);
                outRgba[idx + c] = linearToSrgbByte(lin);
            }
            outRgba[idx + 3] = 255u;
        }
    }
}

void buildEyeIrisUvs(const json& eyeDoc, const std::vector<Vec3>& points, std::vector<Vec2>& outUvs) {
    outUvs.assign(points.size(), Vec2(0.02f, 0.02f));
    if (!eyeDoc.contains("center") || !eyeDoc["center"].is_array() || eyeDoc["center"].size() < 3) return;
    const Vec3 baseCenter(eyeDoc["center"][0].get<float>(),
                          eyeDoc["center"][1].get<float>(),
                          eyeDoc["center"][2].get<float>());
    const float radius = (std::max)(1e-4f, eyeDoc.value("radius", 0.012f));
    const float forward = eyeDoc.value("forward", 0.15f);
    const float irisSpan = 0.62f;

    for (size_t i = 0; i < points.size(); ++i) {
        const float flip = (points[i].x >= 0.0f) ? 1.0f : -1.0f;
        const Vec3 center(baseCenter.x * flip, baseCenter.y, baseCenter.z);
        Vec3 look(flip, 0.10f, forward);
        look = look.normalize();
        Vec3 up = Vec3(0.0f, 1.0f, 0.0f) - look * look.y;
        const float upLen = up.length();
        up = upLen > 1e-6f ? (up / upLen) : Vec3(0.0f, 1.0f, 0.0f);
        const Vec3 across = Vec3::cross(up, look).normalize();

        const Vec3 d = (points[i] - center) / radius;
        if (Vec3::dot(d, look) <= 0.0f) {
            outUvs[i] = Vec2(0.02f, 0.02f);
            continue;
        }
        const float uProj = Vec3::dot(d, across);
        const float vProj = Vec3::dot(d, up);
        const float u = std::clamp(0.5f + (uProj / irisSpan) * 0.48f, 0.01f, 0.99f);
        const float vImg = std::clamp(0.5f - (vProj / irisSpan) * 0.48f, 0.01f, 0.99f);
        outUvs[i] = Vec2(u, 1.0f - vImg);
    }
}

std::shared_ptr<Texture> loadCharTexFile(const std::string& file, TextureType type,
                                         const std::string& texName, float rgbScale = 1.0f) {
    const std::string prefixes[2] = {"RayTrophiStudio/assets/characters/textures/",
                                     "assets/characters/textures/"};
    std::string chosenPath;
    for (const std::string& pfx : prefixes) {
        std::error_code ec;
        if (std::filesystem::exists(pfx + file, ec)) {
            chosenPath = pfx + file;
            break;
        }
    }
    if (chosenPath.empty()) return nullptr;
    int w = 0, h = 0, ch = 0;
    uint8_t* raw = stbi_load(chosenPath.c_str(), &w, &h, &ch, 4);
    if (!raw || w <= 0 || h <= 0) {
        if (raw) stbi_image_free(raw);
        return nullptr;
    }
    std::vector<uint8_t> rgba(raw, raw + size_t(w) * size_t(h) * 4u);
    stbi_image_free(raw);
    if (rgbScale < 0.999f) {
        for (size_t i = 0; i < rgba.size(); i += 4u) {
            for (int c = 0; c < 3; ++c) {
                rgba[i + c] = static_cast<uint8_t>(std::clamp(rgba[i + c] * rgbScale, 0.0f, 255.0f));
            }
        }
    }
    return std::make_shared<Texture>(w, h, 4, std::move(rgba), type, texName);
}

std::shared_ptr<Texture> loadNamedIrisTexture(const std::string& irisName, const std::string& character) {
    if (irisName.empty()) {
        SCENE_LOG_WARN("[RigBody] Missing eye.iris in body definition for '" + character + "'");
        return nullptr;
    }
    const bool darken = (irisName == "wolf_dark");
    const std::string file = darken ? "iris_wolf.png" : ("iris_" + irisName + ".png");
    auto tex = loadCharTexFile(file, TextureType::Albedo,
                               "generated_tex_" + character + "_Iris_" + irisName + ".png",
                               darken ? 0.25f : 1.0f);
    if (!tex) {
        SCENE_LOG_WARN("[RigBody] Iris texture not found: " + file);
    }
    return tex;
}

std::shared_ptr<TriangleMesh> toMesh(const RigBody::Part& part, const std::string& name, double scale,
                                     uint16_t material, std::vector<uint8_t>* skinRgbaOut = nullptr,
                                     const std::vector<Vec2>* overrideUvs = nullptr) {
    auto mesh = std::make_shared<TriangleMesh>();
    mesh->nodeName = name;
    mesh->transform = std::make_shared<Transform>();
    auto& geometry = *mesh->geometry;
    for (const char* key : {"P", "P_orig", "N", "N_orig"}) geometry.add_attribute<Vec3>(key);
    geometry.add_attribute<Vec2>("uv");
    geometry.add_attribute<uint16_t>("materialID");
    geometry.resize_vertices(part.points.size());
    auto* p = geometry.get_attribute_data_mut<Vec3>("P");
    auto* p0 = geometry.get_attribute_data_mut<Vec3>("P_orig");
    auto* n = geometry.get_attribute_data_mut<Vec3>("N");
    auto* n0 = geometry.get_attribute_data_mut<Vec3>("N_orig");
    auto* uv = geometry.get_attribute_data_mut<Vec2>("uv");
    auto* ids = geometry.get_attribute_data_mut<uint16_t>("materialID");
    std::vector<Vec2> coatUvs;
    if (skinRgbaOut && part.coatColor.size() == part.points.size() && !part.coatColor.empty()) {
        buildCoatPcaTexture(part.coatColor, coatUvs, *skinRgbaOut);
    }
    for (size_t i = 0; i < part.points.size(); ++i) {
        const auto& a = part.points[i];
        const auto& b = part.normals[i];
        p[i] = p0[i] = Vec3(float(a.x * scale), float(a.y * scale), float(a.z * scale));
        n[i] = n0[i] = Vec3(float(b.x), float(b.y), float(b.z));
        if (overrideUvs && overrideUvs->size() == part.points.size()) {
            uv[i] = (*overrideUvs)[i];
        } else if (part.uvs.size() == part.points.size()) {
            uv[i] = Vec2(float(part.uvs[i].first), float(part.uvs[i].second));
        } else {
            uv[i] = coatUvs.size() == part.points.size() ? coatUvs[i] : Vec2(0, 0);
        }
        ids[i] = material;
    }
    // Fur map in the bind pose, read by the hair system: metres, unit vector along the skin, linear colour.
    if (part.furLength.size() == part.points.size()) {
        geometry.add_attribute<float>("fur_length");
        geometry.add_attribute<Vec3>("fur_dir");
        geometry.add_attribute<Vec3>("coat_color");
        auto* length = geometry.get_attribute_data_mut<float>("fur_length");
        auto* direction = geometry.get_attribute_data_mut<Vec3>("fur_dir");
        auto* color = geometry.get_attribute_data_mut<Vec3>("coat_color");
        for (size_t i = 0; i < part.points.size(); ++i) {
            const auto& d = part.furDirection[i];
            const auto& c = part.coatColor[i];
            length[i] = float(part.furLength[i] * scale);
            direction[i] = Vec3(float(d.x), float(d.y), float(d.z));
            color[i] = Vec3(float(c.x), float(c.y), float(c.z));
        }
    }
    geometry.indices.assign(part.triangles.begin(), part.triangles.end());
    return mesh;
}
} // namespace

namespace rtapi {
Result listRigBodies(json& output) {
    output = json::array();
    for (const auto& body : RigBody::definitions()) {
        const auto id = body["id"].get<std::string>(), rig = body["rig"].get<std::string>();
        float height = 0;
        for (const auto& info : RigAuthoring::rigTemplateCatalogue())
            if (info.id == rig) height = info.default_height;
        const bool named = body.contains("label") && body["label"].is_string();
        output.push_back({{"body", id}, {"label", named ? body["label"] : json(id)}, {"template_id", rig},
                          {"default_height", height}, {"rig_found", height > 0}});
    }
    return Result::success();
}

Result createRigBody(const std::string& character, const std::string& id, float height, json& report) {
    report = nullptr;
    if (!g_ctx) return Result::fail("api_not_bound");
    if (renderJobActive()) return Result::fail("scene_locked");
    if (!g_history) return Result::fail("history_not_bound");
    if (!std::isfinite(height) || height < 0) return Result::fail("invalid_rig_height");
    try {
        const json* body = nullptr;
        for (const auto& doc : RigBody::definitions())
            if (doc["id"] == id) body = &doc;
        if (!body) return Result::fail("unknown_body");
        const auto templateId = (*body)["rig"].get<std::string>();
        RigMotion::Rig rig;
        std::string error = "body_rig_not_found";
        bool found = false;
        for (const auto& doc : RigAuthoring::characterRigDefinitions())
            if (doc["id"] == templateId) found = RigMotion::readRig(doc, rig, error);
        if (!found) return Result::fail(error);
        double top = 0;
        for (const auto& joint : rig.rest) top = (std::max)(top, joint.y);
        const float size = height > 0 ? height : static_cast<float>(top);

        std::vector<RigBody::Part> parts;
        if (!RigBody::build(*body, rig, 2, parts, error)) return Result::fail(error);
        for (const auto& part : parts) {
            const auto name = character + "_" + part.name;
            if (objectExists(name) || g_ctx->scene.isEditorPendingDeleteObjectName(name))
                return Result::fail("mesh_name_conflict");
        }

        // Plain surfaces; a coat and textures come later, from the material system.
        struct Look { Vec3 color; float roughness; };
        std::unordered_map<std::string, Look> looks = {
            {"Body", {Vec3(.42f, .40f, .37f), .75f}}, {"Eyes", {Vec3(.32f, .17f, .035f), .08f}}, {"Claws", {Vec3(.03f, .026f, .024f), .35f}}, {"Pupils", {Vec3(.004f, .004f, .004f), .06f}},
            {"Mouth", {Vec3(.30f, .075f, .07f), .35f}}, {"Nose", {Vec3(.02f, .018f, .018f), .3f}},
            {"Teeth", {Vec3(.80f, .74f, .60f), .25f}}, {"Tongue", {Vec3(.55f, .17f, .17f), .4f}},
            {"Bill", {Vec3(.03f, .03f, .03f), .35f}}, {"Legs", {Vec3(.03f, .03f, .03f), .60f}},
            {"Feathers", {Vec3(1.0f, 1.0f, 1.0f), .65f}}};
        const bool isBird = (body->value("plan", std::string()) == "bird") || rig.isBird;
        if (isBird && body->contains("bird") && (*body)["bird"].contains("color")) {
            const auto& bc = (*body)["bird"]["color"];
            auto readCol = [&](const char* k, Vec3 def) {
                if (bc.contains(k) && bc[k].is_array() && bc[k].size() >= 3) {
                    return Vec3(bc[k][0].get<float>(), bc[k][1].get<float>(), bc[k][2].get<float>());
                }
                return def;
            };
            looks["Legs"].color = readCol("leg", looks["Legs"].color);
            looks["Claws"].color = readCol("bill", looks["Claws"].color);
            looks["Bill"].color = readCol("bill", looks["Bill"].color);
        }
        if (body->contains("colors")) {
            const auto& colors = (*body)["colors"];
            if (!colors.is_object()) return Result::fail("invalid_body_colors");
            for (const auto& [partName, val] : colors.items()) {
                if (!val.is_array() || val.size() != 3) return Result::fail("invalid_body_colors");
                Vec3 c;
                for (size_t i = 0; i < 3; ++i) {
                    if (!val[i].is_number()) return Result::fail("invalid_body_colors");
                    const float comp = val[i].get<float>();
                    if (!std::isfinite(comp) || comp < 0.0f || comp > 1.0f)
                        return Result::fail("invalid_body_colors");
                    if (i == 0) c.x = comp;
                    else if (i == 1) c.y = comp;
                    else c.z = comp;
                }
                auto it = looks.find(partName);
                if (it != looks.end()) it->second.color = c;
                else looks[partName] = {c, .5f};
            }
        }
        Result status = Result::success();
        const bool ok = g_history->runAtomic(*g_ctx, 3, [&] {
            status = createRig(character, templateId, size);
            if (!status.ok) return false;
            RigAuthoring::AuthoredSkin skin;
            std::vector<std::shared_ptr<TriangleMesh>> meshes;
            for (const auto& model : g_ctx->scene.importedModelContexts) {
                if (model.importName != character) continue;
                for (const auto& role : rig.names)
                    for (const auto& entry : model.rigAnatomy.roles)
                        if (entry.role == role) {
                            skin.bones.push_back(entry.bone);
                            break;
                        }
            }
            if (skin.bones.size() != rig.names.size()) {
                status = Result::fail("body_rig_roles_missing");
                return false;
            }
            bool hasTexturedIris = false;
            for (auto& part : parts) {
                if (part.name == "Pupils" && hasTexturedIris) {
                    // Do not emit the separate Pupils mesh at all when a textured iris is present.
                    continue;
                }
                std::string material;
                status = createMaterial("principled", character + " " + part.name, material);
                if (!status.ok) return false;
                const auto look = looks.find(part.name);
                if (look != looks.end()) {
                    const Vec3 baseColor = (part.name == "Body" && part.coatColor.size() == part.points.size())
                        ? Vec3(1.0f, 1.0f, 1.0f)
                        : look->second.color;
                    status = setMaterialParamByName(material, "base_color", baseColor);
                    if (status.ok) status = setMaterialParamByName(material, "roughness", look->second.roughness);
                    if (!status.ok) return false;
                }
                const auto name = character + "_" + part.name;
                const uint16_t matId = MaterialManager::getInstance().getMaterialID(material);
                std::vector<uint8_t> skinRgba;
                const bool wantSkinTex = (part.name == "Body" && part.coatColor.size() == part.points.size());
                std::vector<Vec2> eyeUvs;
                std::shared_ptr<Texture> eyeTex;
                if (part.name == "Eyes" && body->contains("eye")) {
                    const std::string irisName = (*body)["eye"].value("iris", std::string());
                    eyeTex = loadNamedIrisTexture(irisName, character);
                    if (eyeTex) {
                        hasTexturedIris = true;
                        if (part.uvs.size() != part.points.size()) {
                            std::vector<Vec3> eyePts;
                            eyePts.reserve(part.points.size());
                            for (const auto& pt : part.points) {
                                eyePts.emplace_back(float(pt.x), float(pt.y), float(pt.z));
                            }
                            buildEyeIrisUvs((*body)["eye"], eyePts, eyeUvs);
                        }
                    }
                }
                auto builtMesh = toMesh(part, name, size / top, matId,
                                        wantSkinTex ? &skinRgba : nullptr,
                                        eyeUvs.empty() ? nullptr : &eyeUvs);
                // Avoid drawing a second pupil disk on top of the textured iris pupil.
                if (part.name == "Pupils" && hasTexturedIris) {
                    builtMesh->visible = false;
                }
                meshes.push_back(std::move(builtMesh));
                if (wantSkinTex && !skinRgba.empty()) {
                    if (auto* pbr = dynamic_cast<PrincipledBSDF*>(MaterialManager::getInstance().getMaterial(matId))) {
                        pbr->albedoProperty.color = Vec3(1.0f, 1.0f, 1.0f);
                        pbr->albedoProperty.texture = std::make_shared<Texture>(
                            64, 64, 4, skinRgba, TextureType::Albedo,
                            "generated_tex_" + character + "_Body_coat.png");
                        g_materials_dirty = true;
                    }
                } else if (eyeTex) {
                    if (auto* pbr = dynamic_cast<PrincipledBSDF*>(MaterialManager::getInstance().getMaterial(matId))) {
                        pbr->albedoProperty.color = Vec3(1.0f, 1.0f, 1.0f);
                        pbr->albedoProperty.texture = eyeTex;
                        g_materials_dirty = true;
                    }
                } else if (isBird && (part.name == "Body" || part.name == "Bill")) {
                    if (auto* pbr = dynamic_cast<PrincipledBSDF*>(MaterialManager::getInstance().getMaterial(matId))) {
                        const std::string headTexName = "paint_" + id + "_head_color.png";
                        if (auto headCol = loadCharTexFile(headTexName, TextureType::Albedo,
                                                           "generated_tex_" + character + "_HeadColor.png")) {
                            pbr->albedoProperty.color = Vec3(1.0f, 1.0f, 1.0f);
                            pbr->albedoProperty.texture = std::move(headCol);
                            g_materials_dirty = true;
                        } else {
                            // Fall back to bird.color.head / bird.color.bill instead of default grey.
                            const char* colorKey = (part.name == "Bill") ? "bill" : "head";
                            Vec3 fallbackColor = (part.name == "Bill")
                                ? Vec3(0.45f, 0.40f, 0.25f)
                                : Vec3(0.22f, 0.18f, 0.14f);
                            if (body->contains("bird") && (*body)["bird"].contains("color") &&
                                (*body)["bird"]["color"].contains(colorKey)) {
                                const auto& c = (*body)["bird"]["color"][colorKey];
                                if (c.is_array() && c.size() >= 3) {
                                    fallbackColor = Vec3(c[0].get<float>(), c[1].get<float>(), c[2].get<float>());
                                }
                            }
                            pbr->albedoProperty.color = fallbackColor;
                            g_materials_dirty = true;
                            SCENE_LOG_WARN("[RigBody] Missing bird head texture '" + headTexName +
                                           "' for species '" + id + "' part '" + part.name +
                                           "'; falling back to bird.color." + colorKey);
                        }
                        if (auto headH = loadCharTexFile("paint_" + id + "_head_height.png", TextureType::Unknown,
                                                         "generated_tex_" + character + "_HeadHeight.png")) {
                            pbr->heightProperty.texture = std::move(headH);
                            g_materials_dirty = true;
                        }
                    }
                } else if (isBird && part.name == "Feathers") {
                    if (auto* pbr = dynamic_cast<PrincipledBSDF*>(MaterialManager::getInstance().getMaterial(matId))) {
                        if (auto fTex = loadCharTexFile("feathers_" + id + ".png", TextureType::Albedo,
                                                        "generated_tex_" + character + "_Feathers.png")) {
                            pbr->albedoProperty.color = Vec3(1.0f, 1.0f, 1.0f);
                            pbr->albedoProperty.texture = std::move(fTex);
                            g_materials_dirty = true;
                        }
                    }
                }
                skin.parts.push_back({name, std::move(part.weights)});
            }
            json created = json::array();
            for (const auto& mesh : meshes)
                created.push_back({{"mesh", mesh->nodeName}, {"vertices", mesh->num_vertices()}, {"triangles", mesh->num_triangles()}});
            g_history->executeAndRecord(*g_ctx, std::make_unique<AddBodyMeshes>(std::move(meshes)));
            status = bindAuthoredSkin(character, skin);
            if (status.ok) {
                for (auto& model : g_ctx->scene.importedModelContexts) {
                    if (model.importName != character) {
                        continue;
                    }
                    Matrix4x4 placement;
                    std::string rigErr;
                    if (!RigAuthoring::rigScenePlacement(g_ctx->scene, character, placement, rigErr)) {
                        placement = Matrix4x4::identity();
                    }
                    RayTrophi::NodeHierarchy pose;
                    size_t controlCount = 0;
                    if (RigAuthoring::currentPoseHierarchy(g_ctx->scene, character, pose, rigErr, true)) {
                        RigAuthoring::IKPoses matched;
                        if (RigAuthoring::ensureAutoLimbIKControls(
                                model.rigAnatomy, pose, placement, matched, rigErr) &&
                            !matched.empty()) {
                            auto& poseState = g_ctx->scene.rigView.pose;
                            if (poseState.character.empty() || poseState.character == character) {
                                poseState.active = true;
                                poseState.character = character;
                                poseState.ik = matched;
                                poseState.invalidateEvaluation();
                            } else {
                                auto& savedPose = g_ctx->scene.rigView.character_poses[character];
                                savedPose.active = true;
                                savedPose.character = character;
                                savedPose.ik = matched;
                                savedPose.frame = g_ctx->scene.timeline.current_frame;
                                savedPose.invalidateEvaluation();
                            }
                            ++model.rigRevision;
                        }
                        controlCount = RigAuthoring::deriveControlRig(model.rigAnatomy, pose).controls.size();
                    }
                    report = {{"character", character},
                              {"body", id},
                              {"template_id", templateId},
                              {"height", size},
                              {"meshes", created},
                              {"control_count", controlCount}};
                    break;
                }
            }
            return status.ok;
        });
        if (!ok && status.ok) status = Result::fail("rig_body_failed");
        return status;
    } catch (const std::exception&) {
        report = nullptr;
        return Result::fail("rig_body_failed");
    }
}
Result getCinematicAnatomy(const std::string& character, json& report, bool samples) {
    report = nullptr;
    if (!g_ctx) return Result::fail("api_not_bound");
    if (renderJobActive()) return Result::fail("scene_locked");
    try {
        std::string error;
        if (!CinematicAnatomy::get(g_ctx->scene, character, report, error, samples)) {
            return Result::fail(error);
        }
        return Result::success();
    } catch (const std::exception&) {
        return Result::fail("cinematic_anatomy_read_failed");
    }
}

Result setCinematicAnatomy(const std::string& character, const json& settings, json& report) {
    report = nullptr;
    if (!g_ctx) return Result::fail("api_not_bound");
    if (renderJobActive()) return Result::fail("scene_locked");
    if (!settings.is_object() || settings.empty()) return Result::fail("invalid_parameter");
    try {
        json before;
        std::string error;
        if (!CinematicAnatomy::get(g_ctx->scene, character, before, error)) {
            return Result::fail(error);
        }
        if (!CinematicAnatomy::set(g_ctx->scene, character, settings, report, error)) {
            return Result::fail(error);
        }
        const bool qualityChanged = before.value("quality", "game") != report.value("quality", "game");
        const bool viewChanged = before.value("view", "skin") != report.value("view", "skin");
        const bool rebuild = report.value("rebuild_geometry", false);
        if (qualityChanged || viewChanged || rebuild) {
            // Derived anatomy is a regular flat mesh for every renderer.
            // A representation change must wake the same rebuild path as
            // ordinary body creation, never a private viewport-only path.
            if (g_ctx->selection.hasSelection() && g_ctx->selection.selected.mesh_object) {
                const auto& selected = g_ctx->selection.selected.mesh_object->nodeName;
                if (selected.rfind(character + "__Anatomy_", 0) == 0 &&
                    report.value("quality", "game") == "game") {
                    g_ctx->selection.clearSelection();
                }
            }
            g_materials_dirty = true;
            scheduleSceneMutationRebuilds(*g_ctx, true);
            ui.mesh_cache_valid = false;
        }
        g_ctx->renderer.invalidateAnimationGeometry();
        g_ctx->start_render = true;
        ProjectManager::getInstance().markModified();
        return Result::success();
    } catch (const std::exception&) {
        return Result::fail("cinematic_anatomy_update_failed");
    }
}

} // namespace rtapi
