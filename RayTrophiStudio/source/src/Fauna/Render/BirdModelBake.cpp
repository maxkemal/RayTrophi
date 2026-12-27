#include "BirdModelBake.h"
#include "../ModelSpec.h"
#include "Animation/BirdBody.h"

#include "stb_image.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace Fauna::Render {
namespace {

constexpr uint32_t kFlyFrames = 24;
constexpr uint32_t kGlideFrames = 24;
constexpr uint32_t kRestFrames = 25;
// The fauna shaders read 0 as "no material" and "no map" (fauna_model.glsl, fauna_atlas.glsl). Any
// other value is followed as an offset, so a wrong one is a wild GPU read and loses the device.
constexpr uint32_t kNone = 0;
constexpr double kTwoPi = 6.28318530717958647692;

std::filesystem::path findCharacterAsset(const std::filesystem::path& relative) {
    namespace fs = std::filesystem;
    for (const auto& base : {fs::path(), fs::path("RayTrophiStudio"), fs::path("..")}) {
        const fs::path candidate = base / "assets" / "characters" / relative;
        if (fs::is_regular_file(candidate)) {
            return candidate;
        }
    }
    return {};
}

bool readJsonFile(const std::filesystem::path& path, nlohmann::json& out, std::string& error) {
    std::ifstream in(path);
    if (!in) {
        error = "cannot open " + path.string();
        return false;
    }
    try {
        in >> out;
    } catch (const std::exception& e) {
        error = path.string() + ": " + e.what();
        return false;
    }
    return true;
}

float srgbToLinear(float c) {
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

uint32_t packSrgbChannel(float linear, bool isColor) {
    float v = linear;
    if (isColor) {
        v = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    }
    return static_cast<uint32_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
}

uint32_t appendPngMips(const std::filesystem::path& path, std::vector<uint32_t>& words,
                       bool srgb) {
    if (path.empty()) {
        return kNone;
    }
    int w = 0;
    int h = 0;
    int comp = 0;
    stbi_uc* raw = stbi_load(path.string().c_str(), &w, &h, &comp, 4);
    if (!raw || w <= 0 || h <= 0) {
        if (raw) {
            stbi_image_free(raw);
        }
        return kNone;
    }
    std::vector<float> linear(static_cast<size_t>(w) * static_cast<size_t>(h) * 4);
    for (int i = 0; i < w * h; ++i) {
        for (int c = 0; c < 4; ++c) {
            const float x = static_cast<float>(raw[i * 4 + c]) / 255.0f;
            linear[static_cast<size_t>(i) * 4 + static_cast<size_t>(c)] =
                (srgb && c < 3) ? srgbToLinear(x) : x;
        }
    }
    stbi_image_free(raw);

    // Match CreatureTexture::appendMips layout (cgltf wrap repeat = 10497, clamp = 33071).
    const auto header = static_cast<uint32_t>(words.size());
    constexpr uint32_t kWrapClamp = 33071u;
    words.insert(words.end(), {static_cast<uint32_t>(w), static_cast<uint32_t>(h), 0u,
                               kWrapClamp, kWrapClamp});
    const auto levels = static_cast<uint32_t>(
        std::floor(std::log2(static_cast<float>((std::max)(w, h))))) + 1u;
    words.resize(words.size() + levels);

    int curW = w;
    int curH = h;
    for (uint32_t lvl = 0; lvl < levels; ++lvl) {
        const auto offset = static_cast<uint32_t>(words.size());
        words[header + 5 + lvl] = offset;
        words[header + 2] = lvl;
        const int prevW = curW;
        const int prevH = curH;
        if (lvl > 0) {
            curW = (std::max)(1, curW / 2);
            curH = (std::max)(1, curH / 2);
        }
        for (int y = 0; y < curH; ++y) {
            for (int x = 0; x < curW; ++x) {
                uint32_t rgba = 0;
                for (int c = 0; c < 4; ++c) {
                    const bool isColor = srgb && c < 3;
                    uint32_t v = 0;
                    if (lvl == 0) {
                        const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(curW) +
                                            static_cast<size_t>(x)) * 4 + static_cast<size_t>(c);
                        v = packSrgbChannel(linear[idx], isColor);
                    } else {
                        const uint32_t prevOff = words[header + 4 + lvl];
                        int count = 0;
                        float sum = 0.0f;
                        for (int b = y * prevH / curH; b < (y + 1) * prevH / curH; ++b) {
                            for (int a = x * prevW / curW; a < (x + 1) * prevW / curW; ++a) {
                                const uint32_t px = words[prevOff +
                                    static_cast<size_t>(b) * static_cast<size_t>(prevW) +
                                    static_cast<size_t>(a)];
                                const float x8 = static_cast<float>((px >> (8 * c)) & 255u) / 255.0f;
                                sum += isColor ? srgbToLinear(x8) : x8;
                                ++count;
                            }
                        }
                        v = packSrgbChannel(sum / static_cast<float>((std::max)(1, count)), isColor);
                    }
                    rgba |= v << (8 * c);
                }
                words.push_back(rgba);
            }
        }
    }
    return header;
}

uint32_t appendMaterialHeader(std::vector<uint32_t>& words, uint32_t colorTexOffset,
                              bool alphaCutout) {
    if (colorTexOffset == kNone) {
        return kNone;
    }
    const auto header = static_cast<uint32_t>(words.size());
    const uint32_t colorSlot = colorTexOffset | (alphaCutout ? 0x80000000u : 0u);
    words.insert(words.end(), {
        colorSlot,
        kNone,
        std::bit_cast<uint32_t>(1.0f),
        std::bit_cast<uint32_t>(1.0f),
        std::bit_cast<uint32_t>(1.0f),
        std::bit_cast<uint32_t>(1.0f),
    });
    return header;
}

struct PartMaterial {
    uint32_t offset = kNone;
    float roughness = 0.7f;
    bool useTexture = false;
    BirdBody::V3 solidColor{1.0, 1.0, 1.0};
};

PartMaterial resolvePartMaterial(const std::string& partName, const BirdBody::Species& spec,
                                 uint32_t bodyMat, uint32_t featherMat, uint32_t eyeMat) {
    if (partName == "Body") {
        return {bodyMat, 0.78f, bodyMat != kNone, {0.15, 0.14, 0.13}};
    }
    if (partName == "Feathers") {
        return {featherMat, 0.58f, featherMat != kNone, {0.12, 0.11, 0.10}};
    }
    if (partName == "Eyes") {
        return {eyeMat, 0.08f, eyeMat != kNone, spec.colorIris};
    }
    if (partName == "Bill") {
        return {kNone, 0.35f, false, spec.colorBill};
    }
    return {kNone, 0.62f, false, spec.colorLeg};
}

void appendFrameMatrices(const std::vector<BirdBody::Frame>& f0,
                         const BirdBody::Species& spec,
                         const BirdBody::PoseParams& pose,
                         float scale,
                         std::vector<uint32_t>& skinWords) {
    const auto ff = BirdBody::worldFrames(spec, pose);
    for (size_t j = 0; j < f0.size(); ++j) {
        const auto& r0 = f0[j].R;
        const auto& o0 = f0[j].o;
        const auto& rf = ff[j].R;
        const auto& of = ff[j].o;

        // A = Rf * R0^T, t = of - A * o0
        double a[3][3]{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                a[r][c] = rf.m[r][0] * r0.m[c][0] +
                          rf.m[r][1] * r0.m[c][1] +
                          rf.m[r][2] * r0.m[c][2];
            }
        }
        const double t[3] = {
            of.x - (a[0][0] * o0.x + a[0][1] * o0.y + a[0][2] * o0.z),
            of.y - (a[1][0] * o0.x + a[1][1] * o0.y + a[1][2] * o0.z),
            of.z - (a[2][0] * o0.x + a[2][1] * o0.y + a[2][2] * o0.z),
        };
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                skinWords.push_back(std::bit_cast<uint32_t>(static_cast<float>(a[r][c]) * scale));
            }
            skinWords.push_back(std::bit_cast<uint32_t>(static_cast<float>(t[r]) * scale));
        }
    }
}

} // namespace

bool isBirdBodySpec(const ModelSpec& spec, CreatureKind kind) {
    if (kind != CreatureKind::Bird || !spec.recipe || !spec.recipe->is_object()) {
        return false;
    }
    return spec.recipe->value("plan", std::string{}) == "bird";
}

bool bakeBirdBodyAsset(const ModelSpec& spec, ModelBake& out) {
    out = {};
    const std::string preset = spec.recipe ? spec.recipe->value("preset", std::string{}) : "";
    if (preset.empty()) {
        out.error = "bird recipe missing preset";
        return false;
    }
    const auto bodyPath = findCharacterAsset(std::filesystem::path("bodies") / (preset + ".json"));
    if (bodyPath.empty()) {
        out.error = "bird body definition not found: " + preset;
        return false;
    }
    nlohmann::json bodyDoc;
    if (!readJsonFile(bodyPath, bodyDoc, out.error)) {
        return false;
    }
    BirdBody::Species species;
    if (!BirdBody::parseSpecies(bodyDoc, species, out.error)) {
        return false;
    }

    std::vector<std::string> boneNames;
    std::vector<int> boneParents;
    BirdBody::names(species, boneNames, boneParents);
    const size_t jointCount = boneNames.size();
    if (jointCount == 0) {
        out.error = "bird body has zero joints";
        return false;
    }

    auto& model = out.model;
    model.textureWords.push_back(0u); // Reserved, so that offset 0 always means "none".
    const auto headTex = appendPngMips(
        findCharacterAsset(std::filesystem::path("textures") / ("paint_" + preset + "_head_color.png")),
        model.textureWords, true);
    const auto featherTex = appendPngMips(
        findCharacterAsset(std::filesystem::path("textures") / ("feathers_" + preset + ".png")),
        model.textureWords, true);
    auto eyePath = findCharacterAsset(std::filesystem::path("textures") / ("iris_" + preset + ".png"));
    if (eyePath.empty()) {
        eyePath = findCharacterAsset(
            std::filesystem::path("textures") / (preset == "hawk" ? "iris_hawk.png" : "iris_wolf.png"));
    }
    const auto eyeTex = appendPngMips(eyePath, model.textureWords, true);

    const uint32_t bodyMat = appendMaterialHeader(model.textureWords, headTex, false);
    const uint32_t featherMat = appendMaterialHeader(model.textureWords, featherTex, false);
    const uint32_t eyeMat = appendMaterialHeader(model.textureWords, eyeTex, false);

    struct VertexSkin {
        float px, py, pz;
        float nx, ny, nz;
        uint16_t ids[4]{0, 0, 0, 0};
        float w[4]{1.0f, 0.0f, 0.0f, 0.0f};
    };
    std::vector<VertexSkin> vertexSkins;
    float low[3] = {
        (std::numeric_limits<float>::max)(),
        (std::numeric_limits<float>::max)(),
        (std::numeric_limits<float>::max)(),
    };
    float high[3] = {
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
    };

    for (int lod = 0; lod < 3; ++lod) {
        std::vector<RigBody::Part> parts;
        if (!BirdBody::buildLod(bodyDoc, lod, parts, out.error)) {
            return false;
        }
        auto& detail = model.detail[static_cast<size_t>(lod)];
        for (const auto& part : parts) {
            const uint32_t baseVertex = static_cast<uint32_t>(model.surface.size());
            const PartMaterial mat = resolvePartMaterial(part.name, species, bodyMat, featherMat, eyeMat);
            const size_t vCount = part.points.size();
            for (size_t i = 0; i < vCount; ++i) {
                SurfaceVertex sv{};
                if (mat.useTexture) {
                    sv.color[0] = sv.color[1] = sv.color[2] = sv.color[3] = 1.0f;
                } else {
                    sv.color[0] = static_cast<float>(mat.solidColor.x);
                    sv.color[1] = static_cast<float>(mat.solidColor.y);
                    sv.color[2] = static_cast<float>(mat.solidColor.z);
                    sv.color[3] = 1.0f;
                }
                if (i < part.uvs.size()) {
                    sv.uv[0] = static_cast<float>(part.uvs[i].first);
                    sv.uv[1] = static_cast<float>(part.uvs[i].second);
                }
                model.surface.push_back(sv);
                model.roughness.push_back(mat.roughness);
                model.furMetres.push_back(0.0f);
                model.materialOffsets.push_back(mat.offset);

                VertexSkin vs{};
                vs.px = static_cast<float>(part.points[i].x);
                vs.py = static_cast<float>(part.points[i].y);
                vs.pz = static_cast<float>(part.points[i].z);
                if (i < part.normals.size()) {
                    vs.nx = static_cast<float>(part.normals[i].x);
                    vs.ny = static_cast<float>(part.normals[i].y);
                    vs.nz = static_cast<float>(part.normals[i].z);
                } else {
                    vs.ny = 1.0f;
                }
                const float coords[3] = {vs.px * spec.scale, vs.py * spec.scale, vs.pz * spec.scale};
                for (int k = 0; k < 3; ++k) {
                    low[k] = (std::min)(low[k], coords[k]);
                    high[k] = (std::max)(high[k], coords[k]);
                }
                if (i < part.weights.size() && !part.weights[i].empty()) {
                    float sumW = 0.0f;
                    const size_t n = (std::min)(part.weights[i].size(), size_t(4));
                    for (size_t k = 0; k < n; ++k) {
                        const int j = std::clamp(part.weights[i][k].first, 0,
                                                 static_cast<int>(jointCount - 1));
                        vs.ids[k] = static_cast<uint16_t>(j);
                        vs.w[k] = (std::max)(0.0f, part.weights[i][k].second);
                        sumW += vs.w[k];
                    }
                    if (sumW > 0.0f) {
                        for (size_t k = 0; k < n; ++k) {
                            vs.w[k] /= sumW;
                        }
                    } else {
                        vs.w[0] = 1.0f;
                    }
                }
                vertexSkins.push_back(vs);
            }
            for (const unsigned idx : part.triangles) {
                detail.indices.push_back(baseVertex + static_cast<uint32_t>(idx));
            }
        }
    }

    const uint32_t totalFrames = 1u + kFlyFrames + kGlideFrames + kGlideFrames + kRestFrames;
    const uint32_t flyFirst = 1u;
    const uint32_t glideFirst = flyFirst + kFlyFrames;
    const uint32_t approachFirst = glideFirst + kGlideFrames;
    const uint32_t restFirst = approachFirst + kGlideFrames;

    auto setClip = [&](Clip clip, uint32_t first, uint32_t frames, float seconds, Clip resolved) {
        auto& c = model.clips[static_cast<size_t>(clip)];
        c.firstFrame = first;
        c.frames = frames;
        c.seconds = seconds;
        c.strideM = 1.0f;
        c.resolved = resolved;
    };
    setClip(Clip::Idle, 0u, 1u, 1.0f, Clip::Idle);
    setClip(Clip::Walk, 0u, 1u, 1.0f, Clip::Idle);
    setClip(Clip::Graze, 0u, 1u, 1.0f, Clip::Idle);
    setClip(Clip::Alert, approachFirst, kGlideFrames, 1.0f, Clip::Alert);
    setClip(Clip::Fly, flyFirst, kFlyFrames, 0.35f, Clip::Fly);
    setClip(Clip::Run, flyFirst, kFlyFrames, 0.35f, Clip::Fly);
    setClip(Clip::Glide, glideFirst, kGlideFrames, 1.0f, Clip::Glide);
    setClip(Clip::Rest, restFirst, kRestFrames, 0.5f, Clip::Rest);

    std::vector<uint32_t> skin;
    skin.reserve(2 + vertexSkins.size() * 12 + static_cast<size_t>(totalFrames) * jointCount * 12);
    skin.push_back(static_cast<uint32_t>(jointCount));
    skin.push_back(totalFrames);
    for (const auto& vs : vertexSkins) {
        skin.push_back(std::bit_cast<uint32_t>(vs.px));
        skin.push_back(std::bit_cast<uint32_t>(vs.py));
        skin.push_back(std::bit_cast<uint32_t>(vs.pz));
        skin.push_back(std::bit_cast<uint32_t>(vs.nx));
        skin.push_back(std::bit_cast<uint32_t>(vs.ny));
        skin.push_back(std::bit_cast<uint32_t>(vs.nz));
        skin.push_back(static_cast<uint32_t>(vs.ids[0]) | (static_cast<uint32_t>(vs.ids[1]) << 16));
        skin.push_back(static_cast<uint32_t>(vs.ids[2]) | (static_cast<uint32_t>(vs.ids[3]) << 16));
        skin.push_back(std::bit_cast<uint32_t>(vs.w[0]));
        skin.push_back(std::bit_cast<uint32_t>(vs.w[1]));
        skin.push_back(std::bit_cast<uint32_t>(vs.w[2]));
        skin.push_back(std::bit_cast<uint32_t>(vs.w[3]));
    }

    const auto q0 = BirdBody::standPose(species);
    const auto f0 = BirdBody::worldFrames(species, q0);
    appendFrameMatrices(f0, species, q0, spec.scale, skin);
    for (uint32_t i = 0; i < kFlyFrames; ++i) {
        const double phase = kTwoPi * static_cast<double>(i) / static_cast<double>(kFlyFrames);
        appendFrameMatrices(f0, species, BirdBody::flyPose(species, phase, 1.0), spec.scale, skin);
    }
    for (uint32_t i = 0; i < kGlideFrames; ++i) {
        const double phase = kTwoPi * static_cast<double>(i) / static_cast<double>(kGlideFrames);
        appendFrameMatrices(f0, species, BirdBody::flyPose(species, phase, 0.0), spec.scale, skin);
    }
    for (uint32_t i = 0; i < kGlideFrames; ++i) {
        const double phase = kTwoPi * static_cast<double>(i) / static_cast<double>(kGlideFrames);
        auto ap = BirdBody::flyPose(species, phase, 0.0);
        ap.leg[0] = species.standLegs;
        ap.leg[1] = species.standLegs;
        ap.fan = (std::min)(1.0, species.flyGlideFan + 0.35);
        appendFrameMatrices(f0, species, ap, spec.scale, skin);
    }
    const auto glideBase = BirdBody::flyPose(species, 0.0, 0.0);
    for (uint32_t i = 0; i < kRestFrames; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(kRestFrames - 1u);
        appendFrameMatrices(f0, species, BirdBody::settlePose(species, u, glideBase), spec.scale, skin);
    }

    for (int k = 0; k < 3; ++k) {
        model.low[k] = low[k] - 0.15f;
        model.high[k] = high[k] + 0.15f;
    }
    float radius2 = 0.0f;
    for (int k = 0; k < 3; ++k) {
        const float ext = (std::max)(std::abs(model.low[k]), std::abs(model.high[k]));
        radius2 += ext * ext;
    }
    out.radius = (std::max)(0.25f, std::sqrt(radius2));
    out.maxFur = 0.0f;
    out.skeletal = true;
    out.sourcePoseBytes = static_cast<uint64_t>(skin[1]) * model.surface.size() * sizeof(PoseVertex);
    out.poseWords = std::move(skin);
    out.cache = "bird_body";
    return true;
}

} // namespace Fauna::Render
