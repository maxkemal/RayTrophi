#include "CreatureModelBake.h"
#include "BirdModelBake.h"
#include "CreaturePosePacking.h"
#include "CreatureBakeCache.h"
#include "../ModelSpec.h"
#include "../Authoring/RecipeBake.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace Fauna::Render {
namespace {
std::string assetPath(const ModelSpec& spec, CreatureKind kind) {
    namespace fs = std::filesystem;
    const char* folder = kind == CreatureKind::Animal ? "animals" :
                         kind == CreatureKind::Bird ? "birds" :
                         kind == CreatureKind::Insect ? "insects" : "fish";
    const fs::path path(spec.path);
    if (path.is_absolute()) return path.string();
    for (const auto& base : {fs::path(), fs::path("RayTrophiStudio")}) {
        const auto assets = base / "assets";
        for (const auto& file : {assets / "fauna" / folder / path, assets / path, base / path}) {
            if (fs::is_regular_file(file)) return file.string();
        }
    }
    throw std::runtime_error("model.path not found: " + spec.path);
}

void orient(float* v, const std::string& forward) {
    // Proper rotations preserve winding. The renderer expects +Z forward and +Y up.
    const float x = v[0], y = v[1], z = v[2];
    if (forward == "-z") {
        v[0] = -x;
        v[2] = -z;
    } else if (forward == "+x" || forward == "-x") {
        v[0] = forward == "+x" ? -z : z;
        v[2] = forward == "+x" ? x : -x;
    } else if (forward == "+y" || forward == "-y") {
        v[1] = forward == "+y" ? -z : z;
        v[2] = forward == "+y" ? y : -y;
    }
}
} // namespace

static ModelBake bakeLevel(const ModelSpec& spec, CreatureKind kind) {
    ModelBake result;
    try {
        BakeSettings settings;
        std::vector<uint32_t> skin;
        settings.skinWords = &skin;
        settings.scale = spec.scale;
        if (kind == CreatureKind::Bird && !spec.lods.empty()) {
            settings.fps = 24;
            settings.preferCompactSkin = true;
        }
        settings.insect = kind == CreatureKind::Insect;
        settings.authoredLod = !spec.lods.empty();
        const char* base = kind == CreatureKind::Animal ? "idle" :
                           kind == CreatureKind::Bird ? "fly" :
                           kind == CreatureKind::Insect ? "idle" : "swim";
        settings.fallback.fill(base);
        for (size_t i = 0; i < clipCount; ++i) {
            const auto it = spec.clips.find(clipNames[i]);
            if (it != spec.clips.end()) {
                settings.source[i] = it->second;
                settings.fallback[i].clear(); // misspelled authored names are errors
            }
        }
        // When no stride is supplied use the animal pose's stride_m at selection.
        settings.strideM[size_t(Clip::Walk)] = spec.walkStride > 0 ? spec.walkStride : 1.5f * spec.scale;
        settings.strideM[size_t(Clip::Run)] = spec.runStride > 0 ? spec.runStride : 3.f * spec.scale;
        auto& model = result.model;
        const auto source = assetPath(spec, kind);
        const auto file = BakeCache::entry(source, spec, kind);
        if (BakeCache::load(file, result)) {
            return result;
        }
        if (!bakeCreature(source, settings, model, result.error)) {
            return result;
        }
        if (model.poses.size() / model.surface.size() > 65536) {
            throw std::runtime_error("model exceeds 65536 animation frames");
        }
        float radius2 = 0;
        for (auto& v : model.poses) {
            orient(v.position, spec.forward);
            orient(v.normal, spec.forward);
            const auto* p = v.position;
            radius2 = (std::max)(radius2, p[0]*p[0] + p[1]*p[1] + p[2]*p[2]);
        }
        const bool streamed = !skin.empty() && model.poses.size() == model.surface.size();
        if (streamed) {
            radius2 = 0;
            for (unsigned k = 0; k < 3; ++k) {
                const float extent = (std::max)(std::abs(model.low[k]), std::abs(model.high[k]));
                radius2 += extent * extent;
            }
        }
        result.radius = std::sqrt(radius2);
        if (!(result.radius > 0 && std::isfinite(result.radius))) {
            throw std::runtime_error("invalid model bounds");
        }
        result.maxFur = *std::max_element(model.furMetres.begin(), model.furMetres.end());
        if (!streamed) Packing::compress(result);
        const bool smaller = settings.preferCompactSkin && !skin.empty() &&
                             skin.size() < result.poseWords.size();
        if (streamed || smaller || result.poseWords.size() > 2000000) {
            if (skin.empty()) throw std::runtime_error("pose and skin exceed 8 MB budget");
            // Rotate each affine column once, just as for precomputed vertex samples.
            const size_t first = 2 + 12 * model.surface.size();
            for (size_t at = first; at < skin.size(); at += 12) {
                for (unsigned k = 0; k < 4; ++k) {
                    float column[3];
                    for (unsigned j = 0; j < 3; ++j) {
                        column[j] = std::bit_cast<float>(skin[at + j * 4 + k]);
                    }
                    orient(column, spec.forward);
                    for (unsigned j = 0; j < 3; ++j) {
                        skin[at + j * 4 + k] = std::bit_cast<uint32_t>(column[j]);
                    }
                }
            }
            result.sourcePoseBytes = uint64_t(skin[1]) * model.surface.size() * sizeof(PoseVertex);
            result.skeletal = true;
            result.poseWords = std::move(skin);
            result.maxErrorM = result.footErrorM = 0;
            std::vector<PoseVertex>().swap(model.poses);
        }
        if (!file.empty() && file == BakeCache::entry(source, spec, kind)) {
            result.cache = BakeCache::save(file, result) ? "written" : "bypass";
        }
    } catch (const std::exception& e) {
        result.model = {};
        result.error = e.what();
    }
    return result;
}

ModelBake bakeModelAsset(const ModelSpec& spec, CreatureKind kind) {
    if (isBirdBodySpec(spec, kind)) {
        ModelBake birdOut;
        bakeBirdBodyAsset(spec, birdOut);
        return birdOut;
    }
    if (spec.recipe) {
        ModelBake failed;
        try {
            Authoring::RecipeFiles files; // removed when the bake below has finished
            ModelSpec resolved;
            if (files.prepare(spec, resolved, failed.error)) {
                // The recipe walks in its own metres.
                resolved.walkStride *= spec.scale;
                resolved.runStride *= spec.scale;
                return bakeModelAsset(resolved, kind);
            }
            if (failed.error.empty()) failed.error = "model.recipe: build failed";
        } catch (const std::exception& e) {
            failed.error = e.what();
        }
        return failed;
    }
    auto result = bakeLevel(spec, kind);
    if (!result.error.empty() || spec.lods.empty()) {
        return result;
    }
    try {
        if (spec.lods.size() != 2) {
            throw std::runtime_error("model.lods: two additional files required");
        }
        const auto folder = std::filesystem::absolute(assetPath(spec, kind)).parent_path();
        for (const auto& path : spec.lods) {
            ModelSpec child = spec;
            child.path = (folder / path).lexically_normal().string();
            auto next = bakeLevel(child, kind);
            if (!next.error.empty()) {
                throw std::runtime_error(path + ": " + next.error);
            }
            for (size_t i = 0; i < clipCount; ++i) {
                const auto& a = result.model.clips[i];
                const auto& b = next.model.clips[i];
                if (a.firstFrame != b.firstFrame || a.frames != b.frames ||
                    a.resolved != b.resolved || std::abs(a.seconds - b.seconds) > 0.0001f) {
                    throw std::runtime_error(path + ": incompatible clip " + clipNames[i]);
                }
            }
            if (next.cache != "hit") {
                result.cache = next.cache;
            }
            result.radius = (std::max)(result.radius, next.radius);
            result.levels.push_back(std::move(next));
        }
    } catch (const std::exception& e) {
        result = {};
        result.error = e.what();
    }
    return result;
}

std::string ModelBake::addressError() const {
    const auto& words = model.textureWords;
    const size_t vertices = model.surface.size();
    auto badMap = [&](uint32_t slot) {
        const uint64_t map = slot & 0x7fffffffu;
        if (map == 0) return false;
        if (map + 5 > words.size() || words[map] == 0 || words[map + 1] == 0 || words[map + 2] > 31 ||
            map + 6 + words[map + 2] > words.size()) return true;
        for (uint32_t level = 0; level <= words[map + 2]; ++level) {
            const uint64_t w = (std::max)(1u, words[map] >> level), h = (std::max)(1u, words[map + 1] >> level);
            if (words[map + 5 + level] + w * h > words.size()) return true;
        }
        return false;
    };
    if (!model.materialOffsets.empty() && model.materialOffsets.size() != vertices) return "material offset count";
    uint32_t checked = 0;
    for (const uint32_t block : model.materialOffsets) {
        if (block == 0 || block == checked) continue;
        if (uint64_t(block) + 6 > words.size()) return "material offset out of range";
        if (badMap(words[block]) || badMap(words[block + 1])) return "texture map out of range";
        checked = block;
    }
    for (const auto& detail : model.detail) {
        for (const uint32_t index : detail.indices) {
            if (index >= vertices) return "vertex index out of range";
        }
    }
    if (skeletal) {
        if (poseWords.size() < 2) return "skeletal table is empty";
        const uint64_t joints = poseWords[0], frames = poseWords[1];
        if (!joints || !frames || poseWords.size() < 2 + vertices * 12 + joints * frames * 12) return "skeletal table size";
        for (size_t v = 0; v < vertices; ++v) {
            for (const size_t k : {size_t(6), size_t(7)}) {
                const uint32_t ids = poseWords[2 + v * 12 + k];
                if ((ids & 65535u) >= joints || (ids >> 16) >= joints) return "joint index out of range";
            }
        }
        for (const auto& clip : model.clips) {
            if (clip.frames && uint64_t(clip.firstFrame) + clip.frames > frames) return "clip frame out of range";
        }
    }
    for (const auto& level : levels) {
        if (auto error = level.addressError(); !error.empty()) return error;
    }
    return {};
}

uint32_t ModelBake::corners(unsigned level) const {
    if (!levels.empty() && level > 0) {
        return uint32_t(levels[level - 1].model.detail[0].indices.size());
    }
    return uint32_t(model.detail[level].indices.size());
}

uint64_t ModelBake::offset(unsigned level) const {
    if (!level || levels.empty()) {
        return 0;
    }
    return localBytes() + (level == 2 ? levels[0].localBytes() : 0);
}

uint64_t ModelBake::byteSize() const {
    uint64_t bytes = localBytes();
    for (const auto& level : levels) {
        bytes += level.localBytes();
    }
    return bytes;
}

uint64_t ModelBake::localBytes() const {
    uint64_t bytes = 6 * sizeof(uint32_t) + model.surface.size() * sizeof(SurfaceVertex)
                     + poseWords.size() * sizeof(uint32_t);
    for (const auto& level : model.detail) bytes += level.indices.size() * sizeof(uint32_t);
    bytes += (model.textureWords.size() + model.materialOffsets.size()) * sizeof(uint32_t);
    if (maxFur > 0.0015f) {
        bytes += model.furMetres.size() * sizeof(float);
    }
    return bytes;
}

void ModelBake::pack(void* mapped) const {
    auto* words = static_cast<uint32_t*>(mapped);
    uint32_t offset = 0;
    auto append = [&](uint32_t slot, const auto& data) {
        const auto bytes = data.size() * sizeof(data.front());
        words[slot] = offset;
        if (bytes) {
            std::memcpy(words + 6 + offset, data.data(), bytes);
        }
        offset += static_cast<uint32_t>(bytes / 4);
    };
    words[0] = static_cast<uint32_t>(model.surface.size());
    // Layout: material offsets, atlas, surface, pose samples, LOD indices.
    // A zero pose offset identifies legacy synthetic tables.
    append(1, model.materialOffsets);
    append(1, model.textureWords);
    append(1, model.surface);
    // The opaque model shader consumes roughness in the alpha slot.
    // Keep source alpha and UVs intact for subsequent material passes.
    for (size_t i = 0; i < model.surface.size(); ++i) {
        std::memcpy(words + 6 + words[1] + i * 6 + 3, &model.roughness[i], sizeof(float));
    }
    if (maxFur > 0.0015f) {
        append(2, model.furMetres);
    }
    append(2, poseWords);
    words[2] |= skeletal ? 0xc0000000u : 0x80000000u;
    for (unsigned i = 0; i < 3; ++i) {
        append(3 + i, model.detail[i].indices);
    }
    for (unsigned i = 0; i < levels.size(); ++i) {
        levels[i].pack(static_cast<uint8_t*>(mapped) + this->offset(i + 1));
    }
}
} // namespace Fauna::Render
