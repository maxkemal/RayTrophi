#include "Fauna/CreatureModel.h"
#include "CreatureTexture.h"

#include "Animation/CharacterSkinPalette.h"
#include "Animation/SkinWeightContract.h"
#include "Import/GltfRigSource.h"
#include "cgltf.h"

#include <algorithm>
#include <string_view>
#include <bit>
#include <map>
#include <tuple>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace Fauna {
void buildCreatureDetails(CreatureModel& model);

namespace {
using rtimport::GltfRigSource;
struct Vertex {
    Vec3 point, normal;
    RigAuthoring::VertexInfluences weights;
};

void require(bool test, const std::string& field) {
    if (!test) throw std::runtime_error(field);
}

void readValues(const cgltf_accessor* a, size_t i, float* values, size_t n) {
    require(i < a->count && cgltf_accessor_read_float(a, i, values, n), "accessor");
    for (size_t k = 0; k < n; ++k) {
        require(std::isfinite(values[k]), "non-finite vertex");
    }
}

using MapKey = std::tuple<const cgltf_image*, const cgltf_sampler*, bool>;
using AtlasCache = std::map<MapKey, uint32_t>;

void appendPrimitive(const GltfRigSource& src, const cgltf_skin& skin,
                     const cgltf_primitive& p, const std::string& path,
                     std::vector<Vertex>& vertices,
                     CreatureModel& model, AtlasCache& cache, bool insect) {
    require(p.type == cgltf_primitive_type_triangles && !p.targets_count,
            "expected triangle skin without morph targets");
    auto attr = [&](cgltf_attribute_type type) { return cgltf_find_accessor(&p, type, 0); };
    const auto* pos = attr(cgltf_attribute_type_position);
    const auto* normal = attr(cgltf_attribute_type_normal);
    const auto* joints = attr(cgltf_attribute_type_joints);
    const auto* weights = attr(cgltf_attribute_type_weights);
    const auto* uv = attr(cgltf_attribute_type_texcoord);
    const auto* color = attr(cgltf_attribute_type_color);
    require(pos && pos->type == cgltf_type_vec3, "POSITION");
    require(normal && normal->type == cgltf_type_vec3, "NORMAL");
    require(joints && joints->type == cgltf_type_vec4 &&
            !cgltf_find_accessor(&p, cgltf_attribute_type_joints, 1), "JOINTS_0 (four max)");
    require(weights && weights->type == cgltf_type_vec4, "WEIGHTS_0");
    require(!uv || uv->type == cgltf_type_vec2, "TEXCOORD_0");
    require(!color || color->type == cgltf_type_vec3 || color->type == cgltf_type_vec4,
            "COLOR_0");
    const auto* fur = cgltf_find_accessor(&p, cgltf_attribute_type_texcoord, 1);
    require(!fur || fur->type == cgltf_type_vec2, "TEXCOORD_1");
    CreatureTexture texture;
    texture.load(p, path);
    CreatureTexture normals, rough;
    const bool mapped = p.material && p.material->normal_texture.texture;
    const bool pbr = p.material && p.material->has_pbr_metallic_roughness;
    if (mapped) {
        normals.load(p, path, &p.material->normal_texture);
    }
    if (pbr) {
        rough.load(p, path, &p.material->pbr_metallic_roughness.metallic_roughness_texture);
    }
    const bool tinted = pbr && p.material->pbr_metallic_roughness.base_color_texture.texture;
    auto& words = model.textureWords;
    uint32_t materialOffset = 0;
    auto intern = [&](const cgltf_texture* source, const CreatureTexture& map, bool linear) {
        const MapKey key{source->image, source->sampler, linear};
        auto [it, added] = cache.try_emplace(key, 0u);
        if (added) {
            it->second = map.appendMips(words, !linear);
        }
        return it->second;
    };
    if (mapped || tinted) {
        if (words.empty()) {
            words.push_back(0); // no map
        }
        materialOffset = static_cast<uint32_t>(words.size());
        words.resize(words.size() + 6);
        if (tinted) {
            const auto* colorMap = p.material->pbr_metallic_roughness.base_color_texture.texture;
            words[materialOffset] = intern(colorMap, texture, false);
            const auto mode = p.material->alpha_mode;
            // Blender adds .001 and .002 to material names on the authored LODs.
            const std::string_view materialName = p.material->name ? p.material->name : "";
            const auto name = materialName.substr(0, materialName.find('.'));
            const bool cards = mode == cgltf_alpha_mode_mask &&
                               (name == "mane_cards" || name == "EditableCards");
            const bool wing = insect && name == "wing_clear" &&
                              (mode == cgltf_alpha_mode_blend || mode == cgltf_alpha_mode_mask);
            if (wing || cards) {
                // Reuse the existing coverage flag in raster, shadows and any-hit.
                words[materialOffset] |= 0x80000000u;
            }
            for (int i = 0; i < 3; ++i) {
                const auto factor = p.material->pbr_metallic_roughness.base_color_factor[i];
                words[materialOffset + 2 + i] = std::bit_cast<uint32_t>(factor);
            }
        }
        if (mapped) {
            words[materialOffset + 1] = intern(p.material->normal_texture.texture, normals, true);
            words[materialOffset + 5] = std::bit_cast<uint32_t>(p.material->normal_texture.scale);
        }
    }
    const auto base = static_cast<uint32_t>(vertices.size());
    require(pos->count <= 1000000u - base, "vertex budget");
    for (size_t i = 0; i < pos->count; ++i) {
        float xyz[3], n[3], w[4];
        cgltf_uint ids[4];
        readValues(pos, i, xyz, 3);
        readValues(normal, i, n, 3);
        readValues(weights, i, w, 4);
        require(i < joints->count && cgltf_accessor_read_uint(joints, i, ids, 4), "JOINTS_0");
        Vertex v{Vec3(xyz[0], xyz[1], xyz[2]), Vec3(n[0], n[1], n[2]), {}};
        for (unsigned k = 0; k < 4; ++k) {
            if (!w[k]) continue;
            require(w[k] > 0 && ids[k] < skin.joints_count, "joint index/weight");
            const auto& name = src.names.at(skin.joints[ids[k]]);
            v.weights.emplace_back(src.model.bones->boneNameToIndex.at(name), w[k]);
        }
        RigAuthoring::canonicalizeInfluences(v.weights);
        require(!v.weights.empty(), "unweighted vertex");
        vertices.push_back(std::move(v));
        SurfaceVertex surface{{1, 1, 1, 1}, {}};
        if (uv) readValues(uv, i, surface.uv, 2);
        if (color) readValues(color, i, surface.color, cgltf_num_components(color->type));
        if (p.material && p.material->has_pbr_metallic_roughness) {
            for (int k = 0; k < 4; ++k) {
                surface.color[k] *= p.material->pbr_metallic_roughness.base_color_factor[k];
            }
        }
        texture.tint(surface.color, surface.uv);
        float channels[] = {1, 1, 1, 1};
        rough.tint(channels, surface.uv);
        const float factor = pbr ? p.material->pbr_metallic_roughness.roughness_factor : 0.8f;
        model.roughness.push_back(std::clamp(channels[1] * factor, 0.0f, 1.0f));
        float length[2]{};
        if (fur) {
            readValues(fur, i, length, 2);
        }
        // Reserve [2,3] in the packed roughness channel for insect wings only.
        // Existing animal assets also carry UV1.y, with unrelated semantics.
        if (insect && length[1] >= 0.5f) model.roughness.back() += 2.f;
        const std::string_view name = p.material && p.material->name ? p.material->name : "";
        const bool eye = name.substr(0, name.find('.')) == "eye";
        model.furMetres.push_back(eye ? 0.f : (std::max)(0.f, length[0]));
        model.materialOffsets.push_back(materialOffset);
        model.surface.push_back(surface);
    }
    auto& full = model.detail[0];
    const auto count = p.indices ? p.indices->count : pos->count;
    require(count && count % 3 == 0 && count <= 6000000 - full.indices.size(), "indices");
    const uint32_t material = p.material
        ? static_cast<uint32_t>(p.material - src.document->materials) : UINT32_MAX;
    full.slices.push_back({static_cast<uint32_t>(full.indices.size()),
                           static_cast<uint32_t>(count), material});
    for (size_t i = 0; i < count; ++i) {
        const auto index = p.indices ? cgltf_accessor_read_index(p.indices, i) : i;
        require(index < pos->count, "index outside POSITION");
        full.indices.push_back(base + static_cast<uint32_t>(index));
    }
}

void sample(const rtimport::ImportedModel& rig, const std::shared_ptr<AnimationData>& clip,
            const std::vector<Vertex>& vertices, float scale, ClipRange range,
            CreatureModel& model, std::vector<uint32_t>* skin, bool stream) {
    std::map<std::string, std::shared_ptr<AnimationData>> channels;
    bool drivesSkin = false;
    for (const auto& node : rig.hierarchy.nodes) {
        const auto& key = node.uniqueName;
        if (clip->positionKeys.count(key) || clip->rotationKeys.count(key) ||
            clip->scalingKeys.count(key)) {
            channels[key] = clip;
        }
    }
    for (const auto& joint : rig.bones->weightedBoneNames) {
        std::string key = joint;
        while (!drivesSkin) {
            drivesSkin = channels.count(key) != 0;
            const auto parent = rig.bones->boneParents.find(key);
            if (parent == rig.bones->boneParents.end()) break;
            key = parent->second;
        }
    }
    require(drivesSkin, "clip has no skeletal channels: " + clip->name);
    std::unordered_map<std::string, Matrix4x4> globals;
    std::vector<Matrix4x4> palette, normals;
    for (uint32_t frame = 0; frame < range.frames; ++frame) {
        const float time = frame * range.seconds / range.frames;
        RayTrophi::computeAnimatedGlobalTransforms(rig.hierarchy, channels, time, globals);
        require(Animation::publishCharacterSkinPalette(*rig.bones, rig.importName, globals,
                                                        palette), "missing bone matrix");
        if (skin) {
            require(palette.size() == skin->front(), "inconsistent joint count");
            for (const auto& bone : palette) {
                for (unsigned row = 0; row < 3; ++row) {
                    for (float value : bone.m[row]) {
                        require(std::isfinite(value), "non-finite joint matrix");
                        skin->push_back(std::bit_cast<uint32_t>(value * scale));
                    }
                }
            }
        }
        normals.clear();
        for (const auto& bone : palette) {
            normals.push_back(bone.inverse().transpose());
        }
        for (const auto& v : vertices) {
            Vec3 p(0.f), n(0.f);
            for (const auto& [id, weight] : v.weights) {
                p += palette.at(id).transform_point(v.point) * weight;
                n += normals.at(id).transform_vector(v.normal) * weight;
            }
            const float length = n.length();
            require(std::isfinite(length) && length > 1e-8f, "invalid skinned normal");
            n = n / length;
            p = p * scale;
            PoseVertex value{{p.x, p.y, p.z}, {n.x, n.y, n.z}};
            for (int k = 0; k < 3; ++k) {
                const float x = value.position[k];
                require(std::isfinite(x), "invalid skinned position");
                model.low[k] = (std::min)(model.low[k], x);
                model.high[k] = (std::max)(model.high[k], x);
            }
            // Automatic reduction needs only the first pose. Stream the remaining
            // frames through the bounds calculation when the vertex table cannot fit.
            if (!stream || (range.firstFrame == 0 && frame == 0)) model.poses.push_back(value);
        }
    }
}
} // namespace

bool bakeCreature(const std::string& path, const BakeSettings& settings,
                  CreatureModel& out, std::string& error) {
    try {
        require(settings.fps && settings.fps <= 240, "fps");
        require(settings.scale > 0 && std::isfinite(settings.scale), "scale");
        GltfRigSource src;
        if (!rtimport::readGltfRig(path, src, error)) return false;
        CreatureModel model;
        AtlasCache cache;
        std::vector<Vertex> vertices;
        const auto& doc = *src.document;
        require(doc.skins_count == 1, "expected one skin");
        for (size_t i = 0; i < doc.nodes_count; ++i) {
            const auto& node = doc.nodes[i];
            if (!node.mesh || !node.skin) continue;
            for (size_t j = 0; j < node.mesh->primitives_count; ++j) {
                appendPrimitive(src, *node.skin, node.mesh->primitives[j], path, vertices,
                                model, cache, settings.insect);
            }
        }
        require(!vertices.empty(), "no skinned geometry");
        std::array<std::shared_ptr<AnimationData>, clipCount> clips;
        size_t total = 0;
        for (size_t i = 0; i < clipCount; ++i) {
            const std::string name = settings.source[i].empty() ? clipNames[i] : settings.source[i];
            const std::string key = name.starts_with("Rig_") ? name : "Rig_" + name;
            for (const auto& a : src.model.animations) {
                if (a->name != key) continue;
                require(!clips[i], "duplicate clip " + name);
                clips[i] = a;
            }
            if (!clips[i]) {
                require(!settings.fallback[i].empty(), "missing clip " + name);
                continue;
            }
            const double seconds = clips[i]->duration / clips[i]->ticksPerSecond;
            require(seconds > 0 && seconds <= 3600, "duration " + name);
            const float stride = settings.strideM[i];
            const auto kind = static_cast<Clip>(i);
            require(std::isfinite(stride) && stride >= 0 &&
                    (stride > 0 || (kind != Clip::Walk && kind != Clip::Run)),
                    "strideM " + name);
            unsigned fps = settings.fps;
            if (settings.insect) {
                // One authored fly cycle, played at the simulation wing frequency.
                switch (static_cast<Clip>(i)) {
                case Clip::Idle:
                case Clip::Rest:
                case Clip::Graze: fps = 3; break;
                case Clip::Glide: fps = 4; break;
                case Clip::Fly: fps = 20; break;
                default: fps = 8; break;
                }
            }
            const auto frames = (std::max)(2u, static_cast<uint32_t>(std::ceil(seconds * fps)));
            model.clips[i] = {static_cast<uint32_t>(total), frames, float(seconds), stride, kind};
            total += frames;
            require(total <= 65536, "frame budget");
        }
        for (size_t i = 0; i < clipCount; ++i) {
            if (clips[i]) continue;
            auto it = std::find(clipNames.begin(), clipNames.end(), settings.fallback[i]);
            require(it != clipNames.end() && clips[it - clipNames.begin()],
                    std::string("missing direct fallback for ") + clipNames[i]);
            model.clips[i] = model.clips[it - clipNames.begin()];
        }
        constexpr size_t budget = 8000000;
        const size_t joints = src.model.bones->boneNameToIndex.size();
        const size_t skinBytes = 8 + 48 * (vertices.size() + joints * total);
        const size_t denseBytes = total * vertices.size() * 8;
        auto* skin = settings.skinWords;
        if (skin) skin->clear();
        if ((!settings.preferCompactSkin && denseBytes <= budget) ||
            !joints || joints > 65535 || skinBytes > budget) {
            skin = nullptr;
        }
        const bool stream = skin && denseBytes / 3 > budget;
        require(stream || total <= (512ull << 20) / sizeof(PoseVertex) / vertices.size(),
                "pose budget");
        if (skin) {
            skin->reserve(skinBytes / 4);
            skin->push_back(uint32_t(joints));
            skin->push_back(uint32_t(total));
            for (const auto& v : vertices) {
                const size_t start = skin->size();
                skin->resize(start + 12);
                const float data[] = {v.point.x, v.point.y, v.point.z,
                                      v.normal.x, v.normal.y, v.normal.z};
                for (unsigned k = 0; k < 6; ++k) {
                    (*skin)[start + k] = std::bit_cast<uint32_t>(data[k]);
                }
                require(v.weights.size() <= 4, "influence count");
                unsigned k = 0;
                for (const auto& [id, weight] : v.weights) {
                    require(size_t(id) < joints, "joint outside palette");
                    (*skin)[start + 6 + k / 2] |= uint32_t(id) << ((k % 2) * 16);
                    (*skin)[start + 8 + k] = std::bit_cast<uint32_t>(weight);
                    ++k;
                }
            }
        }
        model.poses.reserve((stream ? 1 : total) * vertices.size());
        for (int k = 0; k < 3; ++k) {
            model.low[k] = std::numeric_limits<float>::max();
            model.high[k] = -model.low[k];
        }
        for (size_t i = 0; i < clipCount; ++i) {
            if (clips[i]) {
                sample(src.model, clips[i], vertices, settings.scale, model.clips[i], model,
                       skin, stream);
            }
        }
        if (!settings.authoredLod) {
            buildCreatureDetails(model);
        }
        out = std::move(model);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}
} // namespace Fauna
