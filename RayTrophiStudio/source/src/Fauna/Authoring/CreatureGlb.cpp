#include "SourceChecks.h"

#include "stb_image_write.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <string_view>

namespace Fauna::Authoring {
namespace {

struct Bin {
    std::vector<uint8_t> bytes;

    void align(size_t n = 4) {
        bytes.resize((bytes.size() + n - 1) & ~(n - 1), 0);
    }
    template <typename T> size_t add(const T *p, size_t count) {
        align();
        const size_t at = bytes.size();
        const auto *first = reinterpret_cast<const uint8_t *>(p);
        bytes.insert(bytes.end(), first, first + sizeof(T) * count);
        return at;
    }
    size_t addBytes(const std::vector<uint8_t> &p) {
        return add(p.data(), p.size());
    }
};

void pngWrite(void *user, void *data, int size) {
    auto &out = *static_cast<std::vector<uint8_t> *>(user);
    const auto *p = static_cast<const uint8_t *>(data);
    out.insert(out.end(), p, p + size);
}

bool png(const Image &image, std::vector<uint8_t> &out) {
    if (!image.width || !image.height ||
        image.rgba.size() != static_cast<size_t>(image.width) * image.height * 4) {
        return false;
    }
    return stbi_write_png_to_func(pngWrite, &out, static_cast<int>(image.width),
                                  static_cast<int>(image.height), 4, image.rgba.data(),
                                  static_cast<int>(image.width * 4)) != 0;
}

std::array<float, 16> jointMatrix(const Joint &joint) {
    const float x = joint.rotation[0], y = joint.rotation[1];
    const float z = joint.rotation[2], w = joint.rotation[3];
    return {1 - 2 * (y * y + z * z), 2 * (x * y + z * w),     2 * (x * z - y * w),     0,
            2 * (x * y - z * w),     1 - 2 * (x * x + z * z), 2 * (y * z + x * w),     0,
            2 * (x * z + y * w),     2 * (y * z - x * w),     1 - 2 * (x * x + y * y), 0,
            joint.position[0],       joint.position[1],       joint.position[2],       1};
}

std::array<float, 16> inverseJoint(const Joint &joint) {
    const auto m = jointMatrix(joint);
    std::array<float, 16> out{};
    // Rotation is orthonormal.  glTF matrices are column-major.
    out[0] = m[0];
    out[1] = m[4];
    out[2] = m[8];
    out[4] = m[1];
    out[5] = m[5];
    out[6] = m[9];
    out[8] = m[2];
    out[9] = m[6];
    out[10] = m[10];
    out[15] = 1;
    out[12] =
        -(out[0] * joint.position[0] + out[4] * joint.position[1] + out[8] * joint.position[2]);
    out[13] =
        -(out[1] * joint.position[0] + out[5] * joint.position[1] + out[9] * joint.position[2]);
    out[14] =
        -(out[2] * joint.position[0] + out[6] * joint.position[1] + out[10] * joint.position[2]);
    return out;
}

void writeU32(std::ofstream &out, uint32_t value) {
    out.write(reinterpret_cast<const char *>(&value), 4);
}

int addView(nlohmann::json &root, size_t offset, size_t length, size_t stride = 0, int target = 0) {
    nlohmann::json view{{"buffer", 0}, {"byteOffset", offset}, {"byteLength", length}};
    if (stride)
        view["byteStride"] = stride;
    if (target)
        view["target"] = target;
    root["bufferViews"].push_back(std::move(view));
    return static_cast<int>(root["bufferViews"].size() - 1);
}

int addAccessor(nlohmann::json &root, int view, size_t count, const char *type, int component,
                size_t offset = 0, bool normalized = false) {
    nlohmann::json a{
        {"bufferView", view}, {"componentType", component}, {"count", count}, {"type", type}};
    if (offset)
        a["byteOffset"] = offset;
    if (normalized)
        a["normalized"] = true;
    root["accessors"].push_back(std::move(a));
    return static_cast<int>(root["accessors"].size() - 1);
}

} // namespace

bool writeCreatureGlb(const CreatureSource &source, unsigned level, const std::string &path,
                      std::string &error) {
    return writeRecipeLevel(source, level, path, nullptr, error);
}

bool writeRecipeLevel(const CreatureSource &source, unsigned level, const std::string &path,
                      const nlohmann::json &provenance, std::string &error) {
    error.clear();
    if (level >= source.levels.size()) {
        error = "level";
        return false;
    }
    if (!checkStructure(source, error)) {
        return false;
    }
    const Level &mesh = source.levels[level];
    if (mesh.vertices.empty() || mesh.indices.empty() || mesh.indices.size() % 3 != 0) {
        error = "mesh";
        return false;
    }
    if (source.joints.empty()) {
        error = "joints";
        return false;
    }

    try {
        Bin bin;
        nlohmann::json root{
            {"asset", {{"version", "2.0"}, {"generator", "RayTrophi Creature Studio"}}},
            {"scene", 0},
            {"scenes", nlohmann::json::array({{{"nodes", {0}}}})},
            {"nodes", nlohmann::json::array()},
            {"meshes", nlohmann::json::array()},
            {"skins", nlohmann::json::array()},
            {"accessors", nlohmann::json::array()},
            {"bufferViews", nlohmann::json::array()},
            {"buffers", nlohmann::json::array()},
            {"materials", nlohmann::json::array()},
            {"images", nlohmann::json::array()},
            {"textures", nlohmann::json::array()},
            {"samplers", nlohmann::json::array()},
            {"animations", nlohmann::json::array()}};

        if (!provenance.is_null()) {
            root["asset"]["extras"] = provenance;
        }
        nlohmann::json primitives = nlohmann::json::array();
        for (const auto &slice : mesh.slices) {
            // The importer creates a surface for every primitive. Export only its used vertices.
            std::vector<uint32_t> remap(mesh.vertices.size(), UINT32_MAX);
            std::vector<uint32_t> indices;
            std::vector<float> positions, normals, uv, uv1, weights;
            std::vector<uint16_t> joints;
            std::array<float, 3> low{}, high{};
            for (size_t i = 0; i < slice.count; ++i) {
                const auto id = mesh.indices[slice.first + i];
                auto &local = remap[id];
                if (local == UINT32_MAX) {
                    local = static_cast<uint32_t>(positions.size() / 3);
                    const auto &v = mesh.vertices[id];
                    for (unsigned k = 0; k < 3; ++k) {
                        low[k] = local ? (std::min)(low[k], v.position[k]) : v.position[k];
                        high[k] = local ? (std::max)(high[k], v.position[k]) : v.position[k];
                    }
                    positions.insert(positions.end(), v.position, v.position + 3);
                    normals.insert(normals.end(), v.normal, v.normal + 3);
                    uv.insert(uv.end(), v.uv, v.uv + 2);
                    uv1.insert(uv1.end(), {v.furMetres, v.lightThrough});
                    joints.insert(joints.end(), v.joint, v.joint + 4);
                    weights.insert(weights.end(), v.weight, v.weight + 4);
                }
                indices.push_back(local);
            }
            auto attribute = [&](const auto &values, const char *type, int format = 5126) {
                const auto offset = bin.add(values.data(), values.size());
                const auto view =
                    addView(root, offset, values.size() * sizeof(values[0]), 0, 34962);
                return addAccessor(root, view, positions.size() / 3, type, format);
            };
            const int pos = attribute(positions, "VEC3");
            root["accessors"][pos]["min"] = low;
            root["accessors"][pos]["max"] = high;
            const int view = addView(root, bin.add(indices.data(), indices.size()),
                                     indices.size() * sizeof(uint32_t), 0, 34963);
            const int idx = addAccessor(root, view, indices.size(), "SCALAR", 5125);
            nlohmann::json attrs;
            attrs["POSITION"] = pos;
            attrs["NORMAL"] = attribute(normals, "VEC3");
            attrs["TEXCOORD_0"] = attribute(uv, "VEC2");
            attrs["TEXCOORD_1"] = attribute(uv1, "VEC2");
            attrs["JOINTS_0"] = attribute(joints, "VEC4", 5123);
            attrs["WEIGHTS_0"] = attribute(weights, "VEC4");
            primitives.push_back(
                {{"attributes", attrs}, {"indices", idx}, {"material", slice.material}});
        }
        root["meshes"].push_back(
            {{"name", "creature_lod" + std::to_string(level)}, {"primitives", primitives}});

        std::vector<int> jointNodes;
        for (const Joint &joint : source.joints) {
            auto node = nlohmann::json{{"name", joint.name},
                                       {"translation", joint.position},
                                       {"rotation", joint.rotation}};
            if (!joint.role.empty()) {
                node["extras"]["role"] = joint.role;
            }
            root["nodes"].push_back(std::move(node));
            jointNodes.push_back(static_cast<int>(root["nodes"].size() - 1));
        }
        for (size_t i = 0; i < source.joints.size(); ++i) {
            if (source.joints[i].parent >= 0)
                root["nodes"][source.joints[i].parent]["children"].push_back(jointNodes[i]);
        }
        std::vector<float> inverse;
        inverse.reserve(source.joints.size() * 16);
        for (const Joint &joint : source.joints) {
            auto m = inverseJoint(joint);
            if (joint.parent >= 0) {
                const auto local = m;
                const auto *parent = inverse.data() + 16 * joint.parent;
                m.fill(0);
                for (int col = 0; col < 4; ++col) {
                    for (int row = 0; row < 4; ++row) {
                        for (int k = 0; k < 4; ++k) {
                            m[col * 4 + row] += local[k * 4 + row] * parent[col * 4 + k];
                        }
                    }
                }
            }
            inverse.insert(inverse.end(), m.begin(), m.end());
        }
        const int ibm = addAccessor(
            root,
            addView(root, bin.add(inverse.data(), inverse.size()), inverse.size() * sizeof(float)),
            source.joints.size(), "MAT4", 5126);
        root["skins"].push_back({{"name", "creature_skin"},
                                 {"joints", jointNodes},
                                 {"inverseBindMatrices", ibm},
                                 {"skeleton", jointNodes.front()}});
        root["nodes"].push_back(
            {{"name", "Creature"}, {"mesh", 0}, {"skin", 0}, {"children", {jointNodes.front()}}});
        root["scenes"][0]["nodes"][0] = static_cast<int>(root["nodes"].size() - 1);

        root["samplers"].push_back(
            {{"magFilter", 9729}, {"minFilter", 9987}, {"wrapS", 10497}, {"wrapT", 10497}});
        for (const SkinMaterial &material : source.materials) {
            nlohmann::json pbr{{"baseColorFactor", material.colour},
                               {"metallicFactor", 0.0f},
                               {"roughnessFactor", material.roughness}};
            if (material.image >= 0 && static_cast<size_t>(material.image) < source.images.size()) {
                std::vector<uint8_t> bytes;
                if (!png(source.images[material.image], bytes)) {
                    error = "images";
                    return false;
                }
                const int view = addView(root, bin.addBytes(bytes), bytes.size());
                root["images"].push_back({{"bufferView", view}, {"mimeType", "image/png"}});
                const int image = static_cast<int>(root["images"].size() - 1);
                root["textures"].push_back({{"sampler", 0}, {"source", image}});
                pbr["baseColorTexture"] = {
                    {"index", static_cast<int>(root["textures"].size() - 1)}};
            }
            nlohmann::json mat{{"name", material.name}, {"pbrMetallicRoughness", pbr}};
            if (material.clear) {
                const bool cards = material.name == "mane_cards" || material.name == "EditableCards";
                mat["alphaMode"] = cards ? "MASK" : "BLEND";
                if (cards) {
                    mat["alphaCutoff"] = .5f;
                }
                mat["doubleSided"] = true;
            }
            root["materials"].push_back(std::move(mat));
        }

        for (const ClipTrack &clip : source.clips) {
            const size_t jointsN = source.joints.size();
            if (!clip.frames || clip.poses.size() != static_cast<size_t>(clip.frames) * jointsN ||
                clip.frames < 1) {
                error = "clips";
                return false;
            }
            const size_t count = size_t(clip.frames) + 1;
            std::vector<float> times(count);
            for (size_t f = 0; f < clip.frames; ++f) {
                times[f] = clip.seconds * (float(f) / clip.frames);
            }
            times.back() = clip.seconds;
            const int timeAcc = addAccessor(
                root,
                addView(root, bin.add(times.data(), times.size()), times.size() * sizeof(float)),
                count, "SCALAR", 5126);
            root["accessors"][timeAcc]["min"] = {0.f};
            root["accessors"][timeAcc]["max"] = {clip.seconds};
            nlohmann::json samplers = nlohmann::json::array(), channels = nlohmann::json::array();
            for (size_t j = 0; j < jointsN; ++j) {
                std::vector<float> t, r, s;
                t.reserve(clip.frames * 3);
                r.reserve(clip.frames * 4);
                s.reserve(clip.frames * 3);
                for (size_t f = 0; f < count; ++f) {
                    const auto &p = clip.poses[(f % clip.frames) * jointsN + j];
                    t.insert(t.end(), p.position, p.position + 3);
                    r.insert(r.end(), p.rotation, p.rotation + 4);
                    s.insert(s.end(), p.scale, p.scale + 3);
                }
                const int ta = addAccessor(
                    root, addView(root, bin.add(t.data(), t.size()), t.size() * sizeof(float)),
                    count, "VEC3", 5126);
                const int ra = addAccessor(
                    root, addView(root, bin.add(r.data(), r.size()), r.size() * sizeof(float)),
                    count, "VEC4", 5126);
                const int sa = addAccessor(
                    root, addView(root, bin.add(s.data(), s.size()), s.size() * sizeof(float)),
                    count, "VEC3", 5126);
                const int ti = static_cast<int>(samplers.size());
                samplers.push_back(
                    {{"input", timeAcc}, {"output", ta}, {"interpolation", "LINEAR"}});
                channels.push_back(
                    {{"sampler", ti},
                     {"target", {{"node", jointNodes[j]}, {"path", "translation"}}}});
                const int ri = static_cast<int>(samplers.size());
                samplers.push_back(
                    {{"input", timeAcc}, {"output", ra}, {"interpolation", "LINEAR"}});
                channels.push_back(
                    {{"sampler", ri}, {"target", {{"node", jointNodes[j]}, {"path", "rotation"}}}});
                const int si = static_cast<int>(samplers.size());
                samplers.push_back(
                    {{"input", timeAcc}, {"output", sa}, {"interpolation", "LINEAR"}});
                channels.push_back(
                    {{"sampler", si}, {"target", {{"node", jointNodes[j]}, {"path", "scale"}}}});
            }
            root["animations"].push_back({{"name", clipNames[static_cast<size_t>(clip.clip)]},
                                          {"samplers", samplers},
                                          {"channels", channels}});
        }

        if (root["images"].empty()) {
            root.erase("images");
            root.erase("textures");
            root.erase("samplers");
        }
        root["buffers"][0]["byteLength"] = bin.bytes.size();
        std::string json = root.dump(-1, ' ', false, nlohmann::json::error_handler_t::strict);
        json.resize((json.size() + 3) & ~size_t(3), ' ');
        bin.align();
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
            error = "path";
            return false;
        }
        writeU32(out, 0x46546C67);
        writeU32(out, 2);
        writeU32(out, 12 + 8 + json.size() + 8 + bin.bytes.size());
        writeU32(out, json.size());
        writeU32(out, 0x4E4F534A);
        out.write(json.data(), json.size());
        writeU32(out, bin.bytes.size());
        writeU32(out, 0x004E4942);
        out.write(reinterpret_cast<const char *>(bin.bytes.data()), bin.bytes.size());
        out.close();
        if (!out) {
            error = "write";
            return false;
        }
        return true;
    } catch (...) {
        error = "serialization";
        return false;
    }
}

} // namespace Fauna::Authoring
