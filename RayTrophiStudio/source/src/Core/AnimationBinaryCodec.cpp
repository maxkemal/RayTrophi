#include "Core/AnimationBinaryCodec.h"

#include "Animation/RigIKTimeline.h"
#include "miniz.h"
#include "scene_data.h"

#include <cstdint>
#include <cstring>
#include <limits>

namespace RayTrophi::Core {

namespace {

constexpr char kRtanMagic[4] = {'R', 'T', 'A', 'N'};
constexpr uint32_t kRtanVersion = 1;
constexpr size_t kMaxUncompressedRtanBytes = 512ull * 1024ull * 1024ull;

struct ByteWriter {
    std::vector<uint8_t> buf;

    void writeBytes(const void* src, size_t n) {
        if (n == 0) {
            return;
        }
        const size_t old_size = buf.size();
        buf.resize(old_size + n);
        std::memcpy(buf.data() + old_size, src, n);
    }

    template <typename T>
    void writePod(const T& v) {
        writeBytes(&v, sizeof(T));
    }

    void writeString(const std::string& s) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        writePod(len);
        if (len > 0) {
            writeBytes(s.data(), len);
        }
    }
};

struct ByteReader {
    const uint8_t* ptr = nullptr;
    size_t size = 0;
    size_t pos = 0;

    bool readBytes(void* dst, size_t n) {
        if (n > size - pos) {
            return false;
        }
        if (n > 0) {
            std::memcpy(dst, ptr + pos, n);
            pos += n;
        }
        return true;
    }

    template <typename T>
    bool readPod(T& out) {
        return readBytes(&out, sizeof(T));
    }

    bool readString(std::string& out) {
        uint32_t len = 0;
        if (!readPod(len)) {
            return false;
        }
        if (len > size - pos) {
            return false;
        }
        out.assign(reinterpret_cast<const char*>(ptr + pos), len);
        pos += len;
        return true;
    }
};

void writeVecKeyMap(ByteWriter& w,
                    const std::map<std::string, RayTrophi::VectorKeys>& key_map) {
    w.writePod(static_cast<uint32_t>(key_map.size()));
    for (const auto& [bone_name, keys] : key_map) {
        w.writeString(bone_name);
        w.writePod(static_cast<uint32_t>(keys.size()));
        for (const auto& k : keys) {
            w.writePod(k.time);
            w.writePod(static_cast<float>(k.value.x));
            w.writePod(static_cast<float>(k.value.y));
            w.writePod(static_cast<float>(k.value.z));
        }
    }
}

void writeQuatKeyMap(ByteWriter& w,
                     const std::map<std::string, RayTrophi::QuatKeys>& key_map) {
    w.writePod(static_cast<uint32_t>(key_map.size()));
    for (const auto& [bone_name, keys] : key_map) {
        w.writeString(bone_name);
        w.writePod(static_cast<uint32_t>(keys.size()));
        for (const auto& k : keys) {
            w.writePod(k.time);
            w.writePod(static_cast<float>(k.value.w));
            w.writePod(static_cast<float>(k.value.x));
            w.writePod(static_cast<float>(k.value.y));
            w.writePod(static_cast<float>(k.value.z));
        }
    }
}

bool readVecKeyMap(ByteReader& r,
                   std::map<std::string, RayTrophi::VectorKeys>& out_map) {
    uint32_t bone_count = 0;
    if (!r.readPod(bone_count)) {
        return false;
    }
    for (uint32_t b = 0; b < bone_count; ++b) {
        std::string bone_name;
        uint32_t key_count = 0;
        if (!r.readString(bone_name) || !r.readPod(key_count)) {
            return false;
        }
        const size_t bytes_needed = static_cast<size_t>(key_count) * (sizeof(double) + 3 * sizeof(float));
        if (bytes_needed > r.size - r.pos) {
            return false;
        }
        RayTrophi::VectorKeys keys;
        keys.reserve(key_count);
        for (uint32_t k = 0; k < key_count; ++k) {
            double t = 0.0;
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
            if (!r.readPod(t) || !r.readPod(x) || !r.readPod(y) || !r.readPod(z)) {
                return false;
            }
            keys.emplace_back(t, Vec3(x, y, z));
        }
        out_map.emplace(std::move(bone_name), std::move(keys));
    }
    return true;
}

bool readQuatKeyMap(ByteReader& r,
                    std::map<std::string, RayTrophi::QuatKeys>& out_map) {
    uint32_t bone_count = 0;
    if (!r.readPod(bone_count)) {
        return false;
    }
    for (uint32_t b = 0; b < bone_count; ++b) {
        std::string bone_name;
        uint32_t key_count = 0;
        if (!r.readString(bone_name) || !r.readPod(key_count)) {
            return false;
        }
        const size_t bytes_needed = static_cast<size_t>(key_count) * (sizeof(double) + 4 * sizeof(float));
        if (bytes_needed > r.size - r.pos) {
            return false;
        }
        RayTrophi::QuatKeys keys;
        keys.reserve(key_count);
        for (uint32_t k = 0; k < key_count; ++k) {
            double t = 0.0;
            float w = 1.0f;
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
            if (!r.readPod(t) || !r.readPod(w) || !r.readPod(x) || !r.readPod(y) ||
                !r.readPod(z)) {
                return false;
            }
            keys.emplace_back(t, Quaternion(w, x, y, z));
        }
        out_map.emplace(std::move(bone_name), std::move(keys));
    }
    return true;
}

double sjsonDoubleOr(simdjson::dom::object obj, const char* key, double fallback) {
    simdjson::dom::element el;
    if (obj[key].get(el)) {
        return fallback;
    }
    switch (el.type()) {
        case simdjson::dom::element_type::DOUBLE: {
            double v = fallback;
            return el.get(v) ? fallback : v;
        }
        case simdjson::dom::element_type::INT64: {
            int64_t v = 0;
            return el.get(v) ? fallback : static_cast<double>(v);
        }
        case simdjson::dom::element_type::UINT64: {
            uint64_t v = 0;
            return el.get(v) ? fallback : static_cast<double>(v);
        }
        default:
            return fallback;
    }
}

int sjsonIntOr(simdjson::dom::object obj, const char* key, int fallback) {
    simdjson::dom::element el;
    if (obj[key].get(el)) {
        return fallback;
    }
    if (el.type() == simdjson::dom::element_type::INT64) {
        int64_t v = fallback;
        return el.get(v) ? fallback : static_cast<int>(v);
    }
    if (el.type() == simdjson::dom::element_type::UINT64) {
        uint64_t v = 0;
        return el.get(v) ? fallback : static_cast<int>(v);
    }
    if (el.type() == simdjson::dom::element_type::DOUBLE) {
        double v = fallback;
        return el.get(v) ? fallback : static_cast<int>(v);
    }
    return fallback;
}

std::string sjsonStringOr(simdjson::dom::object obj,
                          const char* key,
                          const char* fallback = "") {
    std::string_view sv;
    if (!obj[key].get(sv)) {
        return std::string(sv);
    }
    return std::string(fallback);
}

bool sjsonBoolOr(simdjson::dom::object obj, const char* key, bool fallback) {
    bool v = fallback;
    if (!obj[key].get(v)) {
        return v;
    }
    return fallback;
}

uint64_t sjsonUint64Or(simdjson::dom::object obj, const char* key, uint64_t fallback) {
    simdjson::dom::element el;
    if (obj[key].get(el)) {
        return fallback;
    }
    if (el.type() == simdjson::dom::element_type::UINT64) {
        uint64_t v = fallback;
        return el.get(v) ? fallback : v;
    }
    if (el.type() == simdjson::dom::element_type::INT64) {
        int64_t v = 0;
        if (!el.get(v) && v >= 0) {
            return static_cast<uint64_t>(v);
        }
    }
    return fallback;
}

} // namespace

bool writeAnimationDataListBinary(
    std::ostream& bin_out,
    const std::vector<std::shared_ptr<AnimationData>>& animation_list,
    nlohmann::json& out_meta,
    std::string& out_error) {
    if (!bin_out.good()) {
        out_error = "Binary output stream is not writable for animationDataList.";
        return false;
    }

    uint32_t valid_count = 0;
    size_t estimated_bytes = 64;
    for (const auto& anim : animation_list) {
        if (!anim) {
            continue;
        }
        ++valid_count;
        estimated_bytes += 128 + anim->name.size() + anim->modelName.size();
        for (const auto& [b, ks] : anim->positionKeys) {
            estimated_bytes += 8 + b.size() + ks.size() * 20;
        }
        for (const auto& [b, ks] : anim->rotationKeys) {
            estimated_bytes += 8 + b.size() + ks.size() * 24;
        }
        for (const auto& [b, ks] : anim->scalingKeys) {
            estimated_bytes += 8 + b.size() + ks.size() * 20;
        }
    }

    ByteWriter writer;
    writer.buf.reserve(estimated_bytes);
    writer.writeBytes(kRtanMagic, sizeof(kRtanMagic));
    writer.writePod(kRtanVersion);
    writer.writePod(valid_count);

    for (const auto& anim : animation_list) {
        if (!anim) {
            continue;
        }
        writer.writeString(anim->name);
        writer.writeString(anim->modelName);
        writer.writePod(static_cast<uint8_t>(anim->rigAuthoring ? 1 : 0));
        writer.writePod(anim->duration);
        writer.writePod(anim->ticksPerSecond);
        writer.writePod(static_cast<int32_t>(anim->startFrame));
        writer.writePod(static_cast<int32_t>(anim->endFrame));

        const std::string ik_json =
            RigAuthoring::serializeIKChannels(anim->ikChannels).dump();
        writer.writeString(ik_json);

        writeVecKeyMap(writer, anim->positionKeys);
        writeQuatKeyMap(writer, anim->rotationKeys);
        writeVecKeyMap(writer, anim->scalingKeys);
    }

    const size_t raw_size = writer.buf.size();
    const uint8_t* payload_ptr = writer.buf.data();
    size_t payload_size = raw_size;
    std::string compression = "none";

    std::vector<uint8_t> compressed;
    if (raw_size >= 256 &&
        raw_size <= static_cast<size_t>((std::numeric_limits<mz_ulong>::max)())) {
        const mz_ulong src_len = static_cast<mz_ulong>(raw_size);
        mz_ulong dst_len = mz_compressBound(src_len);
        compressed.resize(static_cast<size_t>(dst_len));
        const int zres = mz_compress2(
            compressed.data(),
            &dst_len,
            writer.buf.data(),
            src_len,
            MZ_BEST_SPEED);
        if (zres == MZ_OK && static_cast<size_t>(dst_len) < raw_size) {
            compressed.resize(static_cast<size_t>(dst_len));
            payload_ptr = compressed.data();
            payload_size = compressed.size();
            compression = "zlib";
        }
    }

    const std::streampos start_pos = bin_out.tellp();
    if (start_pos < 0) {
        out_error = "Failed to query binary stream offset for animationDataList.";
        return false;
    }

    bin_out.write(
        reinterpret_cast<const char*>(payload_ptr),
        static_cast<std::streamsize>(payload_size));
    if (!bin_out.good()) {
        out_error = "Failed to write animationDataList binary chunk.";
        return false;
    }

    out_meta = {
        {"version", static_cast<int>(kRtanVersion)},
        {"offset", static_cast<uint64_t>(start_pos)},
        {"compressed_size", static_cast<uint64_t>(payload_size)},
        {"uncompressed_size", static_cast<uint64_t>(raw_size)},
        {"compression", compression},
        {"clip_count", static_cast<uint64_t>(valid_count)},
    };
    return true;
}

bool readAnimationDataListBinary(
    const char* mapped_bin_data,
    size_t mapped_bin_size,
    std::istream& bin_in,
    const simdjson::dom::object& meta_obj,
    const SceneData& scene,
    std::vector<std::shared_ptr<AnimationData>>& out_list,
    std::string& out_error) {
    const uint64_t version = sjsonUint64Or(meta_obj, "version", 0);
    if (version != kRtanVersion) {
        out_error = "Unsupported animationDataListBinary version: " + std::to_string(version);
        return false;
    }

    const uint64_t offset = sjsonUint64Or(meta_obj, "offset", 0);
    const uint64_t compressed_size = sjsonUint64Or(meta_obj, "compressed_size", 0);
    const uint64_t uncompressed_size = sjsonUint64Or(meta_obj, "uncompressed_size", 0);
    const std::string compression = sjsonStringOr(meta_obj, "compression", "none");

    if (compressed_size == 0 || uncompressed_size == 0 ||
        uncompressed_size > kMaxUncompressedRtanBytes) {
        out_error = "Invalid animationDataListBinary chunk sizes.";
        return false;
    }

    std::vector<uint8_t> stream_buf;
    const uint8_t* chunk_ptr = nullptr;

    if (mapped_bin_data != nullptr &&
        offset <= mapped_bin_size &&
        compressed_size <= mapped_bin_size - offset) {
        chunk_ptr = reinterpret_cast<const uint8_t*>(mapped_bin_data + offset);
    } else {
        bin_in.clear();
        bin_in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!bin_in.good()) {
            out_error = "Failed to seek to animationDataListBinary offset.";
            return false;
        }
        stream_buf.resize(static_cast<size_t>(compressed_size));
        bin_in.read(
            reinterpret_cast<char*>(stream_buf.data()),
            static_cast<std::streamsize>(compressed_size));
        if (!bin_in.good() &&
            static_cast<uint64_t>(bin_in.gcount()) != compressed_size) {
            out_error = "Failed to read animationDataListBinary bytes from stream.";
            return false;
        }
        chunk_ptr = stream_buf.data();
    }

    std::vector<uint8_t> inflated;
    const uint8_t* raw_ptr = chunk_ptr;
    size_t raw_size = static_cast<size_t>(compressed_size);

    if (compression == "zlib") {
        inflated.resize(static_cast<size_t>(uncompressed_size));
        mz_ulong dst_len = static_cast<mz_ulong>(uncompressed_size);
        const int zres = mz_uncompress(
            inflated.data(),
            &dst_len,
            chunk_ptr,
            static_cast<mz_ulong>(compressed_size));
        if (zres != MZ_OK || static_cast<uint64_t>(dst_len) != uncompressed_size) {
            out_error = "Failed to decompress animationDataListBinary chunk (miniz status=" +
                        std::to_string(zres) + ").";
            return false;
        }
        raw_ptr = inflated.data();
        raw_size = static_cast<size_t>(dst_len);
    } else if (compression != "none") {
        out_error = "Unsupported animationDataListBinary compression: " + compression;
        return false;
    }

    ByteReader reader{raw_ptr, raw_size, 0};
    char magic[4] = {};
    uint32_t chunk_version = 0;
    uint32_t clip_count = 0;
    if (!reader.readBytes(magic, sizeof(magic)) ||
        std::memcmp(magic, kRtanMagic, sizeof(kRtanMagic)) != 0 ||
        !reader.readPod(chunk_version) ||
        chunk_version != kRtanVersion ||
        !reader.readPod(clip_count)) {
        out_error = "Corrupt animationDataListBinary header.";
        return false;
    }

    out_list.clear();
    out_list.reserve(clip_count);

    for (uint32_t i = 0; i < clip_count; ++i) {
        auto anim = std::make_shared<AnimationData>();
        uint8_t rig_authoring = 0;
        int32_t start_frame = 0;
        int32_t end_frame = 0;
        std::string ik_json;

        if (!reader.readString(anim->name) ||
            !reader.readString(anim->modelName) ||
            !reader.readPod(rig_authoring) ||
            !reader.readPod(anim->duration) ||
            !reader.readPod(anim->ticksPerSecond) ||
            !reader.readPod(start_frame) ||
            !reader.readPod(end_frame) ||
            !reader.readString(ik_json)) {
            out_error = "Truncated animationDataListBinary clip header at index " +
                        std::to_string(i);
            return false;
        }

        anim->rigAuthoring = (rig_authoring != 0);
        anim->startFrame = static_cast<int>(start_frame);
        anim->endFrame = static_cast<int>(end_frame);

        if (!ik_json.empty()) {
            nlohmann::json parsed = nlohmann::json::parse(ik_json, nullptr, false);
            if (parsed.is_discarded()) {
                out_error = "Invalid IK channels JSON in binary clip: " + anim->name;
                return false;
            }
            std::string ik_err;
            if (!RigAuthoring::deserializeIKChannels(parsed, anim->ikChannels, ik_err)) {
                out_error = ik_err;
                return false;
            }
        }

        if (!readVecKeyMap(reader, anim->positionKeys) ||
            !readQuatKeyMap(reader, anim->rotationKeys) ||
            !readVecKeyMap(reader, anim->scalingKeys)) {
            out_error = "Truncated keyframe payload in binary clip: " + anim->name;
            return false;
        }

        std::string val_err;
        if (!RigAuthoring::validateIKClipChannels(scene, *anim, val_err)) {
            out_error = val_err;
            return false;
        }

        out_list.push_back(std::move(anim));
    }

    return true;
}

bool readAnimationDataListLegacySimdJson(
    const simdjson::dom::array& adl_arr,
    const SceneData& scene,
    std::vector<std::shared_ptr<AnimationData>>& out_list,
    std::string& out_error) {
    out_list.clear();
    out_list.reserve(adl_arr.size());

    for (simdjson::dom::element clip_el : adl_arr) {
        simdjson::dom::object j_anim;
        if (clip_el.get(j_anim)) {
            continue;
        }

        auto anim = std::make_shared<AnimationData>();
        anim->name = sjsonStringOr(j_anim, "name");
        anim->modelName = sjsonStringOr(j_anim, "modelName");
        anim->rigAuthoring = sjsonBoolOr(j_anim, "rigAuthoring", false);
        anim->duration = sjsonDoubleOr(j_anim, "duration", 0.0);
        anim->ticksPerSecond = sjsonDoubleOr(j_anim, "ticksPerSecond", 24.0);
        anim->startFrame = sjsonIntOr(j_anim, "startFrame", 0);
        anim->endFrame = sjsonIntOr(j_anim, "endFrame", 0);

        simdjson::dom::element ik_el;
        if (!j_anim["ikChannels"].get(ik_el)) {
            const std::string ik_str(simdjson::minify(ik_el));
            nlohmann::json j_ik = nlohmann::json::parse(ik_str, nullptr, false);
            if (!j_ik.is_discarded()) {
                std::string ik_err;
                if (!RigAuthoring::deserializeIKChannels(j_ik, anim->ikChannels, ik_err)) {
                    out_error = ik_err;
                    return false;
                }
            }
        }

        simdjson::dom::object pos_obj;
        if (!j_anim["positionKeys"].get(pos_obj)) {
            for (auto [node_name_sv, keys_el] : pos_obj) {
                simdjson::dom::array keys_arr;
                if (keys_el.get(keys_arr)) {
                    continue;
                }
                RayTrophi::VectorKeys keys;
                keys.reserve(keys_arr.size());
                for (simdjson::dom::element k_el : keys_arr) {
                    simdjson::dom::object k_obj;
                    if (k_el.get(k_obj)) {
                        continue;
                    }
                    keys.emplace_back(
                        sjsonDoubleOr(k_obj, "time", 0.0),
                        Vec3(static_cast<float>(sjsonDoubleOr(k_obj, "x", 0.0)),
                             static_cast<float>(sjsonDoubleOr(k_obj, "y", 0.0)),
                             static_cast<float>(sjsonDoubleOr(k_obj, "z", 0.0))));
                }
                anim->positionKeys.emplace(std::string(node_name_sv), std::move(keys));
            }
        }

        simdjson::dom::object rot_obj;
        if (!j_anim["rotationKeys"].get(rot_obj)) {
            for (auto [node_name_sv, keys_el] : rot_obj) {
                simdjson::dom::array keys_arr;
                if (keys_el.get(keys_arr)) {
                    continue;
                }
                RayTrophi::QuatKeys keys;
                keys.reserve(keys_arr.size());
                for (simdjson::dom::element k_el : keys_arr) {
                    simdjson::dom::object k_obj;
                    if (k_el.get(k_obj)) {
                        continue;
                    }
                    keys.emplace_back(
                        sjsonDoubleOr(k_obj, "time", 0.0),
                        Quaternion(static_cast<float>(sjsonDoubleOr(k_obj, "w", 1.0)),
                                   static_cast<float>(sjsonDoubleOr(k_obj, "x", 0.0)),
                                   static_cast<float>(sjsonDoubleOr(k_obj, "y", 0.0)),
                                   static_cast<float>(sjsonDoubleOr(k_obj, "z", 0.0))));
                }
                anim->rotationKeys.emplace(std::string(node_name_sv), std::move(keys));
            }
        }

        simdjson::dom::object scl_obj;
        if (!j_anim["scalingKeys"].get(scl_obj)) {
            for (auto [node_name_sv, keys_el] : scl_obj) {
                simdjson::dom::array keys_arr;
                if (keys_el.get(keys_arr)) {
                    continue;
                }
                RayTrophi::VectorKeys keys;
                keys.reserve(keys_arr.size());
                for (simdjson::dom::element k_el : keys_arr) {
                    simdjson::dom::object k_obj;
                    if (k_el.get(k_obj)) {
                        continue;
                    }
                    keys.emplace_back(
                        sjsonDoubleOr(k_obj, "time", 0.0),
                        Vec3(static_cast<float>(sjsonDoubleOr(k_obj, "x", 1.0)),
                             static_cast<float>(sjsonDoubleOr(k_obj, "y", 1.0)),
                             static_cast<float>(sjsonDoubleOr(k_obj, "z", 1.0))));
                }
                anim->scalingKeys.emplace(std::string(node_name_sv), std::move(keys));
            }
        }

        std::string val_err;
        if (!RigAuthoring::validateIKClipChannels(scene, *anim, val_err)) {
            out_error = val_err;
            return false;
        }

        out_list.push_back(std::move(anim));
    }

    return true;
}

} // namespace RayTrophi::Core
