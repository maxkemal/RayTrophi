#include "PlayerTextureBin.h"

#include "Backend/WetPaintTexturePolicy.h"
#include "TextureCacheStore.h"
#include "globals.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>

namespace PlayerTextureBin {
namespace {
namespace Store = TextureCacheStore;
constexpr char magic[] = "RTDDS001";
constexpr size_t digestSize = 32;

struct Variant {
    TextureType role;
    DXGI_FORMAT format;
    uint32_t channel;
    const uint8_t* blocks;
    size_t length;
};

struct Record {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t flags = 0;
    std::vector<Variant> variants;
};

uint32_t word(const uint8_t* p) {
    uint32_t result;
    std::memcpy(&result, p, sizeof(result));
    return result;
}

void append(std::vector<uint8_t>& bytes, uint32_t value) {
    const auto* p = reinterpret_cast<const uint8_t*>(&value);
    bytes.insert(bytes.end(), p, p + sizeof(value));
}

DXGI_FORMAT formatFor(TextureType role) {
    switch (role) {
        case TextureType::Albedo: return DXGI_FORMAT_BC7_UNORM_SRGB;
        case TextureType::Emission: return DXGI_FORMAT_BC7_UNORM;
        case TextureType::Normal: return DXGI_FORMAT_BC5_UNORM;
        case TextureType::Roughness:
        case TextureType::Metallic:
        case TextureType::Opacity:
        case TextureType::Transmission:
        case TextureType::Specular:
        case TextureType::AO: return DXGI_FORMAT_BC4_UNORM;
        default: return DXGI_FORMAT_UNKNOWN;
    }
}

bool parse(const char* data, size_t size, Record& out, bool verifyDigest) {
    if (!matches(data, size) || size < 24 + digestSize || size > INT_MAX) {
        return false;
    }
    const auto* start = reinterpret_cast<const uint8_t*>(data);
    const auto* end = start + size - digestSize;
    if (verifyDigest) {
        Store::Sha256 hash;
        hash.add(start, size - digestSize);
        const auto digest = hash.finishBytes();
        if (std::memcmp(digest.data(), end, digestSize) != 0) {
            return false;
        }
    }
    out.width = word(start + 8);
    out.height = word(start + 12);
    out.flags = word(start + 16);
    const auto count = word(start + 20);
    if (!count || count > 9 || out.flags > 3) {
        return false;
    }
    const uint8_t* p = start + 24;
    uint32_t seen = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (end - p < 16) {
            return false;
        }
        const auto code = word(p);
        const auto role = static_cast<TextureType>(code);
        const auto format = formatFor(role);
        const auto channel = word(p + 8);
        const auto length = word(p + 12);
        if (code == 0 || code > 9 || (seen & (1u << code)) ||
            word(p + 4) != uint32_t(format) || channel > 3) {
            return false;
        }
        seen |= 1u << code;
        const bool gray = (out.flags & 2) != 0;
        const uint32_t expectedChannel = role == TextureType::Opacity && (out.flags & 1) ? 3 :
            role == TextureType::Roughness && !gray ? 1 :
            role == TextureType::Metallic && !gray ? 2 : 0;
        if (channel != expectedChannel) {
            return false;
        }
        p += 16;
        if (length < 128 || length > size_t(end - p)) {
            return false;
        }
        DirectX::TexMetadata meta{};
        const auto chain = TextureBcMip::layout(out.width, out.height, format);
        const size_t header = word(p + 84) == 0x30315844 ? 148 : 128;
        if (!chain.count || length != header + chain.bytes ||
            FAILED(DirectX::GetMetadataFromDDSMemory(
                p, length, DirectX::DDS_FLAGS_NONE, meta)) ||
            meta.format != format || meta.width != out.width || meta.height != out.height ||
            meta.mipLevels != chain.count || meta.dimension != DirectX::TEX_DIMENSION_TEXTURE2D ||
            meta.arraySize != 1 || meta.depth != 1 || meta.IsCubemap()) {
            return false;
        }
        out.variants.push_back({role, format, channel, p + header, length - header});
        p += length;
    }
    return p == end;
}

// Texture owns the compressed bytes past the lifetime of the project mapping.
// No change to the shared Texture layout, no process-wide ownership of payloads.
struct PackedTexture;
struct Registry {
    std::mutex mutex;
    std::unordered_map<uint64_t, std::weak_ptr<PackedTexture>> textures;
};

Registry& registry() {
    static auto* instance = new Registry;
    return *instance;
}

struct PackedTexture final : Texture {
    using Texture::Texture;
    std::vector<uint8_t> blocks;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    ~PackedTexture() {
        auto& index = registry();
        std::lock_guard<std::mutex> lock(index.mutex);
        index.textures.erase(m_uid);
    }
};

// Existing CPU consumers, unsupported BC devices and scaled uploads need base
// pixels. Decode only level zero. The Vulkan path uses the original BC chain.
bool restorePixels(PackedTexture& tex, const Variant& v) {
    const auto linear = v.format == DXGI_FORMAT_BC7_UNORM_SRGB
        ? DXGI_FORMAT_BC7_UNORM : v.format;
    const size_t pitch = ((size_t(tex.width) + 3) / 4) *
                         (linear == DXGI_FORMAT_BC4_UNORM ? 8 : 16);
    const DirectX::Image base{size_t(tex.width), size_t(tex.height), linear, pitch,
                              pitch * ((tex.height + 3) / 4), tex.blocks.data()};
    DirectX::ScratchImage pixels;
    if (FAILED(DirectX::Decompress(base, DXGI_FORMAT_R8G8B8A8_UNORM, pixels))) {
        return false;
    }
    const auto* image = pixels.GetImage(0, 0, 0);
    if (!image) {
        return false;
    }
    for (int y = 0; y < tex.height; ++y) {
        const auto* row = image->pixels + y * image->rowPitch;
        auto* dst = tex.pixels.data() + size_t(y) * tex.width;
        for (int x = 0; x < tex.width; ++x) {
            const auto* src = row + x * 4;
            if (linear == DXGI_FORMAT_BC4_UNORM) {
                dst[x] = CompactVec4(src[0], src[0], src[0], v.channel == 3 ? src[0] : 255);
            } else if (linear == DXGI_FORMAT_BC5_UNORM) {
                const float nx = src[0] / 127.5f - 1.f;
                const float ny = src[1] / 127.5f - 1.f;
                const float nz = std::sqrt((std::max)(0.f, 1.f - nx * nx - ny * ny));
                dst[x] = CompactVec4(src[0], src[1], uint8_t(nz * 127.5f + 128.f), 255);
            } else {
                dst[x] = CompactVec4(src[0], src[1], src[2], src[3]);
            }
        }
    }
    return true;
}
} // namespace

bool matches(const char* data, size_t size) {
    return data && size >= 8 && std::memcmp(data, magic, 8) == 0;
}

std::vector<uint8_t> pack(const Texture& source, const std::set<TextureType>& roles) {
    if (roles.empty() || roles.count(TextureType::Unknown) ||
        !Backend::allowCompactPaintTexture(&source) || source.is_hdr) {
        return {};
    }
    std::vector<uint8_t> out(magic, magic + 8);
    append(out, source.width);
    append(out, source.height);
    append(out, (source.has_alpha ? 1u : 0u) | (source.is_gray_scale ? 2u : 0u));
    append(out, uint32_t(roles.size()));
    for (auto role : roles) {
        const auto format = formatFor(role);
        const auto plan = buildTextureCompressionPlan(&source, role);
        const bool srgb = format == DXGI_FORMAT_BC7_UNORM_SRGB;
        const auto key = Store::key(source, role, srgb, plan, format);
        if (key.empty()) {
            return {};
        }
        const auto path = Store::object(key);
        if (!TextureBcMip::validFile(path, source.width, source.height, format)) {
            return {};
        }
        std::ifstream receipt(Store::receipt(path), std::ios::binary);
        std::string expected(64, '\0');
        if (!receipt.read(expected.data(), 64) || receipt.peek() != EOF) {
            return {};
        }
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto length = std::streamoff(file.tellg());
        if (length <= 0 || length > INT_MAX || out.size() + length + 48 > INT_MAX) {
            return {};
        }
        append(out, uint32_t(role));
        append(out, uint32_t(format));
        append(out, plan.sourceChannel);
        append(out, uint32_t(length));
        const size_t pos = out.size();
        out.resize(pos + size_t(length));
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(out.data() + pos), length)) {
            return {};
        }
        Store::Sha256 check;
        check.add(key.data(), key.size());
        check.add(out.data() + pos, size_t(length));
        if (check.finish() != expected) {
            return {};
        }
    }
    Store::Sha256 hash;
    hash.add(out.data(), out.size());
    const auto digest = hash.finishBytes();
    out.insert(out.end(), digest.begin(), digest.end());
    Record record;
    if (!parse(reinterpret_cast<const char*>(out.data()), out.size(), record, false)) {
        return {};
    }
    return out;
}

bool validate(const nlohmann::json& shared, const char* bin, size_t length) {
    try {
        if (!bin || !shared.contains("textures") || !shared["textures"].is_array()) {
            return false;
        }
        size_t count = 0;
        std::set<std::string> names;
        std::map<uint64_t, uint64_t> ranges;
        for (const auto& entry : shared["textures"]) {
            if (!entry.is_object() || !entry.contains("offset") || !entry.contains("size") ||
                !entry.contains("mode") || entry["mode"] != "embed" ||
                !entry.contains("original_name") || !entry["original_name"].is_string() ||
                !entry["offset"].is_number_unsigned() || !entry["size"].is_number_unsigned()) {
                return false;
            }
            const auto name = entry["original_name"].get<std::string>();
            if (name.empty() || !names.insert(name).second) {
                return false;
            }
            const auto offset = entry["offset"].get<uint64_t>();
            const auto size = entry["size"].get<uint64_t>();
            if (offset > length || !size || size > length - offset || size > INT_MAX) {
                return false;
            }
            const auto range = ranges.emplace(offset, size);
            if (range.first->second != size) {
                return false;
            }
            const auto* data = bin + offset;
            const bool packed = entry.contains("format") && entry["format"] == ".rtdds";
            if (packed != matches(data, size)) {
                return false;
            }
            if (packed) {
                Record record;
                if (!parse(data, size, record, true) || !entry.contains("width") ||
                    !entry.contains("height") || entry["width"] != record.width ||
                    entry["height"] != record.height) {
                    return false;
                }
                ++count;
            }
        }
        if (!count) {
            return false;
        }
        uint64_t cursor = ranges.begin()->first;
        for (const auto& [offset, size] : ranges) {
            if (offset != cursor) {
                return false;
            }
            cursor += size;
        }
        if (cursor != length) {
            return false;
        }
        SCENE_LOG_INFO("[Player] Verified embedded DDS records: " + std::to_string(count));
        return true;
    } catch (const std::exception& e) {
        SCENE_LOG_ERROR(std::string("[Player] Embedded DDS validation failed: ") + e.what());
        return false;
    }
}

std::shared_ptr<Texture> decode(const char* data, size_t size, TextureType type,
                                const std::string& name) {
    Record record;
    if (!parse(data, size, record, false)) {
        return {};
    }
    for (const auto& variant : record.variants) {
        if (variant.role != type) {
            continue;
        }
        auto texture = std::make_shared<PackedTexture>(name, int(record.width),
                                                       int(record.height), type);
        texture->has_alpha = (record.flags & 1) != 0;
        texture->is_gray_scale = (record.flags & 2) != 0;
        texture->is_srgb = variant.format == DXGI_FORMAT_BC7_UNORM_SRGB;
        texture->format = variant.format;
        texture->blocks.assign(variant.blocks, variant.blocks + variant.length);
        if (!restorePixels(*texture, variant)) {
            return {};
        }
        auto& index = registry();
        std::lock_guard<std::mutex> lock(index.mutex);
        index.textures[texture->m_uid] = texture;
        return texture;
    }
    SCENE_LOG_ERROR("[Player] Missing DDS role for " + name);
    return {};
}

bool resolve(const Texture& tex, TextureType type, bool srgb,
             std::optional<TextureCompressedCacheCandidate>& candidate) {
    std::shared_ptr<PackedTexture> owner;
    {
        auto& index = registry();
        std::lock_guard<std::mutex> lock(index.mutex);
        const auto it = index.textures.find(tex.m_uid);
        if (it == index.textures.end()) {
            return false;
        }
        owner = it->second.lock();
    }
    if (owner && owner.get() == &tex && !tex.isSaveDirty() &&
        owner->type == type && owner->is_srgb == srgb && owner->format == formatFor(type)) {
        TextureCompressedCacheCandidate result;
        result.target = buildTextureCompressionPlan(&tex, type).preferredTarget;
        result.srgb = srgb;
        result.embeddedBlocks = std::shared_ptr<const std::vector<uint8_t>>(owner, &owner->blocks);
        candidate = std::move(result);
    }
    return true;
}
} // namespace PlayerTextureBin
