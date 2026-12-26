#include "CreatureBakeCache.h"
#include "CreatureModelBake.h"
#include "../ModelSpec.h"
#include "Utils/Sha256.h"
#ifdef __ANDROID__
#include "Platform/Platform.h"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace Fauna::Render::BakeCache {
namespace fs = std::filesystem;
namespace {
using Hash = rtutil::Sha256;
constexpr uint32_t version = 4;
constexpr uint64_t limit = 1024ull << 20;

fs::path directory() {
    if (const char* path = std::getenv("RAYTROPHI_FAUNA_CACHE"); path && *path) {
        return fs::path(path);
    }
#ifdef __ANDROID__
    const auto home = Platform::appDataRoot();
    return home.empty() ? home : home / "fauna_cache";
#else
    for (const char* key : {"LOCALAPPDATA", "XDG_CACHE_HOME"}) {
        if (const char* path = std::getenv(key); path && *path) {
            return fs::path(path) / "RayTrophiStudio" / "fauna_cache";
        }
    }
    return fs::temp_directory_path() / "RayTrophiStudio" / "fauna_cache";
#endif
}

void require(bool valid) {
    if (!valid) {
        throw std::runtime_error("invalid creature cache");
    }
}

// Field-wise little-endian format. No pointers, struct padding or allocator state.
// Hash the key as well as the payload so renaming another entry cannot produce a hit.
struct Reader {
    std::ifstream in;
    uint64_t left;
    Hash hash;

    void bytes(void* dst, size_t n) {
        require(n <= left);
        if (n) {
            require(bool(in.read(static_cast<char*>(dst), n)));
            hash.update(dst, n);
        }
        left -= n;
    }

    template<class T>
    void array(std::vector<T>& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        uint32_t n = 0;
        bytes(&n, sizeof(n));
        require(n <= left / sizeof(T));
        v.resize(n);
        bytes(v.data(), n * sizeof(T));
    }
};

struct Writer {
    std::ofstream out;
    Hash hash;

    void bytes(const void* src, size_t n) {
        if (n) {
            require(bool(out.write(static_cast<const char*>(src), n)));
            hash.update(src, n);
        }
    }

    template<class T>
    void array(const std::vector<T>& v) {
        const auto n = uint32_t(v.size());
        bytes(&n, sizeof(n));
        bytes(v.data(), n * sizeof(T));
    }
};

template<class Stream, class Asset>
void transfer(Stream& io, Asset& a) {
    auto field = [&](auto& x) { io.bytes(&x, sizeof(x)); };
    field(a.skeletal);
    field(a.radius);
    field(a.maxFur);
    field(a.sourcePoseBytes);
    field(a.maxErrorM);
    field(a.footErrorM);
    auto& m = a.model;
    field(m.low);
    field(m.high);
    for (auto& c : m.clips) {
        field(c.firstFrame);
        field(c.frames);
        field(c.seconds);
        field(c.strideM);
        field(c.resolved);
    }
    io.array(m.surface);
    io.array(m.roughness);
    io.array(m.furMetres);
    io.array(m.materialOffsets);
    io.array(m.textureWords);
    io.array(a.poseWords);
    for (auto& level : m.detail) {
        io.array(level.indices);
        io.array(level.slices);
    }
}

void validate(const ModelBake& a) {
    const auto& m = a.model;
    const auto n = m.surface.size();
    require(n && n <= 1000000 && m.roughness.size() == n && m.furMetres.size() == n &&
            m.materialOffsets.size() == n && a.radius > 0 && std::isfinite(a.radius));
    require(a.poseWords.size() <= 2000000);
    if (a.skeletal) {
        const auto& w = a.poseWords;
        require(w.size() >= 2 && w[0] && w[0] <= 65535 && w[1] && w[1] <= 65536);
        require(w.size() == 2 + 12 * (n + uint64_t(w[0]) * w[1]));
        for (size_t v = 0; v < n; ++v) {
            for (unsigned j = 0; j < 2; ++j) {
                const auto pair = w[2 + v * 12 + 6 + j];
                require((pair & 65535) < w[0] && (pair >> 16) < w[0]);
            }
        }
    }
    for (const auto& c : m.clips) {
        require(c.frames && c.resolved < Clip::Count && c.seconds > 0 &&
                uint64_t(c.firstFrame) + c.frames <=
                (a.skeletal ? a.poseWords[1] : a.poseWords.size() / 5));
    }
    require(!m.detail[0].indices.empty());
    for (const auto& level : m.detail) {
        require(level.indices.size() % 3 == 0);
        for (auto index : level.indices) {
            require(index < n);
        }
    }
}
} // namespace

fs::path entry(const std::string& source, const ModelSpec& spec, CreatureKind kind) {
    try {
        if (std::endian::native != std::endian::little || fs::path(source).extension() != ".glb") {
            return {};
        }
        const auto dir = directory();
        if (dir.empty()) {
            return {};
        }
        std::ifstream in(source, std::ios::binary);
        Hash key;
        key.update(&version, sizeof(version));
        if (!spec.lods.empty()) {
            key.update("authored", 8);
        }
        key.update(&kind, sizeof(kind));
        if (kind == CreatureKind::Insect) key.update("wing4", 5);
        key.update(&spec.scale, sizeof(spec.scale));
        auto add = [&](const std::string& s) {
            const uint64_t size = s.size();
            key.update(&size, sizeof(size));
            key.update(s.data(), size);
        };
        add(spec.forward);
        for (auto name : clipNames) {
            const auto it = spec.clips.find(name);
            add(it == spec.clips.end() ? std::string() : it->second);
        }
        std::array<char, 65536> buffer;
        while (in) {
            in.read(buffer.data(), buffer.size());
            if (in.gcount()) {
                key.update(buffer.data(), size_t(in.gcount()));
            }
        }
        if (!in.eof() || in.bad()) {
            return {};
        }
        const auto digest = key.finish();
        const std::string id(reinterpret_cast<const char*>(digest.data()), digest.size());
        return dir / (Hash::hexDigest(id) + ".fmb");
    } catch (...) {
        return {};
    }
}

bool load(const fs::path& file, ModelBake& result) noexcept {
    try {
        if (file.empty()) {
            return false;
        }
        const auto size = fs::file_size(file);
        require(size > sizeof(Hash::Digest) && size <= limit);
        Reader reader{std::ifstream(file, std::ios::binary), size - sizeof(Hash::Digest), {}};
        const auto id = file.filename().string();
        reader.hash.update(id.data(), id.size());
        uint32_t format = 0;
        reader.bytes(&format, sizeof(format));
        require(format == version);
        ModelBake candidate;
        transfer(reader, candidate);
        Hash::Digest digest;
        require(!reader.left && reader.in.read(reinterpret_cast<char*>(digest.data()), digest.size())
                && digest == reader.hash.finish());
        validate(candidate);
        candidate.cache = "hit";
        result = std::move(candidate);
        return true;
    } catch (...) {
        return false;
    }
}

bool save(const fs::path& file, const ModelBake& result) noexcept {
    fs::path temp;
    try {
        if (file.empty() || !result.error.empty() || result.byteSize() >= limit) {
            return false;
        }
        fs::create_directories(file.parent_path());
        const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        temp = file;
        temp += "." + std::to_string(tick) + "." + std::to_string(std::random_device{}()) + ".tmp";
        Writer writer{std::ofstream(temp, std::ios::binary | std::ios::trunc), {}};
        const auto id = file.filename().string();
        writer.hash.update(id.data(), id.size());
        writer.bytes(&version, sizeof(version));
        transfer(writer, result);
        const auto digest = writer.hash.finish();
        writer.out.write(reinterpret_cast<const char*>(digest.data()), digest.size());
        writer.out.close();
        require(bool(writer.out));
        fs::rename(temp, file);
        return true;
    } catch (...) {
        std::error_code ignored;
        if (!temp.empty()) {
            fs::remove(temp, ignored);
        }
        return false;
    }
}
} // namespace Fauna::Render::BakeCache
