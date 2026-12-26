#pragma once

// Windows adapter for the DirectXTex cache. Android uses its existing stub.
#include "TextureBcMip.h"
#include "TextureBc45Shader.h"
#include "TextureCompressionCache.h"

#include <windows.h>
#include <bcrypt.h>
#include <DirectXTex.h>
#include <atomic>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

#pragma comment(lib, "bcrypt.lib")

namespace TextureCacheStore {
namespace fs = std::filesystem;

inline fs::path root() {
    const auto variable = [](const wchar_t* name) {
        std::wstring value(32768, L'\0');
        const DWORD length = GetEnvironmentVariableW(name, value.data(), DWORD(value.size()));
        if (!length || length >= value.size()) {
            return fs::path{};
        }
        value.resize(length);
        return fs::path(value);
    };
    auto path = variable(L"RAYTROPHI_TEXTURE_CACHE");
    if (path.is_absolute()) {
        return path;
    }
    path = variable(L"LOCALAPPDATA");
    if (!path.is_absolute()) {
        throw std::runtime_error("No local texture cache directory available.");
    }
    return path / "RayTrophi" / "TextureCache" / "v3";
}

class Sha256 {
    BCRYPT_ALG_HANDLE algorithm = nullptr;
    BCRYPT_HASH_HANDLE handle = nullptr;
public:
    Sha256(const Sha256&) = delete;
    Sha256& operator=(const Sha256&) = delete;

    Sha256() {
        if (BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0) {
            throw std::runtime_error("SHA-256 unavailable.");
        }
        if (BCryptCreateHash(algorithm, &handle, nullptr, 0, nullptr, 0, 0) < 0) {
            BCryptCloseAlgorithmProvider(algorithm, 0);
            throw std::runtime_error("SHA-256 initialization failed.");
        }
    }

    ~Sha256() {
        BCryptDestroyHash(handle);
        BCryptCloseAlgorithmProvider(algorithm, 0);
    }

    void add(const void* data, size_t size) {
        auto bytes = static_cast<const unsigned char*>(data);
        if (size > UINT32_MAX ||
            BCryptHashData(handle, const_cast<PUCHAR>(bytes), ULONG(size), 0) < 0) {
            throw std::runtime_error("SHA-256 update failed.");
        }
    }

    std::array<uint8_t, 32> finishBytes() {
        std::array<uint8_t, 32> digest{};
        if (BCryptFinishHash(handle, digest.data(), ULONG(digest.size()), 0) < 0) {
            throw std::runtime_error("SHA-256 finalization failed.");
        }
        return digest;
    }

    std::string finish() {
        const auto digest = finishBytes();
        constexpr char hex[] = "0123456789abcdef";
        std::string result;
        result.reserve(64);
        for (auto byte : digest) {
            result += hex[byte >> 4];
            result += hex[byte & 15];
        }
        return result;
    }
};

inline std::string key(const Texture& tex, TextureType type, bool srgb,
                       const TextureCompressionPlan& plan, DXGI_FORMAT format) {
    static_assert(sizeof(CompactVec4) == 4);
    const size_t count = size_t(tex.width) * size_t(tex.height);
    if (tex.is_hdr || (srgb && plan.preferredTarget != TextureCompressionTarget::BC7) ||
        !TextureBcMip::layout(tex.width, tex.height, format).count || tex.pixels.size() < count) {
        return {};
    }
    // The digest reads every pixel. Pixels with a content id cannot change (an edit clears
    // the id), so theirs is computed once.
    using Known = std::tuple<uint64_t, int, int, uint32_t, uint32_t, uint32_t, bool>;
    static std::mutex mutex;
    static std::map<Known, std::string> digests;
    const Known known{tex.source_content_id, tex.width, tex.height, uint32_t(type),
                      uint32_t(format), uint32_t(plan.sourceChannel), srgb};
    if (tex.source_content_id) {
        std::lock_guard lock(mutex);
        if (const auto it = digests.find(known); it != digests.end()) {
            return it->second;
        }
    }
    // Explicit little-endian uint32 fields on Windows. Bump recipe on filter/quality changes.
    constexpr char recipe[] = "RayTrophi/v3/mip_chain_v2/separate_alpha/bc7_3subset_retry19_q1";
    const uint32_t settings[] = {
        DIRECTX_TEX_VERSION, uint32_t(tex.width), uint32_t(tex.height), uint32_t(type),
        uint32_t(format), uint32_t(plan.sourceChannel), uint32_t(srgb)
    };
    Sha256 hash;
    hash.add(recipe, sizeof(recipe));
    hash.add(settings, sizeof(settings));
    hash.add(kTextureBc45Shader, sizeof(kTextureBc45Shader));
    hash.add(tex.pixels.data(), count * sizeof(CompactVec4));
    auto digest = hash.finish();
    if (std::get<0>(known)) {
        std::lock_guard lock(mutex);
        digests.emplace(known, digest);
    }
    return digest;
}

inline fs::path object(const std::string& id) {
    return root() / id.substr(0, 2) / (id + ".dds");
}

inline std::string checksum(const fs::path& file, const std::string& id) {
    std::ifstream input(file, std::ios::binary);
    if (!input) {
        return {};
    }
    Sha256 hash;
    hash.add(id.data(), id.size());
    std::vector<char> buffer(128 * 1024);
    while (input.read(buffer.data(), buffer.size()) || input.gcount()) {
        hash.add(buffer.data(), size_t(input.gcount()));
    }
    return input.eof() && !input.bad() ? hash.finish() : std::string{};
}

inline fs::path receipt(fs::path file) {
    return file += L".sha256";
}

inline bool valid(const fs::path& file, const std::string& id, const Texture& tex,
                  DXGI_FORMAT format) {
    std::ifstream stream(receipt(file), std::ios::binary);
    std::string expected(64, '\0');
    if (!stream.read(expected.data(), 64) || stream.peek() != EOF) {
        return false;
    }
    return TextureBcMip::validFile(file, tex.width, tex.height, format) &&
           checksum(file, id) == expected;
}

// valid() reads the whole file. A file that passed once is only read again after its size or
// write time changed. For lookups; the bake keeps the full check.
inline bool validSeen(const fs::path& file, const std::string& id, const Texture& tex,
                      DXGI_FORMAT format) {
    using Stamp = std::pair<uintmax_t, fs::file_time_type>;
    static std::mutex mutex;
    static std::unordered_map<std::string, Stamp> passed;
    std::error_code sizeError, timeError;
    const Stamp now{fs::file_size(file, sizeError), fs::last_write_time(file, timeError)};
    if (sizeError || timeError) {
        return false;
    }
    const std::string name = file.string() + '|' + id;
    {
        std::lock_guard lock(mutex);
        if (const auto it = passed.find(name); it != passed.end() && it->second == now) {
            return true;
        }
    }
    if (!valid(file, id, tex, format)) {
        return false;
    }
    std::lock_guard lock(mutex);
    passed[name] = now;
    return true;
}

// Only writers wait. A reader seeing a torn pair falls back to the source.
class WriterLock {
    HANDLE handle;
    bool owned = false;
public:
    explicit WriterLock(const std::string& id) {
        handle = CreateMutexA(nullptr, FALSE, ("Local\\RayTrophi.Texture." + id).c_str());
        if (!handle) {
            throw std::runtime_error("Could not open texture cache lock.");
        }
    }

    void acquireUnlessPublished(const fs::path& file, const std::string& id,
                                const Texture& tex, DXGI_FORMAT format) {
        const auto start = GetTickCount64();
        for (;;) {
            const DWORD result = WaitForSingleObject(handle, 100);
            if (result == WAIT_OBJECT_0 || result == WAIT_ABANDONED) {
                owned = true;
                return;
            }
            if (result == WAIT_TIMEOUT && valid(file, id, tex, format)) {
                return;
            }
            if (result == WAIT_TIMEOUT && GetTickCount64() - start < 300000) {
                continue;
            }
            throw std::runtime_error("Could not lock texture cache object.");
        }
    }
    bool ownsLock() const { return owned; }
    WriterLock(const WriterLock&) = delete;
    WriterLock& operator=(const WriterLock&) = delete;
    ~WriterLock() {
        if (owned) {
            ReleaseMutex(handle);
        }
        CloseHandle(handle);
    }
};

struct Temporary {
    fs::path path;
    explicit Temporary(const fs::path& destination) : path(destination) {
        static std::atomic<uint64_t> serial{0};
        path += L"." + std::to_wstring(GetCurrentProcessId()) + L"." +
                std::to_wstring(GetTickCount64()) + L"." + std::to_wstring(++serial) + L".tmp";
    }
    ~Temporary() {
        std::error_code ignored;
        fs::remove(path, ignored);
    }
    void publish(const fs::path& destination) const {
        if (!MoveFileExW(path.c_str(), destination.c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            throw std::runtime_error("Texture cache publish failed: " +
                                     std::to_string(GetLastError()));
        }
    }
};

inline void writeRecord(const fs::path& destination, const std::string& value) {
    Temporary tmp(destination);
    std::ofstream stream(tmp.path, std::ios::binary);
    stream.write(value.data(), value.size());
    stream.close();
    if (!stream) {
        throw std::runtime_error("Failed to write texture cache record.");
    }
    tmp.publish(destination);
}

// Legacy names have no pixel digest. Check the decoded base level against the actual
// encoder input before first adoption. Treat sRGB as stored bytes, without gamma conversion.
inline bool matchesLegacy(const fs::path& file, const Texture& tex, DXGI_FORMAT format,
                          uint8_t channel) {
    std::vector<uint8_t> bytes;
    if (!TextureBcMip::validFile(file, tex.width, tex.height, format, &bytes)) {
        return false;
    }
    const size_t width = tex.width;
    const size_t height = tex.height;
    const size_t pitch = ((width + 3) / 4) * (format == DXGI_FORMAT_BC4_UNORM ? 8 : 16);
    const auto linear = format == DXGI_FORMAT_BC7_UNORM_SRGB ? DXGI_FORMAT_BC7_UNORM : format;
    const DirectX::Image image{width, height, linear, pitch, pitch * ((height + 3) / 4),
                               bytes.data()};
    DirectX::ScratchImage decoded;
    if (FAILED(DirectX::Decompress(image, DXGI_FORMAT_R8G8B8A8_UNORM, decoded))) {
        return false;
    }
    const auto* base = decoded.GetImage(0, 0, 0);
    if (!base) {
        return false;
    }
    const int channels = linear == DXGI_FORMAT_BC4_UNORM ? 1 :
                         linear == DXGI_FORMAT_BC5_UNORM ? 2 : 4;
    uint64_t error[4]{};
    for (size_t y = 0; y < height; ++y) {
        const auto* row = base->pixels + y * base->rowPitch;
        for (size_t x = 0; x < width; ++x) {
            const auto* src = reinterpret_cast<const uint8_t*>(&tex.pixels[y * width + x]);
            for (int c = 0; c < channels; ++c) {
                const int diff = int(row[x * 4 + c]) - src[channels == 1 ? channel : c];
                error[c] += uint64_t(diff * diff);
            }
        }
    }
    const uint64_t count = width * height;
    const uint64_t components = channels == 4 ? 3 : channels;
    return error[0] + error[1] + error[2] <= count * components * 100 &&
           error[3] <= count * 16;
}
} // namespace TextureCacheStore
