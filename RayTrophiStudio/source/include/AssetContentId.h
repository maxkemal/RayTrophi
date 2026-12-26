#pragma once
#include <cstddef>
#include <initializer_list>
#include <cstdint>

// Portable, streaming FNV-1a over source bytes. A zero ID denotes a mutable
// image with no immutable source. No filesystem time or process ID in the hash.
namespace AssetContent {
inline constexpr uint64_t seed = 14695981039346656037ull;

inline uint64_t append(uint64_t state, const void* data, size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i) {
        state = (state ^ bytes[i]) * 1099511628211ull;
    }
    return state;
}

template<class Image>
uint64_t pixels(const Image& image) {
    uint64_t hash = seed;
    for (uint32_t size : {uint32_t(image.width), uint32_t(image.height)}) {
        for (unsigned shift = 0; shift < 32; shift += 8) {
            const auto byte = static_cast<unsigned char>(size >> shift);
            hash = append(hash, &byte, 1);
        }
    }
    const auto digest = [hash](const auto& data) -> uint64_t {
        if (data.empty()) {
            return 0;
        }
        const auto value = append(hash, data.data(), data.size() * sizeof(data[0]));
        return value ? value : 1;
    };
    return image.is_hdr ? digest(image.float_pixels) : digest(image.pixels);
}
} // namespace AssetContent
