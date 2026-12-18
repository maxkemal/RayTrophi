#pragma once

#include "Game/VfxAsset.h"
#include <blosc.h>

namespace Game::TransientVfx::Wire5 {
constexpr uint32_t maxFrames = 36000;
constexpr size_t entryBytes = 24;
using Header = std::array<uint8_t, 32>;

inline uint32_t get(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

inline void put(uint8_t* p, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) {
        p[i] = uint8_t(value >> (8 * i));
    }
}

inline uint64_t offset(const uint8_t* p) {
    return get(p) | (uint64_t(get(p + 4)) << 32);
}

inline uint32_t checksum(Header header, const std::string& meta,
                         const std::vector<uint8_t>& index) {
    put(header.data() + 16, 0);
    auto crc = assetCrc(header.data(), header.size());
    crc = assetCrc(reinterpret_cast<const uint8_t*>(meta.data()), meta.size(), crc);
    return assetCrc(index.data(), index.size(), crc);
}

inline bool validPoints(const std::vector<uint8_t>& raw, uint32_t count) {
    if (count == 0 || count > raw.size() / 16) {
        return false;
    }
    for (size_t i = 0; i < size_t(count) * 16; i += 16) {
        const auto* p = raw.data() + i;
        if ((p[7] & 128) || !(p[6] | p[7])) {
            return false;
        }
        for (size_t k = 1; k < 16; k += 2) {
            if ((p[k] & 0x7c) == 0x7c) {
                return false;
            }
        }
    }
    return std::all_of(raw.begin() + size_t(count) * 16, raw.end(),
                       [](uint8_t b) { return b == 0; });
}
} // namespace Game::TransientVfx::Wire5
