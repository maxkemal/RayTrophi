#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

namespace TextureBcMip {

struct Level {
    uint32_t width;
    uint32_t height;
    uint64_t offset;
};

struct Chain {
    std::array<Level, 15> levels{};
    uint32_t count = 0;
    uint64_t bytes = 0;
};

// DXGI unsigned BC4, BC5, BC7 linear and BC7 sRGB. Even 1x1 occupies one block.
constexpr Chain layout(uint32_t width, uint32_t height, uint32_t dxgi) {
    Chain result{};
    if (!width || !height || width > 16384 || height > 16384 ||
        (dxgi != 80 && dxgi != 83 && dxgi != 98 && dxgi != 99)) {
        return result;
    }
    const uint64_t blockBytes = dxgi == 80 ? 8 : 16;
    for (;;) {
        result.levels[result.count++] = {width, height, result.bytes};
        result.bytes += blockBytes * ((width + 3) / 4) * ((height + 3) / 4);
        if (width == 1 && height == 1) {
            return result;
        }
        width = width > 1 ? width / 2 : 1;
        height = height > 1 ? height / 2 : 1;
    }
}

static_assert(layout(1, 1, 80).bytes == 8);
static_assert(layout(7, 5, 83).bytes == 96);
static_assert(layout(7, 5, 98).levels[2].offset == 80);
static_assert(layout(16384, 1, 99).count == 15);
static_assert(layout(0, 1, 80).count == 0);
static_assert(layout(4, 4, 81).count == 0);

inline bool validFile(const std::filesystem::path& path, uint32_t width, uint32_t height,
                      uint32_t dxgi, std::vector<uint8_t>* payload = nullptr) {
    const auto chain = layout(width, height, dxgi);
    if (!chain.count) {
        return false;
    }
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const std::streamoff length = input.tellg();
    input.seekg(0);
    std::array<uint32_t, 32> h{};
    if (!input.read(reinterpret_cast<char*>(h.data()), 128) || h[0] != 0x20534444 ||
        h[1] != 124 || h[19] != 32 || !(h[20] & 4) || h[3] != height || h[4] != width ||
        h[6] > 1 || h[28] != 0 || (h[7] ? h[7] : 1) != chain.count) {
        return false;
    }
    if (h[21] == 0x30315844) { // DX10
        std::array<uint32_t, 5> ext{};
        if (!input.read(reinterpret_cast<char*>(ext.data()), 20) || ext[0] != dxgi ||
            ext[1] != 3 || (ext[2] & 4) || ext[3] != 1) {
            return false;
        }
    } else {
        const bool bc4 = h[21] == 0x31495441 || h[21] == 0x55344342;
        const bool bc5 = h[21] == 0x32495441 || h[21] == 0x55354342;
        if (!(bc4 && dxgi == 80) && !(bc5 && dxgi == 83)) {
            return false;
        }
    }
    if (length - static_cast<std::streamoff>(input.tellg()) !=
        static_cast<std::streamoff>(chain.bytes)) {
        return false;
    }
    if (payload) {
        payload->resize(static_cast<size_t>(chain.bytes));
        if (!input.read(reinterpret_cast<char*>(payload->data()),
                        static_cast<std::streamsize>(chain.bytes))) {
            payload->clear();
            return false;
        }
    }
    return true;
}

} // namespace TextureBcMip
