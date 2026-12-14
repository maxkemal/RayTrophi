#pragma once

#include <array>
#include <cstdint>
#include <memory>

namespace atmosphere::surface {

// Raster binding 27, immediately after Packet. Keep the lamp tail at the end.
// Header holds count and world origin. Each tile carries four elevations,
// shared corner profiles and four packed contour offsets/directions.
// The former material field is 0xffff for the projected powder format.
struct ObjectSnow {
    static constexpr unsigned capacity = 4095;
    std::array<std::uint32_t, 32768> words{};
    unsigned count() const {
        return words[0];
    }
    // CPU-only count in unused tail padding, outside the uploaded range.
    unsigned rimCount() const {
        return words.back();
    }
};
static_assert(sizeof(ObjectSnow) == 131072);

std::shared_ptr<const ObjectSnow> objectSnowSnapshot();

} // namespace atmosphere::surface
