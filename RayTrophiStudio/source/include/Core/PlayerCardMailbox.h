#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace AppRuntime::PlayerCardMailbox {

// Mirrors tools/perception_bridge/multi_card_publisher.py. Offsets are relative
// to the payload after the entire fixed-size table, including unused entries.
inline constexpr int kMaxCards = 10;
inline constexpr int kMaxSide = 640;
inline constexpr std::uint32_t kMagic = 0x32435652; // RVC2
inline constexpr std::uint64_t kExpiryMs = 500;

struct Header {
    std::uint64_t serial;
    std::uint64_t received;
    std::uint32_t count;
    std::uint32_t magic;
};

struct Entry {
    std::uint32_t track_id;
    std::uint16_t width;
    std::uint16_t height;
    float x;
    float z;
    float physical_height;
    std::uint32_t offset;
    std::uint32_t size;
};

static_assert(sizeof(Header) == 24);
static_assert(sizeof(Entry) == 28);
static_assert(offsetof(Entry, offset) == 20);
using Table = std::array<Entry, kMaxCards>;
inline constexpr std::size_t kPayloadStart = sizeof(Header) + sizeof(Table);
inline constexpr std::size_t kPayloadCapacity = kMaxCards * kMaxSide * kMaxSide * 4;
inline constexpr std::size_t kMappingBytes = kPayloadStart + kPayloadCapacity;

inline bool fresh(const Header& header, std::uint64_t now) {
    return header.magic == kMagic && header.count <= kMaxCards &&
           header.received <= now && now - header.received <= kExpiryMs;
}

inline bool readTable(const unsigned char* mapping, const Header& header,
                      Table& table, std::size_t& payload_size) {
    if (header.count > table.size()) {
        return false;
    }
    std::memcpy(table.data(), mapping + sizeof(Header), header.count * sizeof(Entry));
    payload_size = 0;
    for (std::size_t index = 0; index < header.count; ++index) {
        const auto& entry = table[index];
        if (entry.track_id > static_cast<std::uint32_t>((std::numeric_limits<std::int32_t>::max)()) ||
            entry.width == 0 || entry.width > kMaxSide ||
            entry.height == 0 || entry.height > kMaxSide ||
            !std::isfinite(entry.x) || std::abs(entry.x) > 10000.0f ||
            !std::isfinite(entry.z) || std::abs(entry.z) > 10000.0f ||
            !(entry.physical_height >= 0.3f && entry.physical_height <= 3.2f) ||
            entry.size != static_cast<std::uint32_t>(entry.width) * entry.height * 4 ||
            entry.offset != payload_size || entry.size > kPayloadCapacity - payload_size) {
            return false;
        }
        for (std::size_t previous = 0; previous < index; ++previous) {
            if (table[previous].track_id == entry.track_id) {
                return false;
            }
        }
        payload_size += entry.size;
    }
    return true;
}

} // namespace AppRuntime::PlayerCardMailbox
