#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>

// Identity and repeatable randomness for everything the world generates (plants, insects,
// animals, spawned objects). Contract of docs/dev/LIVING_WORLD_WORK_PACKAGES.md; owner: Claude.
//
// A key is not a name and not a position in a list. Names are reused and lists shift when a
// density changes; both would attach a stored change to the wrong tree without an error.
namespace LiveWorld {

inline constexpr float kCellMeters = 8.0f;

struct Cell {
    int32_t x = 0, z = 0;
    friend bool operator==(const Cell&, const Cell&) = default;
};

// Floor, not truncation: cells -1 and 0 must not share the ground around the origin.
inline Cell cellAt(float world_x, float world_z) {
    return {static_cast<int32_t>(std::floor(static_cast<double>(world_x) / kCellMeters)),
            static_cast<int32_t>(std::floor(static_cast<double>(world_z) / kCellMeters))};
}

struct EntityKey {
    uint64_t source = 0;    // sourceId() of a persistent id; 0 = no key
    Cell cell;              // where the candidate was generated; it does not follow a moving entity
    // Number the generator gave this candidate BEFORE any density, mask or spacing test. It may
    // count per cell or over the whole source; within one source and cell it must be unique.
    // Place and look must depend on seed and candidate only: a shared random sequence that a
    // rejected candidate reads differently would give the same number to another plant.
    uint32_t candidate = 0;

    bool valid() const { return source != 0; }
    friend bool operator==(const EntityKey&, const EntityKey&) = default;
};

// Integer mixing only, so every compiler and platform gives the same world.
constexpr uint64_t mix(uint64_t v) {
    v += 0x9E3779B97F4A7C15ull;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
    return v ^ (v >> 31);
}

// FNV-1a of an id that survives rename, save and reload. Never pass a display name.
constexpr uint64_t sourceId(std::string_view persistent_id) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (const char c : persistent_id) {
        h = (h ^ static_cast<uint8_t>(c)) * 0x100000001B3ull;
    }
    return h != 0 ? h : 1;
}

constexpr uint64_t hashKey(const EntityKey& k) {
    const uint64_t cell = (static_cast<uint64_t>(static_cast<uint32_t>(k.cell.x)) << 32) |
                          static_cast<uint32_t>(k.cell.z);
    return mix(mix(mix(k.source) ^ cell) ^ k.candidate);
}

// Independent streams: give each purpose its own `stream` number, so that adding a new
// random value later does not change the old ones.
constexpr uint64_t randomBits(uint64_t seed, const EntityKey& k, uint32_t stream) {
    return mix(hashKey(k) ^ mix(seed ^ (static_cast<uint64_t>(stream) << 32)));
}
// [0, 1), exact in float.
constexpr float random01(uint64_t seed, const EntityKey& k, uint32_t stream) {
    return static_cast<float>(randomBits(seed, k, stream) >> 40) * (1.0f / 16777216.0f);
}

struct EntityKeyHash {
    size_t operator()(const EntityKey& k) const { return static_cast<size_t>(hashKey(k)); }
};

} // namespace LiveWorld
