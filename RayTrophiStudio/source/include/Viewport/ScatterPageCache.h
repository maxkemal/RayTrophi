#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace Backend { struct ScatterCutData; }

namespace Streaming::Pages {

struct Node {
    uint32_t group = 0;
    uint32_t firstIndex = 0; // relative to the start of the group's index plane
};

struct Group {
    uint32_t slots = 0;
    bool root = false;
    uint32_t vertices = 0;
    uint32_t indices = 0;
    uint32_t checksum = 0;
    uint64_t offset = 0;
};

struct Manifest {
    uint64_t key = 0;
    uint32_t pageBytes = 0;
    uint32_t material = UINT32_MAX;
    std::vector<uint32_t> words; // original eight-word preorder records
    std::vector<Node> nodes;
    std::vector<Group> groups;
    std::string path;
};

// Metadata only. Payload checks are deferred until the group is requested.
// All calls preserve the destination on failure. Publish manifests as immutable.
bool load(uint64_t key, uint32_t pageBytes, Manifest& out, std::string& why);
bool save(uint64_t key, uint32_t pageBytes, const Backend::ScatterCutData& cut,
          Manifest& out, std::string& why);
// Each 64 KiB slot holds 1024 vertices and 7168 indices (double for 128 KiB).
// Planes use padded capacities for the entire contiguous group, with local indices.
bool read(const Manifest& manifest, uint32_t group, std::vector<uint32_t>& data,
          std::string& why);

} // namespace Streaming::Pages
