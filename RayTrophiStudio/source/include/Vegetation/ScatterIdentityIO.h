#pragma once

#include "InstanceGroup.h"

#include <algorithm>
#include <charconv>
#include <string_view>
#include <unordered_set>

namespace Vegetation::ScatterIO {

// RTP stores a single compact string alongside either transform codec. Preserve
// original cells even when packed16 moves a position across a cell boundary.
// Format: nextBrush; followed by S or B and candidate,x,z; in instance order.
inline std::string encode(const ScatterIdentity& scatter) {
    std::string text = std::to_string(scatter.next_brush) + ";";
    text.reserve(text.size() + scatter.keys.size() * 16);
    const auto brush = scatter.brush();
    for (const auto& key : scatter.keys) {
        text += key.source == brush ? 'B' : 'S';
        text += std::to_string(key.candidate);
        text += ',';
        text += std::to_string(key.cell.x);
        text += ',';
        text += std::to_string(key.cell.z);
        text += ';';
    }
    return text;
}

inline void assignSource(InstanceGroup& group, std::string_view saved,
                         const std::vector<InstanceGroup>& previous) {
    const std::string base = saved.empty() ? "legacy:" + std::to_string(group.id)
                                           : std::string(saved);
    group.scatter.id = base;
    // Repair duplicate IDs deterministically even when a Player never saves the project.
    for (size_t suffix = 1; ; ++suffix) {
        const auto used = [&](const InstanceGroup& other) {
            return other.scatter.id == group.scatter.id ||
                   other.scatter.id + "#brush" == group.scatter.id ||
                   other.scatter.id == group.scatter.id + "#brush";
        };
        if (std::none_of(previous.begin(), previous.end(), used)) return;
        group.scatter.id = base + ":copy:" + std::to_string(suffix);
    }
}

template <class T>
bool number(std::string_view& text, char delimiter, T& value) {
    if (text.empty()) return false;
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr == end || *result.ptr != delimiter) return false;
    text.remove_prefix(result.ptr - text.data() + 1);
    return true;
}

inline bool decode(InstanceGroup& group, std::string_view text) {
    auto& scatter = group.scatter;
    const auto brush = scatter.brush();
    const auto fill = scatter.source();
    uint64_t next = 0;
    std::vector<LiveWorld::EntityKey> keys;
    keys.reserve(group.instances.size());
    if (text.empty()) {
        for (const auto& instance : group.instances) {
            const auto& p = instance.position;
            keys.push_back({brush, LiveWorld::cellAt(p.x, p.z), static_cast<uint32_t>(next++)});
        }
    } else {
        if (!number(text, ';', next) || next > uint64_t(UINT32_MAX) + 1) return false;
        std::unordered_set<uint64_t> seen;
        seen.reserve(group.instances.size());
        while (!text.empty()) {
            if (keys.size() >= group.instances.size()) return false;
            const char kind = text.front();
            if (kind != 'B' && kind != 'S') return false;
            text.remove_prefix(1);
            LiveWorld::EntityKey key;
            key.source = kind == 'B' ? brush : fill;
            if (!number(text, ',', key.candidate) || !number(text, ',', key.cell.x) ||
                !number(text, ';', key.cell.z)) return false;
            if (kind == 'B' && key.candidate >= next) return false;
            const uint64_t token = (uint64_t(kind) << 32) | key.candidate;
            if (!seen.insert(token).second) return false;
            keys.push_back(key);
        }
        if (keys.size() != group.instances.size()) return false;
    }
    scatter.keys.swap(keys);
    scatter.next_brush = next;
    return true;
}

} // namespace Vegetation::ScatterIO
