#pragma once
#include "json.hpp"
#include <array>
#include <map>
#include <mutex>
#include <string>

namespace ScatterLodReport {
struct Entry {
    size_t source;
    std::array<size_t, 2> levels;
    std::string kind;
};
inline std::mutex mutex;
inline std::map<int, std::map<std::string, Entry>> entries;

inline void publish(int group, const std::string& key, const Entry& entry) {
    std::lock_guard lock(mutex);
    entries[group][key] = entry;
}

inline nlohmann::json read(int group) {
    std::lock_guard lock(mutex);
    auto result = nlohmann::json::array();
    if (const auto it = entries.find(group); it != entries.end()) {
        for (const auto& [key, e] : it->second) {
            result.push_back({{"mesh", key}, {"source", e.kind}, {"lod0", e.source},
                              {"lod1", e.levels[0]}, {"lod2", e.levels[1]}});
        }
    }
    return result;
}
} // namespace ScatterLodReport
