#pragma once

#include "InstanceGroup.h"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>

class TriangleMesh;

// A direct plant uses the same wind table layout as a scatter source. Negative
// handles are private to the renderer, never inserted into InstanceManager or RTP.
namespace PlantWind {
using Mesh = std::shared_ptr<TriangleMesh>;
using Weak = std::weak_ptr<TriangleMesh>;
using Profile = std::shared_ptr<const InstanceGroup>;
using Settings = InstanceGroup::WindSettings;

inline std::mutex mutex;
inline std::map<Weak, int, std::owner_less<>> handles;
inline std::unordered_map<int, Profile> profiles;
inline int nextHandle = -2;

// Undo history can retain deleted plants. Check scene membership only when
// topology or wind membership changes, never walk a forest every frame.
template<class Objects>
bool active(const Objects& objects, uint64_t generation) {
    static thread_local uint64_t previous = 0;
    static thread_local const void* owner = nullptr;
    static thread_local bool enabled = false;
    if (owner != &objects || previous != generation) {
        owner = &objects;
        previous = generation;
        std::lock_guard lock(mutex);
        enabled = !handles.empty() && std::any_of(objects.begin(), objects.end(),
            [](const auto& object) {
                const auto it = handles.find(object);
                return it != handles.end() && profiles.at(it->second)->wind_settings.enabled;
            });
    }
    return enabled;
}

inline Profile lookup(const Mesh& mesh) {
    std::lock_guard lock(mutex);
    auto it = handles.find(mesh);
    return it == handles.end() ? nullptr : profiles.at(it->second);
}

inline Profile lookup(int id) {
    std::lock_guard lock(mutex);
    auto it = profiles.find(id);
    return it == profiles.end() ? nullptr : it->second;
}

inline Settings defaults() {
    Settings settings;
    settings.strength = 0.35f;
    return settings;
}

inline void publish(const Mesh& mesh, const std::string& key, const Settings& settings) {
    auto profile = std::make_shared<InstanceGroup>();
    profile->name = key;
    profile->wind_settings = settings;
    std::lock_guard lock(mutex);
    auto [it, inserted] = handles.try_emplace(mesh, nextHandle);
    if (inserted) {
        --nextHandle;
        if (handles.size() % 32 == 0) {
            std::erase_if(handles, [](const auto& entry) {
                if (!entry.first.expired()) {
                    return false;
                }
                profiles.erase(entry.second);
                return true;
            });
        }
    }
    profile->id = it->second;
    profiles[it->second] = std::move(profile);
}

inline void save(const Mesh& mesh, nlohmann::json& plant) {
    const auto profile = lookup(mesh);
    if (!profile) {
        return;
    }
    const auto& w = profile->wind_settings;
    plant["wind"] = {
        {"enabled", w.enabled}, {"inherit_atmosphere", w.inherit_atmosphere},
        {"speed", w.speed}, {"strength", w.strength}, {"turbulence", w.turbulence},
        {"wave_size", w.wave_size}, {"direction", {w.direction.x, w.direction.z}},
        {"trunk_bend", w.trunk_bend}, {"branch_bend", w.branch_bend},
        {"leaf_flutter", w.leaf_flutter}, {"sway_frequency", w.sway_frequency}
    };
}

inline void restore(const Mesh& mesh, const nlohmann::json& plant) {
    if (!plant.contains("wind") || !plant["wind"].is_object() ||
        !plant.contains("source_id") || !plant["source_id"].is_string()) {
        return;
    }
    const auto& data = plant["wind"];
    Settings w = defaults();
    w.enabled = data.contains("enabled") && data["enabled"] == true;
    w.inherit_atmosphere = data.contains("inherit_atmosphere") &&
                           data["inherit_atmosphere"] == true;
    auto read = [&](const char* field, float& dst, float low, float high) {
        if (data.contains(field) && data[field].is_number()) {
            const float value = data[field].get<float>();
            if (std::isfinite(value) && value >= low && value <= high) {
                dst = value;
            }
        }
    };
    read("speed", w.speed, 0, 5);
    read("strength", w.strength, 0, 1);
    read("turbulence", w.turbulence, 0, 5);
    read("wave_size", w.wave_size, 0.1f, 10000);
    read("trunk_bend", w.trunk_bend, 0, 5);
    read("branch_bend", w.branch_bend, 0, 5);
    read("leaf_flutter", w.leaf_flutter, 0, 5);
    read("sway_frequency", w.sway_frequency, 0.1f, 5);
    auto dir = data.find("direction");
    if (dir != data.end() && dir->is_array() && dir->size() == 2 &&
        (*dir)[0].is_number() && (*dir)[1].is_number()) {
        const float x = (*dir)[0].get<float>();
        const float z = (*dir)[1].get<float>();
        const float length = std::hypot(x, z);
        if (std::isfinite(length) && length > 1e-6f) {
            w.direction = Vec3(x / length, 0, z / length);
        }
    }
    publish(mesh, "plant:" + plant["source_id"].get<std::string>(), w);
}
} // namespace PlantWind
