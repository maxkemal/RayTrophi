#pragma once

#include "Vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace Game {

// Simulation thread only. Seed all live positions before moving the first agent.
// Publish an accepted position immediately so later agents see it in the same tick.
class NpcCrowd {
    struct Body {
        const std::string* id;
        Vec3 feet;
        float radius;
        float height;
        int next;
    };
    std::array<int, 256> heads{};
    std::vector<Body> bodies;
    int active = -1;
    Body player{};
    bool playerPresent = false;
    float patrolDistance = 0.f;
    float largest = 0;

    static int cell(float value) {
        return static_cast<int>(std::floor(value * 0.5f));
    }

    static unsigned bucket(int x, int z) {
        return (static_cast<unsigned>(x) * 73u + static_cast<unsigned>(z) * 151u) & 255u;
    }

    static unsigned bucket(const Vec3& p) {
        return bucket(cell(p.x), cell(p.z));
    }

public:
    unsigned refused = 0;
    unsigned playerRefused = 0;

    // The player is a read-only obstacle. It never receives NPC motion or impulses.
    void addPlayer(const Vec3& feet, float radius, float height) {
        player = {nullptr, feet, (std::max)(0.05f, radius), height, -1};
        playerPresent = true;
    }

    void begin() {
        heads.fill(-1);
        bodies.clear();
        active = -1;
        largest = 0;
        refused = 0;
        playerRefused = 0;
        playerPresent = false;
    }

    void add(const std::string& id, const Vec3& feet, float radius, float height) {
        const auto slot = bucket(feet);
        bodies.push_back({&id, feet, radius, height, heads[slot]});
        heads[slot] = static_cast<int>(bodies.size()) - 1;
        largest = (std::max)(largest, radius);
    }

    void select(const std::string& id, const Vec3& feet, float stopDistance = 0.f) {
        patrolDistance = stopDistance;
        active = heads[bucket(feet)];
        while (active >= 0 && bodies[active].id != &id) {
            active = bodies[active].next;
        }
    }

    float currentRadius() const {
        return active >= 0 ? bodies[active].radius : 0.f;
    }

    // Short forward corridor. Only other NPCs on this floor can claim it.
    const std::string* ahead(const Vec3& dir, float margin, Vec3& relative) const {
        if (active < 0 || bodies.size() < 2) {
            return nullptr;
        }
        const auto& self = bodies[active];
        const float reach = self.radius + largest + margin;
        const std::string* nearest = nullptr;
        float best = reach * reach;
        const auto consider = [&](const Body& other) {
            if (&other == &self || std::abs(other.feet.y - self.feet.y) > 0.55f) {
                return;
            }
            Vec3 delta = other.feet - self.feet;
            delta.y = 0.f;
            const float along = delta.dot(dir);
            const float width = self.radius + other.radius;
            const float d2 = delta.dot(delta);
            if (along <= 0.f || d2 >= best || d2 > (width + margin) * (width + margin) ||
                d2 - along * along > width * width) {
                return;
            }
            nearest = other.id;
            best = d2;
            relative = delta;
        };
        if (reach > 4.f) {
            for (const auto& body : bodies) {
                consider(body);
            }
        } else {
            for (int z = cell(self.feet.z - reach); z <= cell(self.feet.z + reach); ++z) {
                for (int x = cell(self.feet.x - reach); x <= cell(self.feet.x + reach); ++x) {
                    for (int i = heads[bucket(x, z)]; i >= 0; i = bodies[i].next) {
                        consider(bodies[i]);
                    }
                }
            }
        }
        return nearest;
    }

    void commit(const std::string& id, const Vec3& feet) {
        if (active < 0 || bodies[active].id != &id) {
            return;
        }
        auto& body = bodies[active];
        const auto from = bucket(body.feet);
        const auto to = bucket(feet);
        if (from != to) {
            int* link = &heads[from];
            while (*link != active) {
                link = &bodies[*link].next;
            }
            *link = body.next;
            body.next = heads[to];
            heads[to] = active;
        }
        body.feet = feet;
    }

    bool permits(const Vec3& target, Vec3* normal = nullptr, bool landing = false) {
        if (active < 0 || (!playerPresent && bodies.size() < 2)) {
            return true;
        }
        const auto& self = bodies[active];
        const Vec3 start = landing ? target : self.feet;
        const float dx = target.x - start.x;
        const float dz = target.z - start.z;
        const float length2 = dx * dx + dz * dz;
        const auto blocks = [&](const Body& other) {
            if (&other == &self || target.y >= other.feet.y + other.height ||
                target.y + self.height <= other.feet.y) {
                return false;
            }
            const float x = start.x - other.feet.x;
            const float z = start.z - other.feet.z;
            const float dot = x * dx + z * dz;
            // Already touching or overlapping agents may move apart or slide tangentially.
            if (!landing && dot >= 0.f) {
                return false;
            }
            const float t = length2 > 0.f ? std::clamp(-dot / length2, 0.f, 1.f) : 0.f;
            const float u = x + t * dx;
            const float v = z + t * dz;
            // Account for rotating kinematic bodies that extend beyond the
            // foot radius. Extra patrol spacing never widens the NPC grid.
            const float gap = other.id ? 0.025f : (patrolDistance > 0.f ? 1.85f : 0.85f);
            float separation = self.radius + other.radius + gap;
            if (!other.id && !landing) {
                separation = (std::max)(separation, patrolDistance);
            }
            if (u * u + v * v >= separation * separation) {
                return false;
            }
            if (normal) {
                const float inv = 1.f / (std::max)(0.0001f, std::hypot(x, z));
                *normal = Vec3(x * inv, 0.f, z * inv);
            }
            if (!other.id) {
                ++playerRefused;
            }
            ++refused;
            return true;
        };

        if (playerPresent && blocks(player)) {
            return false;
        }
        const float extent = self.radius + largest + 0.025f;
        const int x0 = cell((std::min)(start.x, target.x) - extent);
        const int x1 = cell((std::max)(start.x, target.x) + extent);
        const int z0 = cell((std::min)(start.z, target.z) - extent);
        const int z1 = cell((std::max)(start.z, target.z) + extent);
        if (x1 - x0 > 5 || z1 - z0 > 5) {
            return std::none_of(bodies.begin(), bodies.end(), blocks);
        }
        for (int z = z0; z <= z1; ++z) {
            for (int x = x0; x <= x1; ++x) {
                for (int i = heads[bucket(x, z)]; i >= 0; i = bodies[i].next) {
                    if (blocks(bodies[i])) {
                        return false;
                    }
                }
            }
        }
        return true;
    }
};

inline NpcCrowd& npcCrowd() {
    static NpcCrowd crowd;
    return crowd;
}

} // namespace Game
