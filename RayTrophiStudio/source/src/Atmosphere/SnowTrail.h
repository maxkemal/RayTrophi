#pragma once

#include "Atmosphere/WeatherSurfaceField.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace atmosphere::surface {

// World-space contact history survives the scrolling high-resolution window.
// The far pass only looks up the two newest contacts touching its half-metre bin.
struct SnowTrail {
    struct Contact {
        float x, y, z, fx, fz, depth;
        bool npc = false; // CPU eviction policy only. GPU and saved rows stay unchanged.
    };
    static constexpr unsigned capacity = 96;
    std::vector<Contact> contacts;

    void add(Contact mark) {
        const auto isNpc = [](const Contact& c) { return c.npc; };
        if (mark.npc && contacts.size() >= 64 &&
            std::count_if(contacts.begin(), contacts.end(), isNpc) >= 64) {
            contacts.erase(std::find_if(contacts.begin(), contacts.end(), isNpc));
        } else if (contacts.size() == capacity) {
            contacts.erase(contacts.begin());
        }
        contacts.push_back(mark);
    }

    void advance(float fill) {
        for (auto& mark : contacts) {
            mark.depth -= fill;
        }
        contacts.erase(std::remove_if(contacts.begin(), contacts.end(),
            [](const Contact& mark) { return mark.depth <= 0.f; }), contacts.end());
    }

    void encode(Packet& packet, float x, float z) const {
        auto* data = packet.words.data() + Packet::trail;
        const auto mm = [](float v) {
            return unsigned(32768 + std::lround(v * 1000.f));
        };
        const auto direction = [](float v) {
            return unsigned(128 + std::lround(std::clamp(v, -1.f, 1.f) * 127.f));
        };
        for (unsigned i = 0; i < contacts.size(); ++i) {
            const auto& mark = contacts[i];
            const float dx = mark.x - x;
            const float dz = mark.z - z;
            if (std::abs(dx) >= 8.25f || std::abs(dz) >= 8.25f) {
                continue;
            }
            auto* out = data + 512 + 3 * i;
            out[0] = mm(dx) | (mm(dz) << 16);
            std::memcpy(out + 1, &mark.y, sizeof(float));
            out[2] = direction(mark.fx) | (direction(mark.fz) << 8) |
                     (unsigned(std::lround(mark.depth * 255.f)) << 16);
            for (int j = int(std::floor(2 * dz - 0.5f)) + 16;
                 j <= int(std::floor(2 * dz + 0.5f)) + 16; ++j) {
                for (int k = int(std::floor(2 * dx - 0.5f)) + 16;
                     k <= int(std::floor(2 * dx + 0.5f)) + 16; ++k) {
                    if (k < 0 || k >= 32 || j < 0 || j >= 32) {
                        continue;
                    }
                    auto& word = data[j * 16 + k / 2];
                    const int shift = (k & 1) * 16;
                    const unsigned pair = (((word >> shift) & 255u) << 8) | (i + 1);
                    word = (word & ~(65535u << shift)) | (pair << shift);
                }
            }
        }
        packet.words[Packet::patch + 11] = unsigned(contacts.size());
    }

    nlohmann::json capture() const {
        auto list = nlohmann::json::array();
        for (const auto& m : contacts) {
            list.push_back({m.x, m.y, m.z, m.fx, m.fz, m.depth});
        }
        return list;
    }

    void restore(const nlohmann::json& list) {
        if (!list.is_array() || list.size() > capacity) {
            throw std::invalid_argument("Expected at most 96 snow contacts");
        }
        for (const auto& row : list) {
            if (!row.is_array() || row.size() != 6) {
                throw std::invalid_argument("Expected six values per snow contact");
            }
            float v[6];
            for (int i = 0; i < 6; ++i) {
                if (!row[i].is_number() || !(std::abs(row[i].get<double>()) <= 1.01e6)) {
                    throw std::invalid_argument("Invalid snow contact value");
                }
                v[i] = row[i].get<float>();
            }
            if (std::abs(v[3] * v[3] + v[4] * v[4] - 1.f) > 0.001f ||
                v[5] <= 0.f || v[5] > 0.8f) {
                throw std::invalid_argument("Invalid snow contact direction or depth");
            }
            add({v[0], v[1], v[2], v[3], v[4], v[5]});
        }
    }
};

} // namespace atmosphere::surface
