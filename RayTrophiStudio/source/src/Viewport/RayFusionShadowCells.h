#pragma once

#include "PerfProfile.h"
#include "RayFusionScatterRevision.h"
#include "RayFusionShadowVolume.h"
#include "RayFusionShadowGeometry.h"
#include <unordered_map>
#include <string>

namespace Backend {
// Bounds are independent of the light, camera, and GPU wind phase. Store
// raster slots, never customIndex: simulation rows may appear before a cell.
struct RayFusionShadowCells {
    struct Item {
        uint32_t slot;
        uint32_t source;
        Vec3 center{}, extent{}, lodCenter{};
        float diameter = 0;
        bool bounded = false;
    };

    struct Cell {
        Vec3 lo{}, hi{}, center{}, extent{};
        std::vector<Item> items;
        bool bounded = false;

        void add(const Item& item) {
            if (item.bounded) {
                const auto a = item.center - item.extent;
                const auto b = item.center + item.extent;
                if (items.empty()) {
                    lo = a;
                    hi = b;
                } else {
                    lo.x = (std::min)(lo.x, a.x);
                    lo.y = (std::min)(lo.y, a.y);
                    lo.z = (std::min)(lo.z, a.z);
                    hi.x = (std::max)(hi.x, b.x);
                    hi.y = (std::max)(hi.y, b.y);
                    hi.z = (std::max)(hi.z, b.z);
                }
            }
            items.push_back(item);
        }

        void finish() {
            if (items.empty() || !items.front().bounded) {
                return;
            }
            center = (lo + hi) * 0.5f;
            // Expand outwards for cancellation at large world coordinates.
            const auto half = [](float a, float b, float c) {
                return (std::max)(c - a, b - c) +
                       2e-6f * (1.f + std::abs(a) + std::abs(b));
            };
            extent = Vec3(half(lo.x, hi.x, center.x), half(lo.y, hi.y, center.y),
                          half(lo.z, hi.z, center.z));
            bounded = items.size() > 1 && ShadowVolume::finite3(center) &&
                      ShadowVolume::finite3(extent);
        }
    };

    struct Candidate {
        uint32_t slot, source;
        bool tested, reduce;
    };

    struct MeshCells {
        uint64_t selected = 0;
        bool canReduce = false;
        uint64_t lodGeneration = 0;
        std::vector<Candidate> kept;
        std::vector<uint32_t> rejected;

        void select(const ShadowVolume& volume, float focal, uint64_t version, bool eligible) {
            if (selected == version && canReduce == eligible) {
                return;
            }
            canReduce = eligible;
            kept.clear();
            rejected.clear();
            for (const auto& cell : cells) {
                bool checked = false;
                const bool outside = cell.bounded &&
                    !volume.intersects(cell.center, cell.extent, checked);
                for (const auto& item : cell.items) {
                    bool tested = false;
                    if (outside || (item.bounded &&
                        !volume.intersects(item.center, item.extent, tested))) {
                        rejected.push_back(item.slot);
                        continue;
                    }
                    bool reduce = false;
                    const float diameter = item.diameter;
                    if (eligible && item.bounded && item.source == UINT32_MAX &&
                        !shadowLodExperiment()) {
                        reduce = volume.subpixelShadow(item.center, item.extent);
                    } else if (eligible && item.bounded && shadowLodExperiment() && diameter > 0 && focal > 0) {
                        const float x = item.lodCenter.x - volume.eye.x;
                        const float y = item.lodCenter.y - volume.eye.y;
                        const float z = item.lodCenter.z - volume.eye.z;
                        const float distance = std::sqrt(x * x + y * y + z * z);
                        reduce = distance > 12.f + diameter * 0.5f &&
                                 diameter * focal < 96.f * (distance - diameter * 0.5f);
                    }
                    kept.push_back({item.slot, item.source, tested, reduce});
                }
            }
            selected = version;
        }

        std::vector<Cell> cells;
        std::unordered_map<uint64_t, size_t> lookup;
        uint32_t first = 0;
        size_t count = 0;
        bool skin = false;
        bool ready = false;

        void add(const Item& item) {
            // Cell zero holds invalid bounds and skinned geometry. They are
            // never rejected. Group the other rows on a 16 m XZ grid.
            if (cells.empty()) {
                cells.emplace_back();
            }
            size_t index = 0;
            if (item.bounded) {
                const auto coord = [](float x) {
                    return uint32_t(int32_t(std::clamp(std::floor(x / 16.f), -1e9f, 1e9f)));
                };
                const uint64_t key = (uint64_t(coord(item.center.x)) << 32) |
                                     coord(item.center.z);
                const auto result = lookup.emplace(key, cells.size());
                index = result.first->second;
                if (result.second) {
                    cells.emplace_back();
                }
            }
            cells[index].add(item);
        }
    };
    std::unordered_map<std::string, MeshCells> meshes;
    uint64_t revision = 0, hierarchy = 0;
    size_t size = 0;
    bool wind = false;

    ShadowVolume::Query previous;
    uint64_t version = 0;
    float previousFocal = 0;

    void begin(size_t rows, bool active, const ShadowVolume::Query& query, float focal) {
        if (!version || !(previous == query) || previousFocal != focal) {
            RTPERF_FRAME_SCOPE("rayfusion.shadow.selection_miss");
            previous = query;
            previousFocal = focal;
            ++version;
        }
        const auto now = RayFusionScatter::placements.load(std::memory_order_relaxed);
        const auto tables = RayFusionScatter::windTables.load(std::memory_order_relaxed);
        if (revision != now || hierarchy != tables || size != rows || wind != active) {
            meshes.clear();
            revision = now;
            hierarchy = tables;
            size = rows;
            wind = active;
        }
    }
};
} // namespace Backend
