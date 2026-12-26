#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace Fauna::Render {
inline constexpr uint32_t rtTriangleCapacity = 98304;
inline constexpr uint32_t rtCreatureCapacity = 3072;

struct BudgetItem {
    float metres;
    uint32_t source;
    std::array<uint32_t, 3> triangles;
    uint32_t desired;
    uint32_t proxy; // coarsest procedural body, if even the model's last LOD is too big
    uint32_t chosen = 4; // 0..2 model (or original body), 3 proxy, 4 omitted
};
struct BudgetResult {
    uint32_t triangles = 0, drawn = 0, dropped = 0, reduced = 0, proxies = 0;
};

// Inputs are one record per eligible creature, never a vertex list. Reserve
// coarse representations before spending remaining triangles on near detail.
inline BudgetResult fitCreatures(std::span<BudgetItem> items,
                                 uint32_t limit = rtTriangleCapacity,
                                 uint32_t slots = rtCreatureCapacity) {
    BudgetResult result;
    std::sort(items.begin(), items.end(), [](const BudgetItem& a, const BudgetItem& b) {
        return a.metres == b.metres ? a.source < b.source : a.metres < b.metres;
    });
    for (auto& item : items) {
        item.chosen = 4;
        const auto left = limit - result.triangles;
        if (result.drawn < slots) {
            if (item.triangles[2] && item.triangles[2] <= left) {
                item.chosen = 2;
                result.triangles += item.triangles[2];
            } else if (item.proxy && item.proxy <= left) {
                item.chosen = 3;
                result.triangles += item.proxy;
                ++result.proxies;
            }
        }
        if (item.chosen == 4) {
            ++result.dropped;
        } else {
            ++result.drawn;
        }
    }
    for (auto& item : items) {
        if (item.chosen != 2) continue;
        const uint32_t other = result.triangles - item.triangles[2];
        for (uint32_t lod = item.desired; lod < 2; ++lod) {
            if (item.triangles[lod] && item.triangles[lod] <= limit - other) {
                item.chosen = lod;
                result.triangles = other + item.triangles[lod];
                break;
            }
        }
        if (item.chosen > item.desired) ++result.reduced;
    }
    return result;
}
} // namespace Fauna::Render
