#include "CreatureBudget.h"
#include <cassert>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>

using namespace Fauna::Render;
int main() {
    std::vector<BudgetItem> group;
    for (uint32_t i = 0; i < 60; ++i) {
        group.push_back({60.f - i, i, {9702, 3234, 971}, 0, 840});
    }
    auto result = fitCreatures(group);
    assert(!result.dropped && result.reduced && result.triangles <= rtTriangleCapacity);
    assert(group.front().source == 59 && group.front().chosen == 0);
    std::cout << "60 models, triangles=" << result.triangles << " reduced=" << result.reduced
              << " dropped=" << result.dropped << "\n";
    group.back().metres = 0;
    group.back().triangles = {1000000, 550000, 100000};
    result = fitCreatures(group);
    assert(group.front().chosen == 3 && result.proxies == 1 && result.drawn == 60);
    result = fitCreatures(group, 840, 1);
    assert(result.drawn == 1 && result.dropped == 59 && group.front().chosen == 3);
    std::mt19937 rng(909);
    for (int round = 0; round < 1000; ++round) {
        group.clear();
        const uint32_t size = 1 + rng() % 200;
        for (uint32_t i = 0; i < size; ++i) {
            uint32_t n = 1 + rng() % 400000;
            group.push_back({float(rng() % 100), i, {n, 1 + n / 3, 1 + n / 10},
                             uint32_t(rng() % 3), 840});
        }
        result = fitCreatures(group);
        assert(group.front().chosen != 4);
        uint32_t sum = 0, missed = 0;
        for (auto& item : group) {
            if (item.chosen == 4) {
                ++missed;
            } else {
                sum += item.chosen == 3 ? item.proxy : item.triangles[item.chosen];
            }
        }
        assert(sum == result.triangles && sum <= rtTriangleCapacity);
        assert(result.dropped == missed && missed + result.drawn == size);
    }
    group.assign(4000, BudgetItem{1, 0, {1, 1, 1}, 0, 840});
    result = fitCreatures(group);
    assert(result.drawn == 3072 && result.dropped == 928);
    std::cout << "PASS budget, nearest proxy, row limit, 1000 randomized scenes\n";
}
