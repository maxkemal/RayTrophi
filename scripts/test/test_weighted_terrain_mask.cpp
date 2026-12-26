// Standalone C++17 test. Add RayTrophiStudio/source/include to the include path.
#include "../../RayTrophiStudio/source/src/Scene/WeightedTerrainMask.h"
#include <cassert>
#include <iostream>
#include <unordered_map>

using namespace FoliageGPU;
using Point = std::pair<float, float>;

int main() {
    constexpr int n = 2048;
    std::vector<float> field(n*n);
    auto splat = [](float u, float v) {
        return u >= .5f && v < .5f ? .5f : 0.f;
    };
    MaskProposal empty;
    empty.build(&field, n, n, 0, 0, splat);
    assert(empty.empty());
    for (int z = 0; z < n; ++z) {
        for (int x = 1024; x < 1034; ++x) {
            field[z*n+x] = z < n/2 ? .25f : 1.f;
        }
    }
    auto fill = [&]() {
        MaskProposal proposal;
        proposal.build(&field, n, n, 0, 0, splat);
        std::unordered_multimap<int, Point> grid;
        std::vector<Point> points;
        int low = 0;
        constexpr uint32_t seed = 42;
        constexpr float spacing = .2f;
        for (uint32_t i = 0; i < terrainCandidateCount(60000) && points.size() < 60000; ++i) {
            float u = candidateRandom01(seed, i, 2);
            float v = candidateRandom01(seed, i, 3);
            float bound = proposal.sample(seed, i, u, v);
            float x = u*(n-1), z = v*(n-1);
            if (z < 2 || z > n-3) {
                continue;
            }
            assert(x >= 1023 && x <= 1034);
            auto row = [&](int j) {
                int k = j*n + int(x);
                return field[k]*(1-(x-int(x))) + field[k+1]*(x-int(x));
            };
            float weight = row(int(z))*(1-(z-int(z))) + row(int(z)+1)*(z-int(z));
            if (weight <= 0 || candidateRandom01(seed, i, 0)*bound > weight) {
                continue;
            }
            x = u*2400;
            z = v*2400;
            int key = int(x/spacing) + 16384*int(z/spacing);
            bool clear = true;
            for (int j = -1; j <= 1; ++j) {
                for (int k = -1; k <= 1; ++k) {
                    auto range = grid.equal_range(key + k + 16384*j);
                    for (auto p = range.first; p != range.second; ++p) {
                        float dx = x-p->second.first, dz = z-p->second.second;
                        clear &= dx*dx + dz*dz >= spacing*spacing;
                    }
                }
            }
            if (clear) {
                points.emplace_back(x, z);
                grid.emplace(key, points.back());
                low += v < .5f;
            }
        }
        std::cout << points.size() << " accepted, low-weight half " << low << '\n';
        assert(points.size() >= 57000 && low >= 11000 && low <= 15000);
        return points;
    };
    auto first = fill();
    auto second = fill();
    assert(first == second);
    for (bool mixed : {false, true}) {
        MaskProposal painted;
        painted.build(mixed ? &field : nullptr, n, n, 65, 33, splat);
        for (unsigned i = 0; i < 500; ++i) {
            float u = .5f, v = .5f;
            assert(painted.sample(42, i, u, v) > 0);
            assert(splat(u, v) > 0);
        }
    }
}
