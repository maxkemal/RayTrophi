// Standalone C++20. Include RayTrophiStudio/source/include, leave assertions enabled.
#include "../../RayTrophiStudio/source/src/Api/TerrainLodApi.h"
#include <cassert>
#include <iostream>
#include <set>

using namespace TerrainRaster;
struct Fixture {
    int n;
    std::vector<float> p;
    std::vector<uint32_t> indices;
    std::shared_ptr<Grid> grid;

    explicit Fixture(int side, bool flat = false) : n(side) {
        for (int z = 0; z < n; ++z) {
            for (int x = 0; x < n; ++x) {
                float y = flat ? 0.f : 3.f*std::sin(x*.2f)*std::cos(z*.1f);
                p.insert(p.end(), {float(x), y, float(z)});
                if (x+1 < n && z+1 < n) {
                    unsigned a = z*n+x, b = a+n;
                    indices.insert(indices.end(), {a,b+1,a+1,a,b,b+1});
                }
            }
        }
        auto original = indices;
        grid = build(p, indices);
        assert(grid && std::equal(original.begin(), original.end(), indices.begin()));
    }

    void check(const Tile& tile, const Range& range) {
        int w = int(tile.hi[0]-tile.lo[0]), h = int(tile.hi[2]-tile.lo[2]);
        using Edge = std::pair<int,int>;
        std::map<Edge, int> edges;
        int area = 0;
        for (unsigned k = range.first; k < range.first+range.count; k += 3) {
            int x[3], z[3];
            for (int j = 0; j < 3; ++j) {
                int id = indices.at(k+j);
                int next = indices.at(k+(j+1)%3);
                assert(size_t(tile.base+id)*3 < p.size());
                x[j] = id%n;
                z[j] = id/n;
                assert(x[j] <= w && z[j] <= h);
                ++edges[std::minmax(id,next)];
            }
            int twice = (z[1]-z[0])*(x[2]-x[0]) - (x[1]-x[0])*(z[2]-z[0]);
            assert(twice > 0);
            area += twice;
        }
        assert(area == 2*w*h);
        int boundary = 0;
        for (auto [edge, count] : edges) {
            auto [a,b] = edge;
            if (count == 1) {
                assert((b-a == 1 && (a/n == 0 || a/n == h)) ||
                       (b-a == n && (a%n == 0 || a%n == w)));
                ++boundary;
            } else {
                assert(count == 2);
            }
        }
        assert(boundary == 2*(w+h));
    }
};

int main() {
    Fixture f(136);
    int tests = 0;
    for (auto& tile : f.grid->tiles) {
        for (auto& range : tile.levels) {
            if (range.count) {
                f.check(tile, range);
                ++tests;
            }
        }
    }
    float vp[4][4] = {{.01f,0,0,-.7f}, {0,0,.01f,-.7f}, {}, {0,0,0,1}};
    auto noop = [](const Range&, int) {};
    unsigned changes = 0;
    std::map<int,Range> previous;
    float worst = 0;
    for (int frame = 0; frame < 200; ++frame) {
        vp[1][1] = .00001f * std::pow(1.05f, float(frame));
        auto a = TerrainRaster::select(*f.grid, vp, 1080, 1080, .75f,
            [&](const Range& r, int base) {
                if (previous.count(base) && r.first != previous[base].first) {
                    ++changes;
                    float bound = (previous[base].error+r.error)*540*vp[1][1];
                    worst = std::max(worst, bound);
                    assert(bound < .75f);
                }
                previous[base] = r;
            });
        auto b = TerrainRaster::select(*f.grid, vp, 1080, 1080, .75f,
            [&](const Range& r, int base) { assert(previous.at(base).first == r.first); });
        assert(a.levels == b.levels && a.triangles == b.triangles);
    }
    assert(changes > 0);
    vp[0][3] = 2;
    assert(TerrainRaster::select(*f.grid, vp, 1080, 1080, .75f, noop).draws == 0);
    Fixture big(2048, true);
    vp[0][0] = vp[1][2] = .0009f;
    vp[1][1] = 0;
    vp[0][3] = vp[1][3] = -.9f;
    auto flat = TerrainRaster::select(*big.grid, vp, 1920, 1080, .75f, noop);
    assert(flat.triangles < 8380418/4);
    auto stride2 = *big.grid;
    for (auto& t : stride2.tiles) {
        t.levels[2].count = t.levels[3].count = 0;
    }
    auto medium = TerrainRaster::select(stride2, vp, 1920, 1080, .75f, noop);
    auto before = rtapi::terrainRasterLod();
    assert(rtapi::setTerrainRasterLodIpc({{"pixels", 4}}).contains("__error"));
    assert(rtapi::terrainRasterLod() == before);
    assert(rtapi::terrainRasterLod({{"enabled", false}})["enabled"] == false);
    std::cout << "patterns " << tests << " changes " << changes << " worst_px_bound " << worst
              << " stride2 " << medium.triangles << " flat " << flat.triangles
              << " draws " << flat.draws << " extra_indices " << big.indices.size()-8380418*3
              << std::endl;
}
