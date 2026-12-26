#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

namespace TerrainRaster {
struct Range {
    uint32_t first = 0, count = 0;
    float error = 0;
};
struct Tile {
    int base = 0;
    float lo[3]{}, hi[3]{};
    std::array<Range, 4> levels{};
};
struct Grid {
    std::vector<Tile> tiles;
};
struct Counts {
    uint64_t culled = 0, draws = 0, triangles = 0;
    std::array<uint64_t, 4> levels{};
};

namespace detail {
struct Point {
    int x, z;
};

// Split every boundary edge down to the original unit segments. A corner
// triangle can have two such edges, so process both resulting children.
inline void emit(std::vector<uint32_t>& indices, int stride, int w, int h,
                 Point a, Point b, Point c) {
    for (int i = 0; i < 3; ++i) {
        if ((a.x == b.x && (a.x == 0 || a.x == w) && std::abs(a.z-b.z) > 1) ||
            (a.z == b.z && (a.z == 0 || a.z == h) && std::abs(a.x-b.x) > 1)) {
            Point mid{(a.x+b.x)/2, (a.z+b.z)/2};
            emit(indices, stride, w, h, a, mid, c);
            emit(indices, stride, w, h, mid, b, c);
            return;
        }
        Point next = a;
        a = b;
        b = c;
        c = next;
    }
    for (Point p : {a,b,c}) {
        indices.push_back(uint32_t(p.z*stride+p.x));
    }
}

inline auto patterns(std::vector<uint32_t>& indices, int stride, int w, int h) {
    std::array<Range, 4> result{};
    for (int k = 0; k < 4; ++k) {
        int step = 1 << k;
        if (w%step || h%step) {
            break;
        }
        auto& range = result[k];
        range.first = uint32_t(indices.size());
        for (int z = 0; z < h; z += step) {
            for (int x = 0; x < w; x += step) {
                Point a{x,z}, b{x+step,z}, c{x+step,z+step}, d{x,z+step};
                emit(indices, stride, w, h, a, c, b);
                emit(indices, stride, w, h, a, d, c);
            }
        }
        range.count = uint32_t(indices.size()) - range.first;
    }
    return result;
}
} // namespace detail

// Only accept the exact welded TerrainManager grid. Prefix remains the canonical
// index stream for picking, RT and unsupported draw paths. Templates use baseVertex.
inline std::shared_ptr<Grid> build(const std::vector<float>& p, std::vector<uint32_t>& idx) {
    if (idx.size() < 6 || idx[1] < 3 || p.size()/3 > INT32_MAX) {
        return {};
    }
    int stride = int(idx[1]-1);
    if (stride < 2 || size_t(stride) > p.size()/3) {
        return {};
    }
    int rows = int(p.size()/3/stride);
    if (rows < 2 || size_t(rows)*stride*3 != p.size() ||
        size_t(rows-1)*(stride-1)*6 != idx.size() || idx.size() > UINT32_MAX-200000) {
        return {};
    }
    for (int z = 0; z < rows-1; ++z) {
        for (int x = 0; x < stride-1; ++x) {
            unsigned i = z*stride+x;
            unsigned j = i+stride;
            const auto* q = idx.data()+6ull*(z*(stride-1)+x);
            if (q[0]!=i || q[1]!=j+1 || q[2]!=i+1 || q[3]!=i || q[4]!=j || q[5]!=j+1) {
                return {};
            }
        }
    }
    auto grid = std::make_shared<Grid>();
    std::map<std::pair<int,int>, std::array<Range,4>> cache;
    // Most terrains are 2^N vertices. Use a thin full-resolution tail so the
    // 63-cell remainder does not force a full-detail strip around the world.
    auto span = [](int left) {
        return left >= 8 ? std::min(64, left-left%8) : left;
    };
    for (int z = 0; z < rows-1; z += span(rows-1-z)) {
        int h = span(rows-1-z);
        for (int x = 0; x < stride-1; x += span(stride-1-x)) {
            int w = span(stride-1-x);
            auto& tile = grid->tiles.emplace_back();
            tile.base = z*stride+x;
            auto& pattern = cache[{w,h}];
            if (!pattern[0].count) {
                pattern = detail::patterns(idx, stride, w, h);
            }
            tile.levels = pattern;
            auto y = [&](int a, int b) {
                return p[size_t(tile.base + b*stride + a)*3+1];
            };
            for (int b = 0; b <= h; ++b) {
                for (int a = 0; a <= w; ++a) {
                    auto point = p.data()+size_t(tile.base+b*stride+a)*3;
                    for (int axis = 0; axis < 3; ++axis) {
                        auto v = point[axis];
                        if (!(a || b)) {
                            tile.lo[axis] = tile.hi[axis] = v;
                        }
                        tile.lo[axis] = std::min(tile.lo[axis], v);
                        tile.hi[axis] = std::max(tile.hi[axis], v);
                    }
                }
            }
            // A coarse diagonal coincides with fine diagonals. Before stitching,
            // the extrema of the difference occur at original vertices. Stitch
            // corrections are bounded separately by the largest border residual.
            for (int k = 1; k < 4 && pattern[k].count; ++k) {
                int d = 1 << k;
                float residual = 0, border = 0;
                for (int b = 0; b <= h; ++b) {
                    for (int a = 0; a <= w; ++a) {
                        int i = std::min(w-d, a/d*d), j = std::min(h-d, b/d*d);
                        float u = float(a-i)/d, v = float(b-j)/d;
                        float coarse = (1-std::max(u,v))*y(i,j) + std::min(u,v)*y(i+d,j+d)
                                     + (u > v ? (u-v)*y(i+d,j) : (v-u)*y(i,j+d));
                        float error = std::abs(y(a,b)-coarse);
                        residual = std::max(residual, error);
                        if (!a || !b || a == w || b == h) {
                            border = std::max(border, error);
                        }
                    }
                }
                tile.levels[k].error = residual+border;
            }
        }
    }
    return grid;
}

// Homogeneous clip planes, padded for temporal jitter. Near-plane intersections
// use full resolution. A half-budget per surface bounds a direct LOD-to-LOD jump.
template<class Draw>
Counts select(const Grid& grid, const float (&m)[4][4], unsigned width, unsigned height,
              float pixels, Draw draw) {
    Counts stats;
    for (const auto& tile : grid.tiles) {
        unsigned outside = 63;
        float minW = 1e30f;
        for (int mask = 0; mask < 8; ++mask) {
            float clip[4]{};
            for (int r = 0; r < 4; ++r) {
                clip[r] = m[r][3];
                for (int j = 0; j < 3; ++j) {
                    clip[r] += m[r][j] * ((mask & (1<<j)) ? tile.hi[j] : tile.lo[j]);
                }
            }
            float w = clip[3];
            minW = std::min(minW, w);
            float pad = w + std::abs(w)*4.f/std::max(1u, std::min(width, height));
            outside &= (clip[0] < -pad) | ((clip[0] > pad)<<1) | ((clip[1] < -pad)<<2) |
                       ((clip[1] > pad)<<3) | ((clip[2] < -pad)<<4) | ((clip[2] > pad)<<5);
        }
        if (outside) {
            ++stats.culled;
            continue;
        }
        int chosen = 0;
        if (minW > 0.0001f) {
            float sx = width*(std::abs(m[0][1])+1.01f*std::abs(m[3][1]));
            float sy = height*(std::abs(m[1][1])+1.01f*std::abs(m[3][1]));
            float scale = std::hypot(sx, sy)/minW;
            for (int k = 3; k > 0; --k) {
                auto& r = tile.levels[k];
                if (r.count && r.error*scale <= pixels) {
                    chosen = k;
                    break;
                }
            }
        }
        const auto& range = tile.levels[chosen];
        draw(range, tile.base);
        ++stats.draws;
        ++stats.levels[chosen];
        stats.triangles += range.count/3;
    }
    return stats;
}
} // namespace TerrainRaster
