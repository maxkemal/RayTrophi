#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <cstddef>

namespace Vegetation {

// Same order as draft.axes. Each pickable wood grid uses the diagonal of
// PttWood's Batch::quad. Roots, shoots and decorative joint collars are omitted.
struct PlantDrawSurface {
    struct Grid {
        size_t first;
        size_t stride;
        size_t rows;
        float lo[3];
        float hi[3];
    };
    struct Hit {
        float distance = (std::numeric_limits<float>::max)();
        size_t axis = 0;
        size_t row = 0;
        float blend = 0;
    };
    std::vector<float> positions;
    std::vector<Grid> grids;

    constexpr void add(size_t first, size_t stride, size_t rows) {
        Grid grid{first, stride, rows, {}, {}};
        for (int k = 0; k < 3; ++k) {
            grid.lo[k] = grid.hi[k] = positions[3 * first + k];
            for (size_t i = first + 1; i < first + stride * rows; ++i) {
                const float p = positions[3 * i + k];
                grid.lo[k] = (std::min)(grid.lo[k], p);
                grid.hi[k] = (std::max)(grid.hi[k], p);
            }
        }
        grids.push_back(grid);
    }

    template<class V>
    constexpr bool nearest(const V& eye, const V& ray, Hit& hit) const {
        hit = {};
        bool found = false;
        const auto vertex = [&](size_t i) {
            return V(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]);
        };
        for (size_t axis = 0; axis < grids.size(); ++axis) {
            const Grid& g = grids[axis];
            float nearT = 0, farT = hit.distance;
            for (int k = 0; k < 3; ++k) {
                if (ray[k] > -1e-9f && ray[k] < 1e-9f) {
                    if (eye[k] < g.lo[k] || eye[k] > g.hi[k]) {
                        farT = -1;
                        break;
                    }
                    continue;
                }
                const float a = (g.lo[k] - eye[k]) / ray[k];
                const float b = (g.hi[k] - eye[k]) / ray[k];
                nearT = (std::max)(nearT, (std::min)(a, b));
                farT = (std::min)(farT, (std::max)(a, b));
            }
            if (nearT > farT) {
                continue;
            }
            for (size_t row = 0; row + 1 < g.rows; ++row) {
                for (size_t s = 0; s + 1 < g.stride; ++s) {
                    const size_t i = g.first + row * g.stride + s;
                    const V a = vertex(i);
                    const V ac = vertex(i + g.stride + 1) - a;
                    const auto test = [&](const V& e1, const V& e2, bool bothUpper) {
                        const V h = ray.cross(e2);
                        const float det = e1.dot(h);
                        if (det > -1e-12f && det < 1e-12f) {
                            return;
                        }
                        const V delta = eye - a;
                        const float u = delta.dot(h) / det;
                        const V q = delta.cross(e1);
                        const float v = ray.dot(q) / det;
                        if (u < -1e-6f || v < -1e-6f || u + v > 1.000001f) {
                            return;
                        }
                        const float t = e2.dot(q) / det;
                        if (t > 0 && t < hit.distance) {
                            const float blend = bothUpper ? u + v : v;
                            hit = {t, axis, row, std::clamp(blend, 0.f, 1.f)};
                            found = true;
                        }
                    };
                    test(vertex(i + 1) - a, ac, false);
                    test(ac, vertex(i + g.stride) - a, true);
                }
            }
        }
        return found;
    }
};
} // namespace Vegetation

