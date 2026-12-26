#pragma once
#include "GpuFoliageScatter.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace FoliageGPU {
// Each bin covers one bilinear density cell, or one splat texel if splat is
// the only mask. Propose by its upper bound, then accept weight / bound.
// This retains the original distribution instead of squaring the mask.
class MaskProposal {
    struct Bin {
        double end;
        unsigned cell;
        float bound;
    };
    int nx = 0, nz = 0;
    std::vector<Bin> bins;

public:
    bool enabled() const { return nx > 0; }
    bool empty() const { return bins.empty(); }

    template<class Splat>
    void build(const std::vector<float>* density, int width, int height,
               int texWidth, int texHeight, Splat splat) {
        const int sx = texWidth-1, sz = texHeight-1;
        const bool painted = sx > 0 && sz > 0;
        if (!density && !painted) {
            return;
        }
        nx = density ? width-1 : sx;
        nz = density ? height-1 : sz;
        double total = 0;
        for (int z = 0; z < nz; ++z) {
            for (int x = 0; x < nx; ++x) {
                float ceiling = 1.f;
                if (density) {
                    const auto& f = *density;
                    size_t i = size_t(z)*width+x;
                    ceiling = std::max({f[i], f[i+1], f[i+width], f[i+width+1]});
                    ceiling = std::clamp(ceiling, 0.f, 1.f);
                }
                if (!(ceiling > 0.f)) {
                    continue;
                }
                if (painted) {
                    int x0 = int(int64_t(x)*sx/nx);
                    int x1 = int((int64_t(x+1)*sx-1)/nx);
                    int y0 = int(int64_t(nz-z-1)*sz/nz);
                    int y1 = int((int64_t(nz-z)*sz-1)/nz);
                    float peak = 0;
                    for (int y = y0; y <= y1; ++y) {
                        for (int tx = x0; tx <= x1; ++tx) {
                            peak = std::max(peak, splat((tx+0.5f)/sx, 1.f-(y+0.5f)/sz));
                        }
                    }
                    if (peak < 0.2f) {
                        continue;
                    }
                    ceiling *= peak;
                }
                total += ceiling;
                bins.push_back({total, unsigned(z*nx+x), ceiling});
            }
        }
    }

    float sample(uint32_t seed, uint32_t candidate, float& u, float& v) const {
        if (!enabled()) {
            return 1.f;
        }
        if (empty()) {
            return 0.f;
        }
        const double pick = candidateRandomBits(seed, candidate, 37) *
                            (1.0/4294967296.0) * bins.back().end;
        auto it = std::upper_bound(bins.begin(), bins.end(), pick,
            [](double value, const Bin& bin) { return value < bin.end; });
        if (it == bins.end()) {
            return 0.f;
        }
        u = float((it->cell%nx+double(u))/nx);
        v = float((it->cell/nx+double(v))/nz);
        return it->bound;
    }
};
} // namespace FoliageGPU
