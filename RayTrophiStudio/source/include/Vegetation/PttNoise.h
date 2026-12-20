#pragma once
// Ported from ProcThreeTree src/noise.js, commit 3f0e5cf63ac037567bad71b8d886efa21f92c377
// (MIT, Copyright (c) 2026 SamG-Coder and contributors). Texts: assets/licenses/procthreetree.

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace Vegetation::Ptt {

// Tiling value and cellular noise over a seeded 256 x 256 table.
// w and h are the lattice size, 1..256; other sizes return NaN.
// cells() fills a cache, so one source must not be shared between threads.
class NoiseSource {
public:
    explicit NoiseSource(double seed);
    NoiseSource(const NoiseSource&) = delete; // last_ points into grids_
    NoiseSource& operator=(const NoiseSource&) = delete;

    double noise(double u, double v, int w, int h) const;
    double cells(double u, double v, int w, int h) const;

private:
    const std::vector<double>& neighbours(int w, int h) const;

    std::vector<float> data_; // Float32Array upstream
    mutable std::unordered_map<int, std::vector<double>> grids_;
    mutable const std::vector<double>* last_ = nullptr;
    mutable int lastKey_ = 0;
};

} // namespace Vegetation::Ptt
