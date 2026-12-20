// Ported from ProcThreeTree src/noise.js, commit 3f0e5cf63ac037567bad71b8d886efa21f92c377
// (MIT, Copyright (c) 2026 SamG-Coder and contributors). Texts: assets/licenses/procthreetree.

#include "Vegetation/PttNoise.h"
#include "Vegetation/PttRandom.h"

#include <limits>

namespace Vegetation::Ptt {
namespace {

constexpr int kTable = 65536;

double smooth(double x) { return x * x * (3.0 - 2.0 * x); }
double mix(double a, double b, double k) { return a + (b - a) * k; }
bool validLattice(int w, int h) { return w >= 1 && h >= 1 && w <= 256 && h <= 256; }

int wrap(int64_t i, int size) {
    const int64_t m = i % size;
    return static_cast<int>(m < 0 ? m + size : m);
}

} // namespace

NoiseSource::NoiseSource(double seed) : data_(kTable) {
    Random rng(seed);
    for (float& value : data_) value = static_cast<float>(rng());
}

const std::vector<double>& NoiseSource::neighbours(int w, int h) const {
    const int key = w * 256 + h;
    if (last_ && lastKey_ == key) return *last_;
    auto [it, inserted] = grids_.try_emplace(key);
    std::vector<double>& points = it->second;
    if (inserted) {
        points.reserve(static_cast<size_t>(w) * static_cast<size_t>(h) * 18u);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int j = -1; j <= 1; ++j)
                    for (int i = -1; i <= 1; ++i) {
                        const int k = wrap(y + j, h) * 256 + wrap(x + i, w);
                        points.push_back(i + static_cast<double>(data_[static_cast<size_t>(k)]));
                        points.push_back(j + static_cast<double>(data_[static_cast<size_t>((k + 8117) & (kTable - 1))]));
                    }
    }
    last_ = &points; // node-based map: the address stays valid
    lastKey_ = key;
    return points;
}

double NoiseSource::cells(double u, double v, int w, int h) const {
    if (!validLattice(w, h)) return std::numeric_limits<double>::quiet_NaN();
    const double x = u * w, y = v * h;
    const double ix = std::floor(x), iy = std::floor(y);
    const double fx = x - ix, fy = y - iy;
    const std::vector<double>& points = neighbours(w, h);
    const size_t start = (static_cast<size_t>(wrap(static_cast<int64_t>(iy), h)) * static_cast<size_t>(w) +
                          static_cast<size_t>(wrap(static_cast<int64_t>(ix), w))) * 18u;
    double first = 8.0, second = 8.0;
    for (size_t j = start; j < start + 18u; j += 2u) {
        const double dx = points[j] - fx, dy = points[j + 1u] - fy;
        const double d = dx * dx + dy * dy;
        if (d < first) {
            second = first;
            first = d;
        } else if (d < second) {
            second = d;
        }
    }
    return std::sqrt(second) - std::sqrt(first);
}

double NoiseSource::noise(double u, double v, int w, int h) const {
    if (!validLattice(w, h)) return std::numeric_limits<double>::quiet_NaN();
    const double x = u * w, y = v * h;
    const double i = std::floor(x), j = std::floor(y);
    const double a = smooth(x - i), b = smooth(y - j);
    const int l = wrap(static_cast<int64_t>(i), w);
    const int r = l + 1 == w ? 0 : l + 1;
    const int row = wrap(static_cast<int64_t>(j), h);
    const int d = row * 256;
    const int t = row + 1 == h ? 0 : d + 256;
    const auto at = [this](int index) { return static_cast<double>(data_[static_cast<size_t>(index)]); };
    return mix(mix(at(d + l), at(d + r), a), mix(at(t + l), at(t + r), a), b);
}

} // namespace Vegetation::Ptt
