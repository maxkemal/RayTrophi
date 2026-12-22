#include "Water/WaterRiverFlow.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>

namespace Water {

namespace {

constexpr float kGravity = 9.81f;

float smooth01(float a, float b, float x) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Metric distance to the marked nodes (two-pass chamfer).
std::vector<float> distanceTo(const RiverFlowGrid& g, const std::vector<uint8_t>& mark) {
    std::vector<float> d(g.count(), 1.0e6f);
    for (size_t i = 0; i < d.size(); ++i) {
        if (mark[i]) d[i] = 0.0f;
    }
    const int rows = static_cast<int>(g.rows), cols = static_cast<int>(g.cols);
    auto relax = [&](int r, int c, int dr, int dc) {
        const int rr = r + dr, cc = c + dc;
        if (rr < 0 || cc < 0 || rr >= rows || cc >= cols) return;
        const float a = g.cellAlong * static_cast<float>(dr);
        const float b = g.cellCross(static_cast<uint32_t>(r)) * static_cast<float>(dc);
        float& v = d[g.index(static_cast<uint32_t>(r), static_cast<uint32_t>(c))];
        v = (std::min)(v, d[g.index(static_cast<uint32_t>(rr), static_cast<uint32_t>(cc))] +
                              std::sqrt(a * a + b * b));
    };
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) { relax(r, c, -1, 0); relax(r, c, 0, -1); relax(r, c, -1, -1); relax(r, c, -1, 1); }
        for (int c = cols - 1; c >= 0; --c) relax(r, c, 0, 1);
    }
    for (int r = rows - 1; r >= 0; --r) {
        for (int c = cols - 1; c >= 0; --c) { relax(r, c, 1, 0); relax(r, c, 0, 1); relax(r, c, 1, 1); relax(r, c, 1, -1); }
        for (int c = 0; c < cols; ++c) relax(r, c, 0, -1);
    }
    return d;
}

// Wall components that touch neither bank edge nor a river end: rocks in the stream.
std::vector<uint8_t> freeObstacles(const RiverFlowGrid& g, const std::vector<uint8_t>& wall, uint32_t& count) {
    std::vector<uint8_t> state(g.count(), 0);  // 1 = visited
    std::vector<uint8_t> out(g.count(), 0);
    std::vector<size_t> stack, comp;
    count = 0;
    for (size_t seed = 0; seed < g.count(); ++seed) {
        if (!wall[seed] || state[seed]) continue;
        comp.clear();
        stack.assign(1, seed);
        state[seed] = 1;
        bool bank = false;
        while (!stack.empty()) {
            const size_t i = stack.back();
            stack.pop_back();
            comp.push_back(i);
            const int r = static_cast<int>(i / g.cols), c = static_cast<int>(i % g.cols);
            if (c == 0 || c + 1 == static_cast<int>(g.cols)) bank = true;
            for (int k = 0; k < 4; ++k) {
                const int rr = r + (k == 0) - (k == 1), cc = c + (k == 2) - (k == 3);
                if (rr < 0 || cc < 0 || rr >= static_cast<int>(g.rows) || cc >= static_cast<int>(g.cols)) continue;
                const size_t j = g.index(static_cast<uint32_t>(rr), static_cast<uint32_t>(cc));
                if (wall[j] && !state[j]) { state[j] = 1; stack.push_back(j); }
            }
        }
        if (bank) continue;
        ++count;
        for (size_t i : comp) out[i] = 1;
    }
    return out;
}

} // namespace

Vec3 RiverFlowGrid::position(uint32_t r, uint32_t c) const {
    const RiverRing& k = ring[r];
    const float lat = ((static_cast<float>(c) + 0.5f) / static_cast<float>(cols) - 0.5f) * k.width;
    return Vec3(k.center.x + k.right.x * lat, k.center.y, k.center.z + k.right.z * lat);
}

RiverFlowGrid makeRiverFlowGrid(const RiverCurve& curve, const RiverFlowGridOptions& o) {
    RiverFlowGrid g;
    if (!curve.valid() || !(curve.length > 0.0f)) return g;
    const float cell = (std::max)(o.targetCellMeters, 0.05f);
    g.rows = static_cast<uint32_t>(std::clamp(std::ceil(curve.length / cell), 16.0f, static_cast<float>(o.maxRows)));
    g.cols = static_cast<uint32_t>(std::clamp(std::ceil(curve.maxWidth / cell),
                                              static_cast<float>(o.minCols), static_cast<float>(o.maxCols)));
    g.cellAlong = curve.length / static_cast<float>(g.rows);
    g.ring.reserve(g.rows);
    for (uint32_t r = 0; r < g.rows; ++r) {
        g.ring.push_back(curve.at((static_cast<float>(r) + 0.5f) * g.cellAlong));
    }
    return g;
}

uint64_t riverGroundHash(const RiverFlowGrid& grid, const RiverGround& ground) {
    uint64_t h = 0xcbf29ce484222325ull ^ (static_cast<uint64_t>(grid.rows) << 32 | grid.cols);
    for (size_t i = 0; i < ground.bed.size(); ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &ground.bed[i], sizeof(u));
        h = (h ^ u ^ (static_cast<uint64_t>(ground.solid[i]) << 40)) * 0x100000001b3ull;
        h ^= h >> 31;
    }
    return h;
}

RiverFlowField solveRiverFlow(const RiverCurve& curve, const RiverFlowGrid& g, const RiverGround& ground) {
    RiverFlowField out;
    out.bodyId = curve.bodyId;
    out.curveHash = curve.hash;
    if (g.rows < 2u || g.cols < 2u || ground.bed.size() != g.count() || ground.solid.size() != g.count()) {
        out.stats.lastIssue = "empty river grid";
        return out;
    }
    out.groundHash = riverGroundHash(g, ground);
    const uint32_t R = g.rows, C = g.cols;
    const size_t N = g.count();
    RiverFlowStats& st = out.stats;
    st.rows = R; st.cols = C; st.cellAlongMeters = g.cellAlong;

    // ── Depth and walls. Where no ground was read the authored parabola is the bed.
    std::vector<float> h(N, 0.0f);
    std::vector<uint8_t> wall(N, 0);
    for (uint32_t r = 0; r < R; ++r) {
        const RiverRing& ring = g.ring[r];
        for (uint32_t c = 0; c < C; ++c) {
            const size_t i = g.index(r, c);
            if (ring.inFall) {
                // A falling sheet has its own thickness; the ground far below
                // is not its bed. Only what breaks through it is a wall.
                wall[i] = ground.solid[i] ? 1 : 0;
                h[i] = wall[i] ? 0.0f : ring.depth;
                st.solidNodes += wall[i];
                continue;
            }
            const float lat = 2.0f * (static_cast<float>(c) + 0.5f) / static_cast<float>(C) - 1.0f;
            float d = ring.depth * (std::max)(1.0f - lat * lat, 0.02f);
            if (ground.bed[i] > kRiverNoGround) {
                d = ring.center.y - ground.bed[i];
                ++st.groundNodes;
            }
            if (ground.solid[i] || d < kRiverDryDepth) {
                wall[i] = 1;
                ++st.solidNodes;
            } else {
                h[i] = (std::min)(d, 40.0f);
            }
        }
    }
    const std::vector<uint8_t> rock = freeObstacles(g, wall, st.obstacles);

    // ── Conductances. K = h^(5/3) (Manning); a wall leaks a little so that a
    //    fully dammed section still connects the two reaches instead of
    //    leaving a floating (singular) one.
    std::vector<double> K(N);
    double kSum = 0.0;
    size_t kCount = 0;
    for (size_t i = 0; i < N; ++i) {
        if (wall[i] || g.ring[i / C].inFall) continue;
        K[i] = std::pow(static_cast<double>(h[i]), 5.0 / 3.0);
        kSum += K[i];
        ++kCount;
    }
    // Falling water has no bed friction: it passes on what the lip gives it.
    for (size_t i = 0; i < N; ++i) {
        if (!wall[i] && g.ring[i / C].inFall) K[i] = kCount > 0 ? kSum / static_cast<double>(kCount) : 1.0;
    }
    if (std::find(wall.begin(), wall.end(), uint8_t{0}) == wall.end()) {
        st.blockedRows = R;
        st.lastIssue = "the whole river lies under the ground";
        return out;
    }
    const double kMean = kCount > 0 ? kSum / static_cast<double>(kCount) : 1.0;
    for (size_t i = 0; i < N; ++i) K[i] = wall[i] ? 1.0e-5 : (std::max)(K[i] / kMean, 1.0e-4);
    auto harmonic = [](double a, double b) { return 2.0 * a * b / (a + b); };
    std::vector<double> ga(N, 0.0), gc(N, 0.0); // face to row r+1 / to column c+1
    for (uint32_t r = 0; r < R; ++r) {
        const double dl = g.cellCross(r);
        for (uint32_t c = 0; c < C; ++c) {
            const size_t i = g.index(r, c);
            if (r + 1u < R) {
                const double dlf = 0.5 * (dl + g.cellCross(r + 1u));
                ga[i] = harmonic(K[i], K[g.index(r + 1u, c)]) * dlf / g.cellAlong;
            }
            if (c + 1u < C) gc[i] = harmonic(K[i], K[i + 1u]) * g.cellAlong / dl;
        }
    }

    // ── Solve div(K grad p) = 0 with unit discharge in at the source and out
    //    at the mouth. The start is the exact 1D solution (every section
    //    carries 1), so relaxation only has local disturbances to spread;
    //    the section correction keeps the long mode exact while it does.
    std::vector<double> p(N, 0.0), src(N, 0.0);
    for (uint32_t pass = 0; pass < 2u; ++pass) {
        const uint32_t r = pass == 0u ? 0u : R - 1u;
        double sum = 0.0;
        for (uint32_t c = 0; c < C; ++c) sum += K[g.index(r, c)];
        for (uint32_t c = 0; c < C; ++c) src[g.index(r, c)] += (pass == 0u ? 1.0 : -1.0) * K[g.index(r, c)] / sum;
    }
    std::vector<double> rowG(R, 0.0);
    for (uint32_t r = 0; r + 1u < R; ++r) {
        for (uint32_t c = 0; c < C; ++c) rowG[r] += ga[g.index(r, c)];
    }
    std::vector<double> rowShift(R, 0.0);
    auto sectionCorrection = [&]() {
        for (uint32_t r = 0; r + 1u < R; ++r) {
            double flux = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                const size_t i = g.index(r, c);
                flux += ga[i] * (p[i] - p[i + C]);
            }
            rowShift[r + 1u] = rowShift[r] - (1.0 - flux) / rowG[r];
        }
        for (uint32_t r = 1; r < R; ++r) {
            for (uint32_t c = 0; c < C; ++c) p[g.index(r, c)] += rowShift[r];
        }
    };
    sectionCorrection(); // from p = 0: the 1D solution

    auto residualAt = [&](uint32_t r, uint32_t c, double& diag) {
        const size_t i = g.index(r, c);
        double sum = src[i];
        diag = 0.0;
        if (r > 0u)      { const double k = ga[i - C];  sum += k * (p[i - C] - p[i]);  diag += k; }
        if (r + 1u < R)  { const double k = ga[i];      sum += k * (p[i + C] - p[i]);  diag += k; }
        if (c > 0u)      { const double k = gc[i - 1u]; sum += k * (p[i - 1u] - p[i]); diag += k; }
        if (c + 1u < C)  { const double k = gc[i];      sum += k * (p[i + 1u] - p[i]); diag += k; }
        return sum;
    };
    constexpr uint32_t kMaxSweeps = 240u;
    constexpr double kOmega = 1.75;
    for (uint32_t sweep = 0; sweep < kMaxSweeps; ++sweep) {
        for (uint32_t color = 0; color < 2u; ++color) {
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t c = (r + color) & 1u; c < C; c += 2u) {
                    double diag = 0.0;
                    const double res = residualAt(r, c, diag);
                    if (diag > 0.0) p[g.index(r, c)] += kOmega * res / diag;
                }
            }
        }
        st.sweeps = sweep + 1u;
        if ((sweep & 7u) == 7u) {
            sectionCorrection();
            double worst = 0.0;
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t c = 0; c < C; ++c) {
                    double diag = 0.0;
                    worst = (std::max)(worst, std::fabs(residualAt(r, c, diag)));
                }
            }
            st.residual = static_cast<float>(worst * C); // mean face flux is 1 / C
            if (st.residual < 0.01f) break;
        }
    }

    // ── Velocity (unit discharge) at the nodes, and the section means.
    std::vector<float> va(N, 0.0f), vc(N, 0.0f);
    std::vector<double> area(R, 0.0);
    for (uint32_t r = 0; r < R; ++r) {
        const double dl = g.cellCross(r);
        for (uint32_t c = 0; c < C; ++c) {
            const size_t i = g.index(r, c);
            if (wall[i]) continue;
            area[r] += h[i] * dl;
            const double in = r > 0u ? ga[i - C] * (p[i - C] - p[i]) : src[i];
            const double outF = r + 1u < R ? ga[i] * (p[i] - p[i + C]) : -src[i];
            const double left = c > 0u ? gc[i - 1u] * (p[i - 1u] - p[i]) : 0.0;
            const double right = c + 1u < C ? gc[i] * (p[i] - p[i + 1u]) : 0.0;
            const double depth = (std::max)(static_cast<double>(h[i]), 0.05);
            va[i] = static_cast<float>(0.5 * (in + outF) / (depth * dl));
            vc[i] = static_cast<float>(0.5 * (left + right) / (depth * g.cellAlong));
        }
        if (!(area[r] > 0.0)) ++st.blockedRows;
    }
    // Section mean over a window of a few widths: the authored speed is the
    // reach's; what narrows or shoals within it speeds the water up.
    std::vector<double> prefix(R + 1u, 0.0), prefixN(R + 1u, 0.0);
    for (uint32_t r = 0; r < R; ++r) {
        const bool counts = area[r] > 0.0 && !g.ring[r].inFall; // a thin sheet is no section of the reach
        prefix[r + 1u] = prefix[r] + (counts ? area[r] : 0.0);
        prefixN[r + 1u] = prefixN[r] + (counts ? 1.0 : 0.0);
    }
    for (uint32_t r = 0; r < R; ++r) {
        const float u0 = g.ring[r].speed;
        const uint32_t half = static_cast<uint32_t>((std::max)(2.0f * g.ring[r].width / g.cellAlong, 2.0f));
        const uint32_t lo = r > half ? r - half : 0u, hi = (std::min)(r + half + 1u, R);
        const double cnt = prefixN[hi] - prefixN[lo];
        const double meanArea = cnt > 0.0 ? (prefix[hi] - prefix[lo]) / cnt : 0.0;
        for (uint32_t c = 0; c < C; ++c) {
            const size_t i = g.index(r, c);
            if (g.ring[r].inFall) { // the curve's ballistic speed
                va[i] = wall[i] ? 0.0f : u0;
                vc[i] = 0.0f;
                continue;
            }
            float a = static_cast<float>(va[i] * meanArea) * u0;
            float b = static_cast<float>(vc[i] * meanArea) * u0;
            const float cap = (std::min)(3.0f * u0, 12.0f);
            const float s = std::sqrt(a * a + b * b);
            if (s > cap && s > 0.0f) { a *= cap / s; b *= cap / s; }
            va[i] = a;
            vc[i] = b;
        }
    }

    const std::vector<float> dWall = distanceTo(g, wall);
    const std::vector<float> dRock = distanceTo(g, rock);

    // ── Plunge pools (W6b): boiling water where a fall lands.
    std::vector<float> boil(R, 0.0f);
    for (const RiverFall& fall : curve.falls) {
        for (uint32_t r = 0; r < R; ++r) {
            const float past = (static_cast<float>(r) + 0.5f) * g.cellAlong - fall.alongBase;
            if (past < -g.cellAlong) continue;
            const float d = (std::max)(past, 0.0f) / fall.poolRadius;
            if (d > 5.0f) break;
            boil[r] = (std::max)(boil[r], fall.strength * std::exp(-d * d * 0.7f));
        }
    }

    // ── Wake and foam, marched downstream once: each node takes what the water
    //    arriving at it carried, decays it, and adds its own sources.
    std::vector<float> wake(N, 0.0f), wakeLen(N, 0.0f), foam(N, 0.0f), froude(N, 0.0f);
    for (uint32_t r = 0; r < R; ++r) {
        const RiverRing& ring = g.ring[r];
        const float u0 = (std::max)(ring.speed, 0.05f);
        const float dl = g.cellCross(r);
        for (uint32_t c = 0; c < C; ++c) {
            const size_t i = g.index(r, c);
            if (wall[i]) continue;
            const float speed = std::sqrt(va[i] * va[i] + vc[i] * vc[i]);
            froude[i] = speed / std::sqrt(kGravity * (std::max)(h[i], 0.05f));
            float w = 0.0f, len = 0.0f, f = 0.0f, frUp = froude[i];
            if (r > 0u) {
                // Upstream foot of the streamline, plus a little lateral mixing.
                const float drift = std::clamp(vc[i] / (std::max)(va[i], 0.35f * u0) * g.cellAlong / dl, -3.0f, 3.0f);
                auto fetch = [&](const std::vector<float>& a, float x) {
                    x = std::clamp(x, 0.0f, static_cast<float>(C - 1u));
                    const uint32_t c0 = static_cast<uint32_t>(x);
                    const uint32_t c1 = (std::min)(c0 + 1u, C - 1u);
                    const float t = x - static_cast<float>(c0);
                    return a[g.index(r - 1u, c0)] * (1.0f - t) + a[g.index(r - 1u, c1)] * t;
                };
                const float x = static_cast<float>(c) - drift;
                const float mixing = (std::min)(0.04f * g.cellAlong / dl, 0.25f);
                auto carried = [&](const std::vector<float>& a) {
                    return fetch(a, x) * (1.0f - 2.0f * mixing) + (fetch(a, x - 1.0f) + fetch(a, x + 1.0f)) * mixing;
                };
                len = carried(wakeLen);
                w = carried(wake) * std::exp(-g.cellAlong / (std::max)(len, 0.3f));
                f = carried(foam) * std::exp(-g.cellAlong / (std::max)(speed, 0.5f * u0) / 2.2f);
                const size_t up = i - C;
                if (!wall[up]) frUp = froude[up];
                if (wall[up]) {
                    // Behind a wall: the run of wall nodes across is its width.
                    uint32_t a = c, b = c;
                    while (a > 0u && wall[g.index(r - 1u, a - 1u)]) --a;
                    while (b + 1u < C && wall[g.index(r - 1u, b + 1u)]) ++b;
                    const float width = (std::min)(static_cast<float>(b - a + 1u) * dl, 0.4f * ring.width);
                    w = (std::max)(w, rock[up] ? 0.85f : 0.45f);
                    len = (std::max)(len, 2.5f * width);
                    f = (std::max)(f, smooth01(0.4f, 2.2f, u0) * (rock[up] ? 0.85f : 0.5f));
                }
            }
            wake[i] = w;
            wakeLen[i] = len;
            // Water shearing past a rock, supercritical rapids, the jump where
            // they slow down again, and what the author asked for.
            const float rim = std::exp(-dRock[i] / 0.35f) * smooth01(0.5f, 2.4f, (std::max)(speed, 0.6f * u0)) * 0.9f;
            const float bank = std::exp(-dWall[i] / 0.2f) * smooth01(0.5f, 2.4f, speed) * 0.6f;
            const float rapid = smooth01(0.75f, 1.5f, froude[i]) * 0.8f;
            const float jump = (frUp > 1.0f && froude[i] < 0.85f * frUp) ? 0.85f : 0.0f;
            foam[i] = std::clamp((std::max)({f, rim, bank, rapid, jump, ring.foam * 0.8f, boil[r]}), 0.0f, 1.0f);
        }
    }

    // ── Surface offset near rocks: Bernoulli against the authored speed, so
    //    the water stands u^2/2g high where a rock stops it and dips where it
    //    races past. Bank friction is not Bernoulli: rocks only.
    std::vector<float> eta(N, 0.0f);
    for (uint32_t r = 0; r < R; ++r) {
        const float u0 = g.ring[r].speed;
        const float head = u0 * u0 / (2.0f * kGravity);
        for (uint32_t c = 0; c < C; ++c) {
            const size_t i = g.index(r, c);
            if (wall[i]) continue;
            const float nearRock = std::exp(-dRock[i] / 0.9f);
            const float v2 = va[i] * va[i] + vc[i] * vc[i];
            const float bern = head - v2 / (2.0f * kGravity);
            const float e = bern * (1.0f - wake[i]) - 0.35f * head * wake[i];
            eta[i] = std::clamp(e * nearRock, -0.25f, 0.35f);
        }
    }
    // The wake runs slower than the solve says; the shear foam above used the undamped speed.
    for (size_t i = 0; i < N; ++i) {
        const float k = 1.0f - 0.9f * wake[i];
        va[i] *= k;
        vc[i] *= k;
    }
    // Carry the surface two nodes under the rocks, so the piled water meets
    // them instead of dropping to the still level at the last node.
    std::vector<uint8_t> known(N, 0);
    for (size_t i = 0; i < N; ++i) known[i] = wall[i] ? 0 : 1;
    for (int pass = 0; pass < 2; ++pass) {
        const std::vector<uint8_t> before = known;
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t c = 0; c < C; ++c) {
                const size_t i = g.index(r, c);
                if (before[i]) continue;
                float se = 0.0f, sf = 0.0f, n = 0.0f;
                auto take = [&](size_t j) { if (before[j]) { se += eta[j]; sf += foam[j]; n += 1.0f; } };
                if (r > 0u) take(i - C);
                if (r + 1u < R) take(i + C);
                if (c > 0u) take(i - 1u);
                if (c + 1u < C) take(i + 1u);
                if (n > 0.0f) { eta[i] = se / n; foam[i] = sf / n; known[i] = 1; }
            }
        }
    }

    // ── Pack: texture x = row (downstream), y = column.
    out.rows = R;
    out.cols = C;
    out.length = curve.length;
    out.layer0.resize(N * 4u);
    out.layer1.assign(N * 4u, 0.0f);
    for (uint32_t r = 0; r < R; ++r) {
        const float u0 = g.ring[r].speed;
        for (uint32_t c = 0; c < C; ++c) {
            const size_t i = g.index(r, c);
            const size_t t = (static_cast<size_t>(c) * R + r) * 4u;
            out.layer0[t + 0u] = va[i];
            out.layer0[t + 1u] = vc[i];
            out.layer0[t + 2u] = h[i];
            out.layer0[t + 3u] = foam[i];
            out.layer1[t + 0u] = eta[i];
            const float speed = std::sqrt(va[i] * va[i] + vc[i] * vc[i]);
            out.layer1[t + 1u] = std::clamp(0.15f + 0.25f * speed + 0.6f * foam[i] + 0.8f * boil[r] +
                                            0.5f * wake[i] * smooth01(0.3f, 1.5f, u0), 0.0f, 1.0f);
            st.maxSpeed = (std::max)(st.maxSpeed, speed);
            st.maxPileUpMeters = (std::max)(st.maxPileUpMeters, eta[i]);
        }
    }
    return out;
}

RiverFlowSample RiverFlowField::sample(float along01, float cross01) const {
    RiverFlowSample s;
    if (!valid()) return s;
    const float x = std::clamp(along01 * static_cast<float>(rows) - 0.5f, 0.0f, static_cast<float>(rows - 1u));
    const float y = std::clamp(cross01 * static_cast<float>(cols) - 0.5f, 0.0f, static_cast<float>(cols - 1u));
    const uint32_t x0 = static_cast<uint32_t>(x), y0 = static_cast<uint32_t>(y);
    const uint32_t x1 = (std::min)(x0 + 1u, rows - 1u), y1 = (std::min)(y0 + 1u, cols - 1u);
    const float fx = x - static_cast<float>(x0), fy = y - static_cast<float>(y0);
    auto at = [&](const std::vector<float>& l, uint32_t ch) {
        auto v = [&](uint32_t xi, uint32_t yi) { return l[(static_cast<size_t>(yi) * rows + xi) * 4u + ch]; };
        return (v(x0, y0) * (1.0f - fx) + v(x1, y0) * fx) * (1.0f - fy) +
               (v(x0, y1) * (1.0f - fx) + v(x1, y1) * fx) * fy;
    };
    s.along = at(layer0, 0u);
    s.cross = at(layer0, 1u);
    s.depth = at(layer0, 2u);
    s.foam = at(layer0, 3u);
    s.height = at(layer1, 0u);
    s.turbulence = at(layer1, 1u);
    return s;
}

struct RiverFlowRegistry::Impl {
    mutable std::mutex mutex;
    std::vector<std::shared_ptr<const RiverFlowField>> fields;
    std::atomic<uint64_t> version{0};
};

RiverFlowRegistry& RiverFlowRegistry::global() {
    static RiverFlowRegistry registry;
    return registry;
}

RiverFlowRegistry::Impl& RiverFlowRegistry::impl() const {
    static Impl impl;
    return impl;
}

void RiverFlowRegistry::publish(std::shared_ptr<const RiverFlowField> field) {
    if (!field) return;
    Impl& m = impl();
    std::lock_guard<std::mutex> lock(m.mutex);
    for (auto& f : m.fields) {
        if (f->bodyId == field->bodyId) {
            f = std::move(field);
            ++m.version;
            return;
        }
    }
    m.fields.push_back(std::move(field));
    ++m.version;
}

void RiverFlowRegistry::retain(const std::vector<uint64_t>& alive) {
    Impl& m = impl();
    std::lock_guard<std::mutex> lock(m.mutex);
    const size_t before = m.fields.size();
    m.fields.erase(std::remove_if(m.fields.begin(), m.fields.end(), [&](const auto& f) {
        return std::find(alive.begin(), alive.end(), f->bodyId) == alive.end();
    }), m.fields.end());
    if (m.fields.size() != before) ++m.version;
}

std::shared_ptr<const RiverFlowField> RiverFlowRegistry::find(uint64_t bodyId) const {
    Impl& m = impl();
    std::lock_guard<std::mutex> lock(m.mutex);
    for (const auto& f : m.fields) {
        if (f->bodyId == bodyId) return f;
    }
    return nullptr;
}

std::shared_ptr<const RiverFlowField> RiverFlowRegistry::findFor(const RiverCurve& curve) const {
    std::shared_ptr<const RiverFlowField> f = find(curve.bodyId);
    return (f && f->valid() && f->curveHash == curve.hash) ? f : nullptr;
}

uint64_t RiverFlowRegistry::version() const {
    return impl().version.load();
}

} // namespace Water
