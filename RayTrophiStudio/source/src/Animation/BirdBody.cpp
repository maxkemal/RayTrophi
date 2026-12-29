#include "Animation/BirdBody.h"
#include "BirdMathInternal.h"
#include <unordered_map>

namespace BirdBody {
using namespace Detail;

namespace {

constexpr double kVN[5] = {0.0, 0.26, 0.61, 0.80, 1.0};
constexpr double kRN[3] = {0.0, 3.5, 7.0};
constexpr double kCUM[8] = {0.0, 0.0045, 0.0100, 0.0165, 0.0240, 0.0325, 0.0415, 0.0505};
constexpr double kLEN[8] = {0.0125, 0.0150, 0.0180, 0.0212, 0.0245, 0.0280, 0.0315, 0.0350};
constexpr double kIdx8[8] = {0, 1, 2, 3, 4, 5, 6, 7};

enum CellId {
    CELL_FLIGHT = 0,
    CELL_FLIGHT_UNDER = 1,
    CELL_TAIL = 2,
    CELL_TAIL_UNDER = 3,
    CELL_GREATER = 4,
    CELL_COVERT = 5,
    CELL_MARGIN = 6,
    CELL_WING_UNDER = 7,
    CELL_BACK = 8,
    CELL_NAPE = 9,
    CELL_FLANK = 10,
    CELL_BREAST = 11,
    CELL_THIGH = 12,
    CELL_SCAPULAR = 13,
    CELL_BELLY = 14,
    CELL_BOOT = 15,
};

using Wt = std::vector<std::pair<int, float>>;

struct Grid5 {
    int n = 0;
    std::vector<std::array<V3, 5>> p;
};

Grid5 makeFeather(double L, double W, double out, double slot, double tip,
                  double bend, int n, double cup) {
    Grid5 g;
    g.n = n;
    g.p.resize(static_cast<size_t>(n));
    static constexpr double kCols[5] = {-1.0, -0.5, 0.0, 0.5, 1.0};
    const double h = (std::min)(0.95 * W * tip / L, 0.6);
    for (int i = 0; i < n; ++i) {
        const double lin = (n > 1) ? static_cast<double>(i) / static_cast<double>(n - 1) : 0.0;
        const double t = 1.0 - std::pow(1.0 - lin, 1.55);
        const double a = std::pow(std::sin(kPi * clip01(t / 0.34) * 0.5), 0.8) * 0.72 + 0.28;
        double end = std::sqrt(clip01(1.0 - std::pow(clip01((t - 1.0 + h) / h), 2.0)));
        if (i == n - 1) end = 0.06;
        double w = W * a * end;
        if (slot != 0.0) {
            const double st = clip01((t - 0.52) / 0.16);
            w *= (1.0 - slot * st * st * (3.0 - 2.0 * st));
        }
        for (int j = 0; j < 5; ++j) {
            const double u = kCols[j];
            const double x = w * (u * (u > 0.0 ? out : (1.0 - out)));
            const double y = -bend * L * t * t - cup * std::abs(x) + (u == 0.0 ? 0.0005 : 0.0);
            g.p[static_cast<size_t>(i)][static_cast<size_t>(j)] = {x, y, L * t};
        }
    }
    return g;
}

V3 skullPoint(const Species& S, const V3& p) {
    const V3 e = S.eyePos;
    const double R = S.eyeRadius;
    const double b = S.brow;
    const V3 A{std::abs(p.x), p.y, p.z};
    V3 n{A.x, A.y - 0.012, 0.0};
    const double nl = normV(n) + 1e-9;
    n = {n.x / nl, n.y / nl, 0.0};

    const double dz = (A.z - e.z) / R;
    const double dy = (A.y - e.y) / R;
    const double sd = (A.x > 0.004) ? 1.0 : 0.0;
    const double t = dy - (0.60 - 0.20 * dz - 0.05 * dz * dz);
    const double edge = sm((t + 0.16) / 0.26);
    const double ridgeT = std::clamp(t - 0.10, 0.0, 9.0) / 0.95;
    const double ridge = edge * std::exp(-ridgeT * ridgeT) *
                         std::exp(-std::pow(std::abs(dz - 0.15) / 1.9, 4.0));
    const double sock = std::exp(-std::pow((dy + 0.10) / 0.95, 2.0) -
                                 std::pow((dz - 0.15) / 1.35, 2.0));
    const double lore = std::exp(-std::pow((dy + 0.25) / 0.75, 2.0) -
                                 std::pow((dz - 1.9) / 0.75, 2.0));
    const double sx = (p.x > 0.0) ? 1.0 : ((p.x < 0.0) ? -1.0 : 0.0);
    const double pull = -R * ((0.10 + 0.16 * b) * sock * (1.0 - edge) + 0.12 * b * lore) * sd;
    const double push = R * (0.08 + 0.29 * b) * ridge * sd;

    V3 q = p;
    q.x += n.x * pull * sx;
    q.y += n.y * pull;
    q.x += push * ((p.x < 0.0) ? -1.0 : 1.0);
    q.y += -0.10 * push;
    q.z += 0.05 * push;
    return q;
}

V3 unrollPoint(const Species& S, const V3& p) {
    std::vector<double> tz, tc, tu, td, tw;
    tz.reserve(S.trunk.size());
    for (const auto& row : S.trunk) {
        tz.push_back(row[0]); tc.push_back(row[1]); tu.push_back(row[2]);
        td.push_back(row[3]); tw.push_back(row[4]);
    }
    const double c = interp1D(p.z, tz.data(), tc.data(), tz.size());
    const double u = interp1D(p.z, tz.data(), tu.data(), tz.size());
    const double d = interp1D(p.z, tz.data(), td.data(), tz.size());
    const double g = interp1D(p.z, tz.data(), tw.data(), tz.size());
    const double h = (p.y > c) ? u : d;
    const double q = (p.y - c) / h;
    const double a = std::sin(std::atan2(std::abs(q), std::abs(p.x) / g));
    const double w = (a > 0.6) ? (0.6 + 0.8 * (std::asin(a) - std::asin(0.6))) : a;
    const double sq = (q > 0.0) ? 1.0 : ((q < 0.0) ? -1.0 : 0.0);
    return {p.x, c + sq * w * h, p.z};
}

struct PartBuilder {
    std::vector<V3> P;
    std::vector<std::pair<double, double>> uv;
    std::vector<unsigned> f;
    std::vector<Wt> w;
};

struct BirdMeshBuilder {
    const Species& S;
    std::vector<std::string> boneNames;
    std::unordered_map<std::string, int> boneIdx;
    std::unordered_map<std::string, PartBuilder> parts;

    explicit BirdMeshBuilder(const Species& spec) : S(spec) {
        std::vector<int> par;
        names(S, boneNames, par);
        for (size_t i = 0; i < boneNames.size(); ++i) {
            boneIdx[boneNames[i]] = static_cast<int>(i);
        }
    }

    int idx(const std::string& name) const {
        return boneIdx.at(name);
    }

    std::pair<double, double> viewUV(const V3& p) const {
        const double u = std::clamp((S.z1 - p.z) / (S.z1 - S.z0), 0.002, 0.998);
        const double v = std::clamp((p.y - S.y0) / (S.y1 - S.y0), 0.002, 0.998);
        return {u, v};
    }

    void put(const std::string& partName, int n, int k,
             const std::vector<V3>& gridP,
             const std::vector<std::pair<double, double>>& gridUV,
             const std::vector<Wt>& vertW,
             bool wrap = false, bool flip = false, bool cap = false) {
        auto& q = parts[partName];
        const unsigned base = static_cast<unsigned>(q.P.size());
        q.P.insert(q.P.end(), gridP.begin(), gridP.end());
        q.uv.insert(q.uv.end(), gridUV.begin(), gridUV.end());
        q.w.insert(q.w.end(), vertW.begin(), vertW.end());
        for (int i = 0; i < n - 1; ++i) {
            const int jEnd = wrap ? k : (k - 1);
            for (int j = 0; j < jEnd; ++j) {
                const unsigned a = base + static_cast<unsigned>(i * k + j);
                const unsigned c = base + static_cast<unsigned>(i * k + (j + 1) % k);
                const unsigned d = base + static_cast<unsigned>((i + 1) * k + (j + 1) % k);
                const unsigned e = base + static_cast<unsigned>((i + 1) * k + j);
                if (flip) {
                    q.f.insert(q.f.end(), {a, d, c, a, e, d});
                } else {
                    q.f.insert(q.f.end(), {a, c, d, a, d, e});
                }
            }
        }
        if (cap) {
            const unsigned a = base + static_cast<unsigned>((n - 1) * k);
            for (int j = 1; j < k - 1; ++j) {
                if (flip) {
                    q.f.insert(q.f.end(), {a, a + static_cast<unsigned>(j + 1), a + static_cast<unsigned>(j)});
                } else {
                    q.f.insert(q.f.end(), {a, a + static_cast<unsigned>(j), a + static_cast<unsigned>(j + 1)});
                }
            }
        }
    }

    void putConstWt(const std::string& partName, int n, int k,
                    const std::vector<V3>& gridP,
                    const std::vector<std::pair<double, double>>& gridUV,
                    const Wt& wt, bool wrap = false, bool flip = false, bool cap = false) {
        std::vector<Wt> wts(static_cast<size_t>(n * k), wt);
        put(partName, n, k, gridP, gridUV, wts, wrap, flip, cap);
    }

    void putRowWt(const std::string& partName, int n, int k,
                  const std::vector<V3>& gridP,
                  const std::vector<std::pair<double, double>>& gridUV,
                  const std::vector<Wt>& rowWt, bool wrap = false, bool flip = false, bool cap = false) {
        std::vector<Wt> wts;
        wts.reserve(static_cast<size_t>(n * k));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < k; ++j) {
                wts.push_back(rowWt[static_cast<size_t>(i)]);
            }
        }
        put(partName, n, k, gridP, gridUV, wts, wrap, flip, cap);
    }

    void blade(const std::string& partName, int cell, const V3& o, const M3& R,
               double L, double W, const Wt& wt, double vane = 0.5, double slot = 0.0,
               double tip = 1.0, double bend = 0.05, int n = 5, int k = 3,
               double cup = 0.10, const V3* mir = nullptr, bool under = false) {
        const Grid5 P = makeFeather(L, W, vane, slot, tip, bend, n, cup);
        const Grid5 full = makeFeather(L, W, vane, 0.0, tip, bend, n, cup);
        const int step = (k == 5) ? 1 : 2;
        const int midCol = 2;
        const double m = 0.04;
        const double cx = static_cast<double>(cell % 4);
        const double cy = static_cast<double>(cell / 4);

        std::vector<V3> outP;
        std::vector<std::pair<double, double>> outUV;
        outP.reserve(static_cast<size_t>(n * k));
        outUV.reserve(static_cast<size_t>(n * k));

        for (int i = 0; i < n; ++i) {
            const double tVal = full.p[static_cast<size_t>(i)][midCol].z / L;
            const double vCoord = 1.0 - (cy + m + (1.0 - 2.0 * m) * tVal) / 4.0;
            for (int col = 0; col < 5; col += step) {
                const V3& pt = P.p[static_cast<size_t>(i)][static_cast<size_t>(col)];
                const double sideW = W * (col > midCol ? vane : (1.0 - vane));
                const double uRaw = (slot > 0.0)
                                        ? (pt.x / sideW)
                                        : (full.p[static_cast<size_t>(i)][static_cast<size_t>(col)].x / sideW);
                const double uCoord = (cx + m + (1.0 - 2.0 * m) * (0.5 + 0.5 * uRaw)) / 4.0;
                V3 gp = mulMV(R, pt) + o;
                if (mir) gp = {gp.x * mir->x, gp.y * mir->y, gp.z * mir->z};
                outP.push_back(gp);
                outUV.emplace_back(uCoord, vCoord);
            }
        }
        const bool flip = ((mir && mir->x < 0.0) != under);
        putConstWt(partName, n, k, outP, outUV, wt, false, flip, false);
    }

    template <typename WtFn>
    void tubes(const std::string& partName, const std::vector<V3>& pts,
               const std::vector<double>& radii, WtFn wtFn, int nRing,
               std::pair<double, double> uvPt, int smooth,
               std::vector<std::vector<V3>>* outG = nullptr,
               std::vector<Wt>* outW = nullptr) {
        std::vector<std::array<double, 4>> raw(pts.size());
        for (size_t i = 0; i < pts.size(); ++i) {
            raw[i] = {pts[i].x, pts[i].y, pts[i].z, radii[i]};
        }
        const auto Q = (smooth > 1) ? splineCatmull<4>(raw, smooth) : raw;
        const size_t G = Q.size();
        std::vector<V3> pos(G), tang(G);
        std::vector<double> rads(G);
        for (size_t i = 0; i < G; ++i) {
            pos[i] = {Q[i][0], Q[i][1], Q[i][2]};
            rads[i] = std::abs(Q[i][3]);
        }
        for (size_t i = 0; i < G; ++i) {
            V3 T;
            if (i == 0) T = pos[1] - pos[0];
            else if (i + 1 == G) T = pos[G - 1] - pos[G - 2];
            else T = (pos[i + 1] - pos[i - 1]) * 0.5;
            tang[i] = unitV(T, 0.0);
        }
        std::vector<V3> gridP;
        gridP.reserve(G * static_cast<size_t>(nRing));
        if (outG) outG->assign(G, std::vector<V3>(static_cast<size_t>(nRing)));
        std::vector<Wt> rowW(G);
        for (size_t i = 0; i < G; ++i) {
            const V3& t = tang[i];
            const V3 a = unitV(V3{1.0 - t.x * t.x, -t.x * t.y, -t.x * t.z});
            const V3 b = crossV(t, a);
            for (int j = 0; j < nRing; ++j) {
                const double th = (2.0 * kPi * static_cast<double>(j)) / static_cast<double>(nRing);
                const V3 v = pos[i] + (a * std::cos(th) + b * std::sin(th)) * rads[i];
                gridP.push_back(v);
                if (outG) (*outG)[i][static_cast<size_t>(j)] = v;
            }
            rowW[i] = wtFn(static_cast<double>(i) / static_cast<double>(G - 1));
        }
        std::vector<std::pair<double, double>> gridUV(G * static_cast<size_t>(nRing), uvPt);
        putRowWt(partName, static_cast<int>(G), nRing, gridP, gridUV, rowW, true, false, true);
        if (outW) *outW = std::move(rowW);
    }

    template <typename SizeFn, typename CellFn>
    void shingle(const std::vector<std::vector<V3>>& Q, const std::vector<Wt>& W,
                 SizeFn sizeFn, int way, CellFn cellFn, int start, uint32_t seed = 3,
                 double lift = 8.0, double lay = 0.40,
                 const std::vector<std::pair<V3, double>>& avoid = {}, double wide = 0.72) {
        const int n = static_cast<int>(Q.size());
        const int k = static_cast<int>(Q[0].size());
        BirdRand rg(seed);
        for (int i = start; i < n - 1; ++i) {
            const double L = sizeFn(i);
            V3 c{0.0, 0.0, 0.0};
            for (int j = 0; j < k; ++j) c = c + Q[static_cast<size_t>(i)][static_cast<size_t>(j)];
            c = c * (1.0 / static_cast<double>(k));
            double meanR = 0.0;
            for (int j = 0; j < k; ++j) meanR += normV(Q[static_cast<size_t>(i)][static_cast<size_t>(j)] - c);
            meanR /= static_cast<double>(k);
            const int m = std::clamp(static_cast<int>(std::floor(2.0 * kPi * meanR / (L * lay) + 0.5)), 10, 46);

            for (int j = 0; j < m; ++j) {
                const double e0 = rg.n();
                const double e1 = rg.n();
                const double e2 = rg.n();
                double u = std::fmod(((static_cast<double>(j) + 0.5 * (i % 2)) / static_cast<double>(m)) * k,
                                     static_cast<double>(k));
                if (u < 0.0) u += static_cast<double>(k);
                const int a = static_cast<int>(u) % k;
                const int b = (a + 1) % k;
                const double w = u - std::floor(u);
                auto at = [&](int row) -> V3 {
                    return Q[static_cast<size_t>(row)][static_cast<size_t>(a)] * (1.0 - w) +
                           Q[static_cast<size_t>(row)][static_cast<size_t>(b)] * w;
                };
                const V3 p = at(i);
                bool skip = false;
                for (const auto& av : avoid) {
                    if (normV(p - av.first) < av.second) {
                        skip = true;
                        break;
                    }
                }
                if (skip) continue;

                V3 z = unitV(at(i + way) - at(i - way));
                const V3 xEdge = Q[static_cast<size_t>(i)][static_cast<size_t>(b)] -
                                 Q[static_cast<size_t>(i)][static_cast<size_t>(a)];
                V3 y = unitV(crossV(z, xEdge));
                if (dotV(y, p - c) < 0.0) y = -y;
                V3 x = crossV(y, z);
                z = mulMV(axisM(y, e0 * 4.0), mulMV(axisM(x, -lift + e1 * 1.6), z));
                x = unitV(crossV(y, z));
                y = crossV(z, x);
                blade("Feathers", cellFn(i, u / static_cast<double>(k)), p - y * (L * 0.012),
                      fromCols(x, y, z), L * (1.0 + e2 * 0.06), L * wide,
                      W[static_cast<size_t>(i)], 0.5, 0.0, 1.2, 0.10, 5, 3, 0.14);
            }
        }
    }
};

} // namespace

bool buildLod(const nlohmann::json& bodyDoc, int lod,
              std::vector<RigBody::Part>& output, std::string& error) {
    Species S;
    if (!parseSpecies(bodyDoc, S, error)) return false;

    BirdMeshBuilder mb(S);
    const PoseParams q = standPose(S);
    const auto F = bodyFrames(S, q);
    const auto fr = birdChain(S, q.neck, q.head, q.pull);
    BirdRand rg(7);
    const double wk = std::sqrt(S.width);

    // 1. Trunk, neck and head
    constexpr int NA = 96;
    const auto r = splineCatmull<5>(S.trunk, 6);
    const size_t nR = r.size();
    std::vector<double> cosA(NA), sinA(NA);
    for (int j = 0; j < NA; ++j) {
        const double a = (2.0 * kPi * static_cast<double>(j)) / static_cast<double>(NA);
        cosA[static_cast<size_t>(j)] = std::cos(a);
        sinA[static_cast<size_t>(j)] = std::sin(a);
    }

    auto nw = [&](double z) -> Wt {
        std::array<double, 4> c_;
        for (int k = 0; k < 4; ++k) c_[static_cast<size_t>(k)] = sm((z - (S.neck[static_cast<size_t>(k)] - 0.020)) / 0.040);
        std::array<double, 5> w;
        w[0] = 1.0 - c_[0];
        for (int k = 0; k < 3; ++k) w[static_cast<size_t>(k + 1)] = c_[static_cast<size_t>(k)] * (1.0 - c_[static_cast<size_t>(k + 1)]);
        w[4] = c_[3];
        std::array<int, 5> order{0, 1, 2, 3, 4};
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (w[static_cast<size_t>(a)] != w[static_cast<size_t>(b)])
                return w[static_cast<size_t>(a)] > w[static_cast<size_t>(b)];
            return a < b;
        });
        double tot = 0.0;
        for (int k = 0; k < 4; ++k) tot += w[static_cast<size_t>(order[static_cast<size_t>(k)])];
        Wt out;
        for (int k = 0; k < 4; ++k) {
            const int idxK = order[static_cast<size_t>(k)];
            if (w[static_cast<size_t>(idxK)] > 1e-6) {
                out.emplace_back(1 + idxK, static_cast<float>(w[static_cast<size_t>(idxK)] / tot));
            }
        }
        return out;
    };

    std::vector<V3> bodyP(nR * NA);
    std::vector<std::pair<double, double>> bodyUV(nR * NA);
    std::vector<Wt> bodyRowW(nR);
    std::vector<std::vector<V3>> Qrows(nR, std::vector<V3>(NA));

    constexpr double kExp = 0.92;
    for (size_t i = 0; i < nR; ++i) {
        const auto& pr = r[i];
        bodyRowW[i] = nw(pr[0]);
        for (int j = 0; j < NA; ++j) {
            const double c = cosA[static_cast<size_t>(j)];
            const double sn = sinA[static_cast<size_t>(j)];
            const double sgnS = (sn > 0.0) ? 1.0 : ((sn < 0.0) ? -1.0 : 0.0);
            const double sgnC = (c > 0.0) ? 1.0 : ((c < 0.0) ? -1.0 : 0.0);
            const V3 p0{pr[4] * sgnS * std::pow(std::abs(sn), kExp),
                        pr[1] + (c > 0.0 ? pr[2] : pr[3]) * sgnC * std::pow(std::abs(c), kExp),
                        pr[0]};
            const V3 pSkull = skullPoint(S, p0);
            const Wt wv = nw(pSkull.z);
            V3 bent{0.0, 0.0, 0.0};
            for (const auto& [bk, bw] : wv) {
                const auto& ch = fr[static_cast<size_t>(bk - 1)];
                bent = bent + (mulMV(ch.R, pSkull - ch.rest) + ch.o) * static_cast<double>(bw);
            }
            const size_t idxFlat = i * NA + static_cast<size_t>(j);
            bodyP[idxFlat] = bent;
            Qrows[i][static_cast<size_t>(j)] = bent;
            bodyUV[idxFlat] = mb.viewUV(unrollPoint(S, p0));
        }
    }
    mb.putRowWt("Body", static_cast<int>(nR), NA, bodyP, bodyUV, bodyRowW, true, false, true);

    const M3& Rh = fr[4].R;
    const V3& rh = fr[4].rest;
    const V3& oh = fr[4].o;
    auto hd = [&](const V3& p) -> V3 { return mulMV(Rh, p - rh) + oh; };
    const Wt HE = {{mb.idx("head"), 1.0f}};

    // Body contour shingle feathers
    constexpr int kSt = 3;
    std::vector<std::vector<V3>> qShingle;
    std::vector<Wt> wShingle;
    std::vector<double> tShingle;
    for (size_t i = 0; i < nR; i += kSt) {
        if (r[i][0] < S.feathersTo) {
            qShingle.push_back(Qrows[i]);
            wShingle.push_back(bodyRowW[i]);
            tShingle.push_back(r[i][0]);
        }
    }
    const bool line = S.colorLine > 0.0;
    const std::vector<std::pair<V3, double>> eyeAvoid = {
        {hd(S.eyePos), S.eyeRadius * 1.12},
        {hd({-S.eyePos.x, S.eyePos.y, S.eyePos.z}), S.eyeRadius * 1.12},
    };
    static constexpr double kBodySzX[5] = {-0.12, -0.05, 0.03, 0.09, 0.13};
    static constexpr double kBodySzY[5] = {0.030, 0.034, 0.032, 0.024, 0.0145};
    if (lod == 0) {
        mb.shingle(
            qShingle, wShingle,
            [&](int i) { return interp1D(tShingle[static_cast<size_t>(i)], kBodySzX, kBodySzY, 5); },
            -1,
            [&](int i, double u) -> int {
                const double z = tShingle[static_cast<size_t>(i)];
                const double w = 1.0 - std::abs(2.0 * u - 1.0);
                const double side = (w - 0.44) / 0.14;
                if (side > 0.5) return (z < 0.110 || line) ? CELL_BREAST : CELL_NAPE;
                if (z > 0.080) return CELL_NAPE;
                if (side > 0.05 && line) return CELL_FLANK;
                return CELL_BACK;
            },
            1, 3, 8.0, 0.40, eyeAvoid);
    }

    // 2. Bill
    {
        const auto& b = S.bill;
        const V3 org{0.0, b.y, b.z};
        const auto U = splineCatmull<2>(b.top, 4);
        const auto B = splineCatmull<2>(b.cut, 4);
        std::vector<std::array<double, 1>> wIn(b.w.size()), uwIn(b.uw.size());
        for (size_t i = 0; i < b.w.size(); ++i) wIn[i][0] = b.w[i];
        for (size_t i = 0; i < b.uw.size(); ++i) uwIn[i][0] = b.uw[i];
        const auto wArr = splineCatmull<1>(wIn, 4);
        const auto uwArr = splineCatmull<1>(uwIn, 4);

        auto pw = [](double x, double k) {
            const double s = (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0);
            return s * std::pow(std::abs(x), k);
        };
        constexpr int kBillSegs = 17;
        std::vector<double> coB(kBillSegs), siB(kBillSegs);
        for (int j = 0; j < kBillSegs; ++j) {
            const double th = kPi * static_cast<double>(j) / static_cast<double>(kBillSegs - 1);
            coB[static_cast<size_t>(j)] = std::cos(th);
            siB[static_cast<size_t>(j)] = std::sin(th);
        }

        const size_t nU = U.size();
        std::vector<V3> uP(nU * kBillSegs);
        std::vector<std::pair<double, double>> uUV(nU * kBillSegs);
        for (size_t i = 0; i < nU; ++i) {
            const double tx = U[i][0] * b.size, ty = U[i][1] * b.size;
            const double bx = B[i][0] * b.size, by = B[i][1] * b.size;
            const double wi = wArr[i][0] * b.size;
            for (int j = 0; j < kBillSegs; ++j) {
                const double s9 = std::pow(siB[static_cast<size_t>(j)], 0.90);
                const V3 pLocal{wi * pw(coB[static_cast<size_t>(j)], 0.72),
                                by + (ty - by) * s9,
                                bx + (tx - bx) * s9};
                const V3 pBody = pLocal + org;
                uP[i * kBillSegs + static_cast<size_t>(j)] = hd(pBody);
                uUV[i * kBillSegs + static_cast<size_t>(j)] = mb.viewUV(pBody);
            }
        }
        mb.putConstWt("Bill", static_cast<int>(nU), kBillSegs, uP, uUV, HE, true, false, true);

        const auto V = splineCatmull<2>(b.under, 4);
        size_t kMax = 0;
        for (size_t i = 1; i < B.size(); ++i) {
            if (B[i][0] > B[kMax][0]) kMax = i;
        }
        std::vector<double> bxPrefix(kMax + 1), byPrefix(kMax + 1);
        for (size_t i = 0; i <= kMax; ++i) {
            bxPrefix[i] = B[i][0] * b.size;
            byPrefix[i] = B[i][1] * b.size;
        }
        const size_t nV = V.size();
        std::vector<V3> lP(nV * kBillSegs);
        std::vector<std::pair<double, double>> lUV(nV * kBillSegs);
        for (size_t i = 0; i < nV; ++i) {
            const double ux = V[i][0] * b.size, uy = V[i][1] * b.size;
            const double wi = uwArr[i][0] * b.size;
            const double c0 = interp1D(ux, bxPrefix.data(), byPrefix.data(), kMax + 1) - 0.0003;
            for (int j = 0; j < kBillSegs; ++j) {
                const double s85 = std::pow(siB[static_cast<size_t>(j)], 0.85);
                const V3 pBody = V3{wi * pw(coB[static_cast<size_t>(j)], 0.8),
                                    c0 + (uy - c0) * s85, ux} + org;
                lP[i * kBillSegs + static_cast<size_t>(j)] = hd(pBody);
                lUV[i * kBillSegs + static_cast<size_t>(j)] = mb.viewUV(pBody);
            }
        }
        mb.putConstWt("Bill", static_cast<int>(nV), kBillSegs, lP, lUV,
                      {{mb.idx("jaw"), 1.0f}}, true, true, true);
    }

    // 3. Eyes and lids
    if (lod <= 1) {
        const auto yel = mb.viewUV(birdGape(S, 0.12));
        const auto dark = mb.viewUV(S.eyePos);
        const double sin74 = std::sin(rad(74.0));
        constexpr int nT = 17, nPh = 20;
        for (int sideIdx = 0; sideIdx < 2; ++sideIdx) {
            const double sd = (sideIdx == 0) ? 1.0 : -1.0;
            const char* d = (sideIdx == 0) ? "left_" : "right_";
            const V3 o{S.eyePos.x * sd, S.eyePos.y, S.eyePos.z};
            const V3 ax = unitV({S.eyeAim.x * sd, S.eyeAim.y, S.eyeAim.z});
            const V3 e1 = unitV(crossV({0.0, 1.0, 0.0}, ax));
            const V3 e2 = crossV(ax, e1);

            std::vector<V3> eyeP(nT * nPh);
            std::vector<std::pair<double, double>> eyeUV(nT * nPh);
            for (int it = 0; it < nT; ++it) {
                const double t = kPi * static_cast<double>(it) / static_cast<double>(nT - 1);
                const double kk = (t < kPi * 0.5)
                                      ? (std::min)(std::sin(t) / sin74, 1.035)
                                      : 1.035;
                for (int ip = 0; ip < nPh; ++ip) {
                    const double ph = (2.0 * kPi * static_cast<double>(ip)) / static_cast<double>(nPh);
                    const V3 pt = o + (ax * std::cos(t) +
                                       (e1 * std::cos(ph) + e2 * std::sin(ph)) * std::sin(t)) * S.eyeRadius;
                    eyeP[static_cast<size_t>(it * nPh + ip)] = hd(pt);
                    eyeUV[static_cast<size_t>(it * nPh + ip)] = {0.5 + 0.48 * kk * std::cos(ph),
                                                                  0.5 + 0.48 * kk * std::sin(ph)};
                }
            }
            mb.putConstWt("Eyes", nT, nPh, eyeP, eyeUV, HE, true, false, false);

            if (S.facialDisc > 0.0) {
                constexpr int kDiscR = 10;
                constexpr int kDiscA = 28;
                const V3 dc = o + ax * (S.eyeRadius * 0.58);
                std::vector<V3> discP(kDiscR * kDiscA);
                std::vector<std::pair<double, double>> discUV(kDiscR * kDiscA);
                for (int ri = 0; ri < kDiscR; ++ri) {
                    const double ud = static_cast<double>(ri) / static_cast<double>(kDiscR - 1);
                    const double rd = S.eyeRadius * (1.08 + 1.52 * ud);
                    for (int ai = 0; ai < kDiscA; ++ai) {
                        const double ad = (2.0 * kPi * static_cast<double>(ai)) /
                                          static_cast<double>(kDiscA);
                        const double dish =
                            -0.0030 * std::sin(kPi * ud) -
                            0.0062 * (ud * ud) -
                            0.0032 * (std::max)(0.0, std::cos(ad) * sd) * std::pow(ud, 1.4);
                        const V3 pt = dc +
                                      (e1 * std::cos(ad) + e2 * std::sin(ad)) * rd +
                                      ax * dish;
                        discP[static_cast<size_t>(ri * kDiscA + ai)] = hd(pt);
                        discUV[static_cast<size_t>(ri * kDiscA + ai)] = mb.viewUV(pt);
                    }
                }
                mb.putConstWt("Body", kDiscR, kDiscA, discP, discUV, HE, true, false, false);
                continue;
            }

            for (int lidIdx = 0; lidIdx < 2; ++lidIdx) {
                const V3 avRaw = (lidIdx == 0)
                                     ? V3{-0.33 * sd, 0.93, 0.10}
                                     : V3{-0.33 * sd, -0.93, -0.08};
                const double am = (lidIdx == 0) ? (S.brow != 0.0 ? 76.0 : 72.0) : 73.0;
                const char* bn = (lidIdx == 0) ? "lid.upper" : "lid.lower";
                const V3 av = unitV(avRaw);
                const V3 u1 = unitV(crossV(av, {0.0, 0.0, 1.0}));
                const V3 u2 = crossV(av, u1);
                std::vector<double> tl(11);
                for (int i = 0; i < 8; ++i) tl[static_cast<size_t>(i)] = rad(am * 0.93 * i / 7.0);
                tl[8] = rad(am * 0.955);
                tl[9] = rad(am * 0.97);
                tl[10] = rad(am);
                static constexpr double kRx3[3] = {0.0, 0.96, 1.0};
                static constexpr double kRf3[3] = {1.05, 1.045, 1.01};

                std::vector<V3> lidP(11 * nPh);
                std::vector<std::pair<double, double>> lidUV(11 * nPh);
                for (int i = 0; i < 11; ++i) {
                    const double radL = S.eyeRadius * interp1D(tl[static_cast<size_t>(i)] / tl[10], kRx3, kRf3, 3);
                    const auto uvRow = (i >= 9 && S.cere != 0.0) ? yel : dark;
                    for (int ip = 0; ip < nPh; ++ip) {
                        const double ph = (2.0 * kPi * static_cast<double>(ip)) / static_cast<double>(nPh);
                        const V3 pt = o + (av * std::cos(tl[static_cast<size_t>(i)]) +
                                           (u1 * std::cos(ph) + u2 * std::sin(ph)) * std::sin(tl[static_cast<size_t>(i)])) * radL;
                        lidP[static_cast<size_t>(i * nPh + ip)] = hd(pt);
                        lidUV[static_cast<size_t>(i * nPh + ip)] = uvRow;
                    }
                }
                mb.putConstWt("Body", 11, nPh, lidP, lidUV, {{mb.idx(std::string(d) + bn), 1.0f}},
                              true, false, false);
            }
        }
    }

    // 4. Wings, tail, and legs
    WingPose wpFolded;
    wpFolded.fold = 1.0;
    wpFolded.roll = 1.0;
    const WingBuild wq = birdWing(S, wpFolded);
    const int nI = static_cast<int>(S.tertials.size() + S.secondaries.size());
    const int nP = static_cast<int>(S.primaries.size());

    auto covertNodes = [&](const std::string& d, double row, double v) -> Wt {
        int i = 0;
        for (int k = 1; k < 5; ++k) {
            if (v >= kVN[k]) i = k;
        }
        i = (std::min)(i, 3);
        const double a_ = (v - kVN[i]) / (kVN[i + 1] - kVN[i]);
        const int j = (row < 3.5) ? 0 : 1;
        const double b_ = (row - kRN[j]) / 3.5;
        Wt out;
        char buf[32];
        for (int y = 0; y < 2; ++y) {
            for (int x = 0; x < 2; ++x) {
                const double w = (y ? b_ : (1.0 - b_)) * (x ? a_ : (1.0 - a_));
                if (w > 1e-6) {
                    std::snprintf(buf, sizeof(buf), "%scovert.%02d", d.c_str(), 5 * (j + y) + i + x);
                    out.emplace_back(mb.idx(buf), static_cast<float>(w));
                }
            }
        }
        return out;
    };

    auto deepOf = [](double v) -> double {
        return 0.0085 * (1.0 - 0.62 * (0.96 * v + 0.03)) * 2.05 + 0.0022;
    };

    auto twoWt = [](const Wt& a, const Wt& b, double t) -> Wt {
        if (t <= 0.0) return a;
        if (t >= 1.0) return b;
        return {{a[0].first, static_cast<float>(1.0 - t)}, {b[0].first, static_cast<float>(t)}};
    };

    for (int sideIdx = 0; sideIdx < 2; ++sideIdx) {
        const double sd = (sideIdx == 0) ? 1.0 : -1.0;
        const std::string d = (sideIdx == 0) ? "left_" : "right_";
        const V3 mir{sd, 1.0, 1.0};
        BirdRand jr(3);
        char buf[32];

        // Flight feathers
        for (size_t n_ = 0; n_ < wq.feathers.size(); ++n_) {
            const auto& x = wq.feathers[n_];
            std::snprintf(buf, sizeof(buf), "%sfeather.%02d", d.c_str(), static_cast<int>(n_));
            const Wt wt = {{mb.idx(buf), 1.0f}};
            const bool isP = (x.kind == 'P');
            const double tip = isP ? 0.75 : 1.0;
            const double bend = isP ? 0.06 : 0.045;
            mb.blade("Feathers", CELL_FLIGHT, x.o, x.R, x.L, x.W, wt,
                     x.vane, x.slot, tip, bend, lod >= 2 ? 5 : 11, lod >= 2 ? 3 : 5, 0.10, &mir, false);
            if (lod == 0) {
                mb.blade("Feathers", CELL_FLIGHT_UNDER, x.o - colM(x.R, 1) * 0.0004, x.R, x.L, x.W, wt,
                         x.vane, x.slot, tip, bend, 11, 5, 0.10, &mir, true);
            }
        }

        // Greater and median coverts (single upper row in LOD1, omitted in LOD2)
        for (int row = 0; row < (lod == 0 ? 2 : (lod == 1 ? 1 : 0)); ++row) {
            for (size_t n_ = 0; n_ < wq.feathers.size(); ++n_) {
                const auto& x = wq.feathers[n_];
                double k0, L, D, lv, Wd, m;
                if (x.kind != 'P') {
                    m = static_cast<double>(n_) / static_cast<double>(nI - 1);
                    k0 = 0.03 + 0.88 * m;
                    L = (row == 0) ? 0.074 : 0.047;
                    D = (row == 0) ? 0.070 : 0.057;
                    lv = (row == 0) ? 0.0052 : 0.0066;
                    Wd = (row == 0) ? 0.0235 : 0.0205;
                } else {
                    m = static_cast<double>(x.i) / 9.0;
                    k0 = 0.84 + 0.15 * m;
                    L = (row == 0) ? 0.060 : 0.034;
                    D = (row == 0) ? 0.074 : 0.060;
                    lv = ((row == 0) ? 0.0010 : 0.0030) - 0.0012 * m;
                    Wd = (row == 0) ? 0.0170 : 0.0150;
                }
                const double rL = jr.u() * 2.0 - 1.0;
                const double rZ = jr.u() * 2.0 - 1.0;
                L *= wk * (1.0 + rL * 0.05);
                const Frame f = birdLay(S, k0, birdFrontZ(S, k0) - D,
                                        k0 + (0.45 - k0) * 0.12 + rZ * 0.008,
                                        L, lv - 0.002 - 0.0016 * m, lv + 0.0008 - 0.0016 * m);
                std::snprintf(buf, sizeof(buf), "%sfeather.%02d", d.c_str(), static_cast<int>(n_));
                const int cell = (row == 0 || x.kind == 'P') ? CELL_GREATER : CELL_COVERT;
                mb.blade("Feathers", cell, f.o, f.R, L, Wd * wk, {{mb.idx(buf), 1.0f}},
                         0.45, 0.0, 1.3, 0.07, 7, 5, 0.10, &mir, false);
                // Pale underside: seen from below, the coverts show between the flight feathers.
                mb.blade("Feathers", CELL_WING_UNDER, f.o - colM(f.R, 1) * 0.0004, f.R, L, Wd * wk,
                         {{mb.idx(buf), 1.0f}}, 0.45, 0.0, 1.3, 0.07, 7, 5, 0.10, &mir, true);
            }
        }

        // Lesser coverts (8 x 15 in LOD0 only)
        if (lod == 0) for (int row = 0; row < 8; ++row) {
            for (int c_ = 0; c_ < 15; ++c_) {
                const double v = (static_cast<double>(c_) + 0.5 * (row % 2)) / 14.5;
                const double rL = jr.u() * 2.0 - 1.0;
                const double rZ = jr.u() * 2.0 - 1.0;
                const double L = kLEN[row] * wk * (1.0 + rL * 0.07);
                const Frame f = birdShield(S, static_cast<double>(row), v, L,
                                           static_cast<double>(c_ % 2), rZ * 0.012);
                const int cell = (row == 0 && v > 0.35 && S.cere != 0.0) ? CELL_MARGIN : CELL_COVERT;
                mb.blade("Feathers", cell, f.o, f.R, L, (0.0112 + 0.0009 * row) * wk,
                         covertNodes(d, static_cast<double>(row), v), 0.5, 0.0, 1.1, 0.09,
                         6, 3, 0.10, &mir, false);
                mb.blade("Feathers", CELL_WING_UNDER, f.o - colM(f.R, 1) * 0.0004, f.R, L,
                         (0.0112 + 0.0009 * row) * wk, covertNodes(d, static_cast<double>(row), v),
                         0.5, 0.0, 1.1, 0.09, 6, 3, 0.10, &mir, true);
            }
        }

        // Skin fold (patagium sleeve)
        if (lod <= 1) {
            static constexpr std::array<double, 2> kSleeve[8] = {
                {0.2, 0.35}, {2.0, 0.15}, {4.5, 0.15}, {6.6, 0.4},
                {6.6, 0.7},  {4.5, 0.85}, {2.0, 0.85}, {0.2, 0.7},
            };
            std::vector<V3> gP;
            std::vector<Wt> gW;
            gP.reserve(20 * 8);
            gW.reserve(20 * 8);
            for (int iv = 0; iv < 20; ++iv) {
                const double v = static_cast<double>(iv) / 19.0;
                const double dv = deepOf(v);
                for (int ir = 0; ir < 8; ++ir) {
                    const Frame f = birdShield(S, kSleeve[ir][0], v, 0.02);
                    const V3 pt = f.o - colM(f.R, 1) * (dv * kSleeve[ir][1]);
                    gP.push_back({pt.x * mir.x, pt.y * mir.y, pt.z * mir.z});
                    gW.push_back(covertNodes(d, kSleeve[ir][0], v));
                }
            }
            const std::pair<double, double> cuv{
                (CELL_COVERT % 4 + 0.3) / 4.0,
                1.0 - (CELL_COVERT / 4 + 0.3) / 4.0,
            };
            std::vector<std::pair<double, double>> gUV(160, cuv);
            mb.put("Feathers", 20, 8, gP, gUV, gW, true, sd > 0.0, true);
        }

        // Under-wing coverts (5 x 16 in LOD0 only)
        if (lod == 0) for (int row = 0; row < 5; ++row) {
            for (int c_ = 0; c_ < 16; ++c_) {
                const double v = (std::min)((static_cast<double>(c_) + 0.5 * (row % 2)) / 15.5, 1.0);
                const double r_ = 1.4 + 1.4 * row;
                const double Lu = (0.040 - 0.014 * v) * wk;
                const Frame f = birdShield(S, r_, v, Lu);
                const V3 o = f.o - colM(f.R, 1) * (deepOf(v) + 0.0006 * (4 - row));
                const M3 Rflip = fromCols(-colM(f.R, 0), -colM(f.R, 1), colM(f.R, 2));
                mb.blade("Feathers", CELL_WING_UNDER, o, Rflip, Lu, (0.0230 - 0.005 * v) * wk,
                         covertNodes(d, r_, v), 0.5, 0.0, 1.1, 0.08, 5, 3, 0.10, &mir, false);
            }
        }

        // Scapulars (9 x 6 in LOD0 only)
        if (lod == 0) {
            static constexpr double kScapZ[3] = {-0.06, 0.0, 0.08};
            static constexpr double kScapEx[3] = {0.046, 0.056, 0.049};
            static constexpr double kScapEy[3] = {0.036, 0.0435, 0.041};
            static constexpr double kScapLx[3] = {0.0, 3.0, 8.0};
            static constexpr double kScapLy[3] = {0.030, 0.044, 0.050};
            const int bodyIdx = mb.idx("body");
            const int scapIdx = mb.idx(d + "scapular");

            for (int i = 0; i < 9; ++i) {
                for (int j = 0; j < 6; ++j) {
                    const double k = (static_cast<double>(j) + 0.5 * (i % 2)) / 5.5;
                    const double a_ = rad(14.0 + 58.0 * k);
                    const double L = interp1D(static_cast<double>(i), kScapLx, kScapLy, 3) *
                                     (1.0 - 0.25 * k * (static_cast<double>(i) / 8.0));
                    const double zz = 0.078 - 0.0135 * i - 0.012 * k;
                    const double ex = interp1D(zz, kScapZ, kScapEx, 3) + 0.015 * std::pow(k, 0.7) + 0.001;
                    const double ey = interp1D(zz, kScapZ, kScapEy, 3) + 0.0015 + 0.004 * k;
                    const V3 o{ex * std::sin(a_), ey * std::cos(a_) + 0.001, zz};
                    const V3 nn = unitV({std::sin(a_) / ex, std::cos(a_) / ey, 0.0});
                    V3 z{0.10 - 0.22 * k + rg.n() * 0.04, -0.02, -1.0};
                    z = unitV(z - nn * dotV(z, nn));
                    V3 x = crossV(nn, z);
                    z = mulMV(axisM(x, -3.5 + 3.0 * k + rg.n()), z);
                    const V3 y = crossV(z, x);
                    const double q_ = sm(k * 1.2);
                    Wt wt;
                    if (q_ > 0.0 && q_ < 1.0) wt = {{bodyIdx, static_cast<float>(1.0 - q_)}, {scapIdx, static_cast<float>(q_)}};
                    else wt = {{q_ >= 1.0 ? scapIdx : bodyIdx, 1.0f}};
                    mb.blade("Feathers", CELL_SCAPULAR, o, fromCols(x, y, z), L, 0.026, wt,
                             0.5, 0.0, 1.1, 0.06, 6, 3, 0.14, &mir, false);
                }
            }
        }

        // Tail and tail coverts
        for (int i = 0; i < static_cast<int>(S.tail.size()); ++i) {
            const double L = S.tail[S.tail.size() - 1 - static_cast<size_t>(i)];
            std::snprintf(buf, sizeof(buf), "left_tail.%d", i);
            const Frame& tf = F[static_cast<size_t>(mb.idx(buf))];
            std::snprintf(buf, sizeof(buf), "%stail.%d", d.c_str(), i);
            const Wt wt = {{mb.idx(buf), 1.0f}};
            mb.blade("Feathers", CELL_TAIL, tf.o, tf.R, L, 0.0300 * S.tailWidth, wt,
                     0.45, 0.0, 1.15, 0.02, lod >= 2 ? 5 : 9, lod >= 2 ? 3 : 5, 0.10, &mir, false);
            if (lod == 0) {
                mb.blade("Feathers", CELL_TAIL_UNDER, tf.o - colM(tf.R, 1) * 0.0004, tf.R, L,
                         0.0300 * S.tailWidth, wt, 0.45, 0.0, 1.15, 0.02, 9, 5, 0.10, &mir, true);
                for (int u = 0; u < 2; ++u) {
                    const double LL = (u == 0) ? 0.075 : 0.050;
                    for (int ud : {1, -1}) {
                        const M3 R = (ud > 0) ? tf.R : fromCols(-colM(tf.R, 0), -colM(tf.R, 1), colM(tf.R, 2));
                        const int cell = (ud > 0) ? (u ? CELL_SCAPULAR : CELL_TAIL) : CELL_BELLY;
                        const V3 off{0.0008 * i, (0.006 + 0.0035 * u - 0.0007 * i) * ud, 0.010 + 0.012 * u};
                        mb.blade("Feathers", cell, tf.o + off, R, LL, 0.030, wt,
                                 0.5, 0.0, 1.1, 0.04, 6, 3, 0.10, &mir, false);
                    }
                }
            }
        }

        // Legs, boots, toes, claws
        if (lod <= 1) {
            const auto& G = S.leg;
            const M3 B = transposeM(q.R);
            auto dirn = [&](double a) -> V3 {
                const double ar = rad(a);
                return mulMV(B, {0.0, -std::cos(ar), std::sin(ar)});
            };
            const V3 h = G.hip;
            const V3 kn = h + dirn(q.leg[0].hip) * G.femur + V3{0.002, 0.0, 0.0};
            const V3 sp{G.splay, 0.0, 0.0};
            const V3 an = kn + dirn(q.leg[0].knee) * G.tibia + sp * 0.65;
            const V3 ft = an + dirn(q.leg[0].ankle) * G.tarsus + sp * 0.35;

            const Wt thW = {{mb.idx(d + "leg.thigh"), 1.0f}};
            const Wt shW = {{mb.idx(d + "leg.shin"), 1.0f}};
            const Wt taW = {{mb.idx(d + "leg.tarsus"), 1.0f}};
            auto tuv = [](int c) -> std::pair<double, double> {
                return {(c % 4 + 0.3) / 4.0, 1.0 - (c / 4 + 0.3) / 4.0};
            };

            std::vector<V3> legPts = {lerpV(h, kn, 0.5), kn, lerpV(kn, an, 0.3),
                                      lerpV(kn, an, 0.6), lerpV(kn, an, 0.86), an};
            for (auto& pt : legPts) pt = {pt.x * mir.x, pt.y * mir.y, pt.z * mir.z};
            const double thk = 1.05 * std::sqrt(G.thick);
            const std::vector<double> legRad = {0.020 * G.thigh, 0.0225 * G.thigh, 0.0190 * G.thigh,
                                                0.0128 * G.thigh, 0.0072 * thk, 0.0045 * thk};
            std::vector<std::vector<V3>> Qleg;
            std::vector<Wt> Wleg;
            mb.tubes("Feathers", legPts, legRad,
                     [&](double u) { return twoWt(thW, shW, sm((u * 5.0 - 0.6) / 0.8)); },
                     14, tuv(CELL_THIGH), 4, &Qleg, &Wleg);
            const int Nl = static_cast<int>(Qleg.size());
            const double lSzX[3] = {0.0, static_cast<double>(Nl) * 0.4, static_cast<double>(Nl - 1)};
            static constexpr double lSzY[3] = {0.019, 0.026, 0.011};
            if (lod == 0) {
                mb.shingle(
                    Qleg, Wleg,
                    [&](int i) { return interp1D(static_cast<double>(i), lSzX, lSzY, 3); },
                    1, [&](int, double) { return CELL_THIGH; },
                    (std::max)(2, static_cast<int>(Nl * (G.boot != 0.0 ? 0.06 : 0.24))));
            }

            std::vector<V3> lowerPts = {lerpV(kn, an, 0.90), an, lerpV(an, ft, 0.15),
                                        lerpV(an, ft, 0.5), lerpV(an, ft, 0.88), ft};
            for (auto& pt : lowerPts) pt = {pt.x * mir.x, pt.y * mir.y, pt.z * mir.z};
            const std::vector<double> lowerRad = {0.0034 * G.thick, 0.0042 * G.thick, 0.0031 * G.thick,
                                                  0.0027 * G.thick, 0.0030 * G.thick, 0.0036 * G.thick};
            mb.tubes("Legs", lowerPts, lowerRad,
                     [&](double u) { return twoWt(shW, taW, sm((u * 5.0 - 0.6) / 0.8)); },
                     10, {0.5, 0.5}, 1);

            if (lod == 0 && G.boot != 0.0) {
                const bool heavyBoot = (G.boot > 1.5);
                std::vector<V3> bPts = {lerpV(kn, an, 0.86), an, lerpV(an, ft, 0.35),
                                        lerpV(an, ft, 0.72), lerpV(an, ft, heavyBoot ? 0.98 : 0.95)};
                for (auto& pt : bPts) pt = {pt.x * mir.x, pt.y * mir.y, pt.z * mir.z};
                const std::vector<double> bRad = heavyBoot
                    ? std::vector<double>{0.022, 0.020, 0.016, 0.013, 0.0095}
                    : std::vector<double>{0.0100, 0.0088, 0.0074, 0.0070, 0.0052};
                std::vector<std::vector<V3>> Qb;
                std::vector<Wt> Wb;
                mb.tubes("Feathers", bPts, bRad,
                         [&](double u) { return twoWt(shW, taW, sm((u * 4.0 - 0.6) / 0.8)); },
                         12, tuv(CELL_BOOT), 4, &Qb, &Wb);
                const int Nb = static_cast<int>(Qb.size());
                const double bSzX[2] = {0.0, static_cast<double>(Nb - 1)};
                const double bSzY[2] = {heavyBoot ? 0.022 : 0.017, heavyBoot ? 0.011 : 0.009};
                mb.shingle(
                    Qb, Wb,
                    [&](int i) { return interp1D(static_cast<double>(i), bSzX, bSzY, 2); },
                    1, [&](int, double) { return CELL_BOOT; }, 1);
            }

            const double so = G.sole;
            const double tr = G.toe;
            std::vector<std::vector<V3>> toeLines;
            toeLines.reserve(G.toes.size());
            for (size_t ti = 0; ti < G.toes.size(); ++ti) {
                const double L = G.toes[ti];
                std::snprintf(buf, sizeof(buf), "left_toe.%d.1", static_cast<int>(ti));
                const Frame& t1f = F[static_cast<size_t>(mb.idx(buf))];
                const double hArr[6][2] = {
                    {0.0 * L, 0.0},
                    {0.16 * L, so * 1.02 - so},
                    {0.40 * L, tr * 1.18 - so},
                    {0.62 * L, tr * 1.02 - so},
                    {0.84 * L, tr * 0.90 - so},
                    {1.00 * L, tr * 0.92 - so},
                };
                std::vector<std::array<double, 3>> toeIn(6);
                for (int k = 0; k < 6; ++k) {
                    const V3 pt = t1f.o + mulMV(t1f.R, {0.0, hArr[k][1], hArr[k][0]});
                    toeIn[static_cast<size_t>(k)] = {pt.x, pt.y, pt.z};
                }
                const auto fineArr = splineCatmull<3>(toeIn, 7);
                const size_t nFine = fineArr.size();
                std::vector<V3> finePts(nFine);
                std::vector<double> fineRad(nFine);
                static constexpr double kRdX[4] = {0.0, 0.2, 0.5, 1.0};
                static constexpr double kRdY[4] = {1.25, 1.10, 0.98, 0.80};
                static constexpr double kKn[3] = {0.30, 0.58, 0.84};
                for (size_t k = 0; k < nFine; ++k) {
                    const double u = static_cast<double>(k) / static_cast<double>(nFine - 1);
                    double rd = tr * interp1D(u, kRdX, kRdY, 4);
                    for (double kn_ : kKn) {
                        const double dkn = (u - kn_) / 0.055;
                        rd *= (1.0 + 0.13 * std::exp(-dkn * dkn));
                    }
                    const double sWave = std::sin(u * kPi * 22.0 + 1e-9);
                    rd *= (1.0 + 0.014 * (sWave > 0.0 ? 1.0 : (sWave < 0.0 ? -1.0 : 0.0)));
                    if (k + 1 == nFine) rd *= 0.80;
                    finePts[k] = {fineArr[k][0] * mir.x, fineArr[k][1] * mir.y, fineArr[k][2] * mir.z};
                    fineRad[k] = rd;
                }
                std::snprintf(buf, sizeof(buf), "%stoe.%d.1", d.c_str(), static_cast<int>(ti));
                const Wt t1W = {{mb.idx(buf), 1.0f}};
                std::snprintf(buf, sizeof(buf), "%stoe.%d.2", d.c_str(), static_cast<int>(ti));
                const Wt t2W = {{mb.idx(buf), 1.0f}};
                mb.tubes("Legs", finePts, fineRad,
                         [&](double x) { return twoWt(t1W, t2W, sm((x - 0.33) / 0.14)); },
                         12, {0.5, 0.5}, 1);

                constexpr int nl = 8;
                const double tl = G.talon * (ti < 2 ? 1.12 : 0.92);
                const double a0 = std::atan2(hArr[5][1] - hArr[4][1], hArr[5][0] - hArr[4][0]) + rad(16.0);
                const V3 fineEnd{fineArr.back()[0], fineArr.back()[1], fineArr.back()[2]};
                std::vector<V3> clawPts(nl + 1);
                std::vector<double> clawRad(nl + 1);
                clawPts[0] = fineEnd + mulMV(t1f.R, {0.0, tr * 0.22, -tr * 0.35});
                clawRad[0] = tr * 0.74 + 0.00012;
                for (int k = 0; k < nl; ++k) {
                    const double u = static_cast<double>(k) / static_cast<double>(nl - 1);
                    const double x = a0 - rad(86.0 * u);
                    clawPts[static_cast<size_t>(k + 1)] =
                        clawPts[static_cast<size_t>(k)] +
                        mulMV(t1f.R, {0.0, std::sin(x), std::cos(x)}) * (tl / static_cast<double>(nl));
                    clawRad[static_cast<size_t>(k + 1)] =
                        tr * 0.74 * (1.0 - std::pow(static_cast<double>(k + 1) / static_cast<double>(nl), 1.25)) + 0.00012;
                }
                for (auto& pt : clawPts) pt = {pt.x * mir.x, pt.y * mir.y, pt.z * mir.z};
                mb.tubes("Claws", clawPts, clawRad, [&](double) { return t2W; }, 8, {0.5, 0.5}, 1);
                toeLines.push_back(std::move(finePts));
            }
            if (G.web > 0.0 && toeLines.size() >= 4) {
                constexpr int kWebPairs[2][2] = {{1, 2}, {2, 3}};
                constexpr int kWebRows = 10;
                const V3 bUp = colM(B, 1);
                const V3 webDip{bUp.x * mir.x * (tr * 0.35),
                                bUp.y * (tr * 0.35),
                                bUp.z * (tr * 0.35)};
                for (const auto& pr : kWebPairs) {
                    const auto& la = toeLines[static_cast<size_t>(pr[0])];
                    const auto& lb = toeLines[static_cast<size_t>(pr[1])];
                    if (la.empty() || lb.empty()) continue;
                    std::vector<V3> webP;
                    webP.reserve(kWebRows * 3);
                    for (int ri = 0; ri < kWebRows; ++ri) {
                        const size_t ia = static_cast<size_t>(
                            std::lround(static_cast<double>(ri) *
                                        static_cast<double>(la.size() - 1) /
                                        static_cast<double>(kWebRows - 1)));
                        const size_t ib = static_cast<size_t>(
                            std::lround(static_cast<double>(ri) *
                                        static_cast<double>(lb.size() - 1) /
                                        static_cast<double>(kWebRows - 1)));
                        const V3& pa = la[ia];
                        const V3& pb = lb[ib];
                        const V3 mid = (pa + pb) * 0.5 - webDip;
                        webP.push_back(pa);
                        webP.push_back(mid);
                        webP.push_back(pb);
                    }
                    std::vector<std::pair<double, double>> webUV(kWebRows * 3, {0.5, 0.5});
                    mb.putConstWt("Legs", kWebRows, 3, webP, webUV, taW, false, sd < 0.0, false);
                }
            }
        }
    }

    // 5. Transform to world metres and compute vertex normals
    static const char* kPartOrder[6] = {"Body", "Bill", "Eyes", "Feathers", "Legs", "Claws"};
    output.clear();
    for (const char* pname : kPartOrder) {
        auto it = mb.parts.find(pname);
        if (it == mb.parts.end()) continue;
        const auto& src = it->second;
        RigBody::Part part;
        part.name = pname;
        const size_t vCount = src.P.size();
        part.points.resize(vCount);
        part.normals.assign(vCount, {0.0, 0.0, 0.0});
        part.uvs = src.uv;
        part.triangles = src.f;
        part.weights = src.w;

        for (size_t i = 0; i < vCount; ++i) {
            part.points[i] = mulMV(q.R, src.P[i]) * S.scale + q.at;
        }
        for (size_t t = 0; t + 2 < part.triangles.size(); t += 3) {
            const unsigned i0 = part.triangles[t + 0];
            const unsigned i1 = part.triangles[t + 1];
            const unsigned i2 = part.triangles[t + 2];
            const V3 fn = crossV(part.points[i1] - part.points[i0],
                                 part.points[i2] - part.points[i0]);
            part.normals[i0] = part.normals[i0] + fn;
            part.normals[i1] = part.normals[i1] + fn;
            part.normals[i2] = part.normals[i2] + fn;
        }
        for (size_t i = 0; i < vCount; ++i) {
            part.normals[i] = unitV(part.normals[i], 1e-20);
        }
        output.push_back(std::move(part));
    }
    error.clear();
    return true;
}

bool build(const nlohmann::json& bodyDoc, const RigMotion::Rig& rig,
           std::vector<RigBody::Part>& output, std::string& error) {
    (void)rig;
    return buildLod(bodyDoc, 0, output, error);
}

} // namespace BirdBody
