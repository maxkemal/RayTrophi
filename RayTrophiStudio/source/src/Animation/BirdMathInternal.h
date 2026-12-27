#pragma once
#include "Animation/BirdBody.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace BirdBody::Detail {

constexpr double kPi = 3.14159265358979323846;

inline double rad(double deg) {
    return deg * (kPi / 180.0);
}

inline double clip01(double x) {
    return std::clamp(x, 0.0, 1.0);
}

inline double sm(double x) {
    const double t = clip01(x);
    return t * t * (3.0 - 2.0 * t);
}

inline double lerpD(double a, double b, double t) {
    return a * (1.0 - t) + b * t;
}

inline V3 operator+(const V3& a, const V3& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline V3 operator-(const V3& a, const V3& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline V3 operator-(const V3& a) {
    return {-a.x, -a.y, -a.z};
}
inline V3 operator*(const V3& a, double s) {
    return {a.x * s, a.y * s, a.z * s};
}
inline V3 operator*(double s, const V3& a) {
    return {a.x * s, a.y * s, a.z * s};
}
inline V3 lerpV(const V3& a, const V3& b, double t) {
    return a * (1.0 - t) + b * t;
}
inline double dotV(const V3& a, const V3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline V3 crossV(const V3& a, const V3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}
inline double normV(const V3& a) {
    return std::sqrt(dotV(a, a));
}
inline V3 unitV(const V3& a, double eps = 1e-12) {
    const double n = normV(a) + eps;
    return {a.x / n, a.y / n, a.z / n};
}

inline M3 mulM(const M3& a, const M3& b) {
    M3 out;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out.m[r][c] = a.m[r][0] * b.m[0][c] +
                          a.m[r][1] * b.m[1][c] +
                          a.m[r][2] * b.m[2][c];
        }
    }
    return out;
}

inline M3 transposeM(const M3& a) {
    M3 out;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out.m[r][c] = a.m[c][r];
        }
    }
    return out;
}

inline V3 mulMV(const M3& a, const V3& v) {
    return {
        a.m[0][0] * v.x + a.m[0][1] * v.y + a.m[0][2] * v.z,
        a.m[1][0] * v.x + a.m[1][1] * v.y + a.m[1][2] * v.z,
        a.m[2][0] * v.x + a.m[2][1] * v.y + a.m[2][2] * v.z,
    };
}

inline V3 colM(const M3& a, int c) {
    return {a.m[0][c], a.m[1][c], a.m[2][c]};
}

inline M3 fromCols(const V3& x, const V3& y, const V3& z) {
    M3 out;
    out.m[0][0] = x.x; out.m[0][1] = y.x; out.m[0][2] = z.x;
    out.m[1][0] = x.y; out.m[1][1] = y.y; out.m[1][2] = z.y;
    out.m[2][0] = x.z; out.m[2][1] = y.z; out.m[2][2] = z.z;
    return out;
}

inline M3 basisM(const V3& yIn, const V3& zIn) {
    const V3 z = unitV(zIn);
    const V3 y = unitV(yIn - z * dotV(yIn, z));
    return fromCols(crossV(y, z), y, z);
}

inline M3 rxM(double deg) {
    const double a = rad(deg);
    const double c = std::cos(a);
    const double s = std::sin(a);
    M3 out;
    out.m[0][0] = 1.0; out.m[0][1] = 0.0; out.m[0][2] = 0.0;
    out.m[1][0] = 0.0; out.m[1][1] = c;   out.m[1][2] = -s;
    out.m[2][0] = 0.0; out.m[2][1] = s;   out.m[2][2] = c;
    return out;
}

inline M3 axisM(const V3& vIn, double deg) {
    const V3 v = unitV(vIn, 0.0);
    const double a = rad(deg);
    const double s = std::sin(a);
    const double c = std::cos(a);
    M3 K;
    K.m[0][0] = 0.0;  K.m[0][1] = -v.z; K.m[0][2] = v.y;
    K.m[1][0] = v.z;  K.m[1][1] = 0.0;  K.m[1][2] = -v.x;
    K.m[2][0] = -v.y; K.m[2][1] = v.x;  K.m[2][2] = 0.0;
    const M3 K2 = mulM(K, K);
    M3 out;
    for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) {
            out.m[r][col] = (r == col ? 1.0 : 0.0) + s * K.m[r][col] + (1.0 - c) * K2.m[r][col];
        }
    }
    return out;
}

inline double interp1D(double x, const double* xp, const double* fp, size_t n) {
    if (n == 0) return 0.0;
    if (x <= xp[0]) return fp[0];
    if (x >= xp[n - 1]) return fp[n - 1];
    for (size_t i = 0; i + 1 < n; ++i) {
        if (x <= xp[i + 1]) {
            const double span = xp[i + 1] - xp[i];
            const double t = span > 1e-18 ? (x - xp[i]) / span : 0.0;
            return fp[i] * (1.0 - t) + fp[i + 1] * t;
        }
    }
    return fp[n - 1];
}

template <size_t D>
inline std::vector<std::array<double, D>> splineCatmull(
    const std::vector<std::array<double, D>>& rows, int n) {
    if (rows.size() < 2 || n <= 1) return rows;
    std::vector<std::array<double, D>> Q;
    Q.reserve(rows.size() + 2);
    std::array<double, D> first{}, last{};
    for (size_t d = 0; d < D; ++d) {
        first[d] = 2.0 * rows.front()[d] - rows[1][d];
        last[d] = 2.0 * rows.back()[d] - rows[rows.size() - 2][d];
    }
    Q.push_back(first);
    for (const auto& r : rows) Q.push_back(r);
    Q.push_back(last);

    std::vector<std::array<double, D>> out;
    out.reserve((rows.size() - 1) * static_cast<size_t>(n) + 1);
    for (size_t i = 1; i + 2 < Q.size(); ++i) {
        for (int k = 0; k < n; ++k) {
            const double t = static_cast<double>(k) / static_cast<double>(n);
            const double t2 = t * t;
            const double t3 = t2 * t;
            std::array<double, D> val{};
            for (size_t d = 0; d < D; ++d) {
                const double a = Q[i - 1][d];
                const double b = Q[i][d];
                const double c = Q[i + 1][d];
                const double e = Q[i + 2][d];
                val[d] = 0.5 * ((2.0 * b) + (c - a) * t +
                                (2.0 * a - 5.0 * b + 4.0 * c - e) * t2 +
                                (3.0 * b - a - 3.0 * c + e) * t3);
            }
            out.push_back(val);
        }
    }
    out.push_back(rows.back());
    return out;
}

struct BirdRand {
    uint32_t s = 0;
    explicit BirdRand(uint32_t seed) {
        s = static_cast<uint32_t>((static_cast<uint64_t>(seed) * 2654435761ull) % 4294967296ull);
    }
    double u() {
        s = static_cast<uint32_t>((static_cast<uint64_t>(s) * 1664525ull + 1013904223ull) %
                                  4294967296ull);
        return static_cast<double>(s) / 4294967296.0;
    }
    double n() {
        return (u() + u() + u() + u() - 2.0) * 1.7320508;
    }
};

struct WingFeatherFrame {
    char kind = 'P';
    int i = 0;
    V3 o;
    M3 R;
    double L = 0.0;
    double W = 0.0;
    double slot = 0.0;
    double vane = 0.5;
};

struct WingBuild {
    std::array<V3, 5> p;
    M3 A;
    M3 H;
    double elev = 0.0;
    std::vector<WingFeatherFrame> feathers;
};

struct ChainNode {
    M3 R;
    V3 rest;
    V3 o;
};

double birdFrontZ(const Species& S, double k);
V3 birdSide(const Species& S, double z, double k);
Frame birdLay(const Species& S, double k0, double z0, double k1, double L, double l0, double l1);
Frame birdBlend(const V3& o, const M3& R, const V3& o2, const M3& R2, double t);
std::array<ChainNode, 5> birdChain(const Species& S, const std::array<double, 3>& neck,
                                   double head, double pull);
WingBuild birdWing(const Species& S, const WingPose& wp);
Frame birdCovert(const Species& S, const WingBuild& w, double f, double r, double v, double& outT);
Frame birdShield(const Species& S, double r, double v, double L, double odd = 0.0, double dk = 0.0);
V3 birdGape(const Species& S, double t);

} // namespace BirdBody::Detail
