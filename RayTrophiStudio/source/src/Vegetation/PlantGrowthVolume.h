#pragma once
// Continuous limits adapted from ProcThreeTree 2bb8c3a src/pruning.js (MIT).
// Copyright (c) 2026 SamG-Coder and contributors. See assets/licenses/procthreetree.
#include "Vegetation/PttMath.h"
#include "Vegetation/Recipe.h"

#include <cmath>
#include <vector>

namespace Vegetation::Volume {

inline bool active(const Recipe& p) {
    return p.widthCap > 0 || p.heightCap > 0 || p.depthCap > 0;
}

// The last fifth approaches the limit asymptotically. Its derivative is
// 1 / d^2. Apply the inverse transpose to existing smooth / split normals.
inline double limit(double x, double cap, double& normal) {
    if (cap <= 0 || std::abs(x) <= cap * 0.8) {
        return x;
    }
    const double d = 5 * std::abs(x) / cap - 3;
    normal *= d * d;
    return std::copysign(cap * (1 - 0.2 / d), x);
}

// Recover a recipe coordinate from the visible control. The limit is an
// asymptote, so dragging onto or past the boundary has no finite solution.
inline bool unprojectControl(double shown, double cap, double& source) {
    if (!std::isfinite(shown)) {
        return false;
    }
    const double magnitude = std::abs(shown);
    if (cap <= 0 || magnitude <= 0.8 * cap) {
        source = shown;
        return true;
    }
    if (magnitude >= cap) {
        return false;
    }
    source = std::copysign(cap * (0.6 + 0.04 * cap / (cap - magnitude)), shown);
    return std::isfinite(source);
}

inline Ptt::Vec3 project(const Recipe& p, Ptt::Vec3 v, Ptt::Vec3& n) {
    v.x = limit(v.x, p.widthCap * 0.5, n.x);
    if (v.y > 0) {
        v.y = limit(v.y, p.heightCap, n.y);
    }
    v.z = limit(v.z, p.depthCap * 0.5, n.z);
    return v;
}

inline Ptt::Vec3 point(const Recipe& p, Ptt::Vec3 v) {
    Ptt::Vec3 unused;
    return project(p, v, unused);
}

inline void apply(const Recipe& p, std::vector<float>& xyz, std::vector<float>* normals = nullptr) {
    if (!active(p)) {
        return;
    }
    for (size_t i = 0; i + 2 < xyz.size(); i += 3) {
        Ptt::Vec3 n;
        if (normals) {
            n.set((*normals)[i], (*normals)[i + 1], (*normals)[i + 2]);
        }
        const auto v = project(p, {xyz[i], xyz[i + 1], xyz[i + 2]}, n);
        if (v.x == xyz[i] && v.y == xyz[i + 1] && v.z == xyz[i + 2]) {
            continue;
        }
        xyz[i] = float(v.x);
        xyz[i + 1] = float(v.y);
        xyz[i + 2] = float(v.z);
        if (normals) {
            n.normalize();
            (*normals)[i] = float(n.x);
            (*normals)[i + 1] = float(n.y);
            (*normals)[i + 2] = float(n.z);
        }
    }
}

} // namespace Vegetation::Volume
