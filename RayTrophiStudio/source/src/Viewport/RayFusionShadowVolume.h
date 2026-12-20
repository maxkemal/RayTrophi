#pragma once

#include "Matrix4x4.h"
#include "Vec3.h"
#include <cstdint>
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <cstring>

// Conservative envelope of all possible depth-prepass receivers. Never use
// raster visibility of the caster. A bounded pass uses a full-scene overflow query.
namespace Backend {
struct ShadowVolume {
    // Exact inputs, not a quantized camera cell. A depth tile crossing its
    // threshold must invalidate selection even if the camera never moves.
    struct Query {
        std::array<float, 16> matrix{};
        std::array<float, 8> limits{};
        std::array<float, 4> view{};
        std::array<float, 32> emitterRadii{};
        std::array<unsigned char, 32 * 80> lights{};
        unsigned width = 0, height = 0;
        uint32_t mask = 0;

        bool operator==(const Query& rhs) const {
            return width == rhs.width && height == rhs.height && mask == rhs.mask &&
                   view == rhs.view && limits == rhs.limits && matrix == rhs.matrix &&
                   emitterRadii == rhs.emitterRadii && lights == rhs.lights;
        }
    } query;
    struct Plane {
        Vec3 n;
        float w;
        float ax = 0, ay = 0, az = 0;

        void prepare() {
            ax = std::abs(n.x);
            ay = std::abs(n.y);
            az = std::abs(n.z);
        }

        float supportAt(const Vec3& c, const Vec3& e) const {
            return dot3(n, c) + w + (ax * e.x + ay * e.y + az * e.z);
        }
    };
    struct Sweep {
        float slope[5];
        float regionSlope[8][4]{};
        float end;
        Vec3 sweepAxis{};
        float sweepLength = 0;
        Vec3 position{};
        Vec3 axis{};
        float range = 0;
        float cutoff = -1;
        float emitterRadius = 0;
        bool local = false;

        // A segment between two balls lies inside their convex hull. Its
        // common tangent in the axial section has unit normal (-k,sqrt(1-k²)).
        // Segment distance equals radial distance only when the projection
        // lies between endpoints. Else rely on the enclosing capsule.
        bool missesHull(float receiver, float along, float distanceSq, float pad) const {
            if (!local || !(sweepLength > 0) || !(along > 0 && along < sweepLength)) {
                return false;
            }
            const float k = (emitterRadius - receiver) / sweepLength;
            if (!(std::abs(k) < 1.f)) {
                return false; // Nested balls or invalid input.
            }
            const float limit = receiver + k * along + pad +
                                1e-5f * (sweepLength + receiver + emitterRadius);
            return distanceSq * (1.f - k * k) > limit * limit;
        }

        bool outsideLocal(const Vec3& center, const Vec3& extent) const {
            if (range <= 0 && cutoff < -0.5f) {
                return false;
            }
            const Vec3 delta = position - center;
            const float distance = delta.length();
            const float radius = extent.length() + emitterRadius + 0.25f;
            if (!std::isfinite(distance) || !std::isfinite(radius)) {
                return false;
            }
            if (range > 0 && distance > range + radius) {
                return true;
            }
            // A point inside the cone must be able to reach its minimum
            // axial projection even at the nearest possible distance.
            const float bound = cutoff >= 0 ? distance - radius : distance + radius;
            return cutoff > -0.5f && distance > radius &&
                   dot3(delta, axis) + radius * 1.001f < cutoff * bound;
        }
    };
    std::array<Plane, 5> planes{};
    std::array<Sweep, 32> lights{};
    unsigned count = 0;
    Vec3 eye{};
    float receiverRadius = 0;
    struct Region {
        std::array<Plane, 4> sides{};
        float radius = 0;
    };
    std::array<Region, 8> regions{};
    unsigned regionCount = 0;

    // Intersect the same light parameter interval with each tile's clip sides.
    // The padded radius bounds distance to the entire ray segment.
    bool reachesRegion(const Sweep& light, const Vec3& center, const Vec3& extent,
                       float distanceSq, float along, float pad, float lo, float hi) const {
        for (unsigned t = 0; t < regionCount; ++t) {
            const auto& tile = regions[t];
            const float reach = (std::max)(tile.radius, light.emitterRadius) + pad;
            if (distanceSq > reach * reach || light.missesHull(tile.radius, along, distanceSq, pad)) {
                continue;
            }
            float a = lo, b = hi;
            for (int k = 0; k < 4; ++k) {
                const auto& p = tile.sides[k];
                const float support = p.supportAt(center, extent)
                                    + 0.5f + 1e-5f * std::abs(p.w);
                const float d = light.regionSlope[t][k];
                if (!std::isfinite(support) || !std::isfinite(d)) {
                    return true;
                }
                if (d > 0) {
                    b = (std::min)(b, support / d);
                } else if (d < 0) {
                    a = (std::max)(a, support / d);
                } else if (support < 0) {
                    b = -1;
                }
                if (a > b) {
                    break;
                }
            }
            if (a <= b) {
                return true;
            }
        }
        return false;
    }

    static float dot3(const Vec3& a, const Vec3& b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    static bool finite3(const Vec3& v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    }

    template<class Light>
    ShadowVolume(const Matrix4x4& vp, unsigned width, unsigned height,
                 const Light (&packed)[32], uint32_t mask, const Vec3& camera, float radius,
                 const std::array<float, 8>& limits = {},
                 const std::array<float, 32>& emitterRadii = {})
        : eye(camera), receiverRadius(radius) {
        static_assert(sizeof(packed) == 32 * 80);
        static_assert(sizeof(vp.m) == 16 * sizeof(float));
        std::memcpy(query.matrix.data(), vp.m, sizeof(vp.m));
        query.limits = limits;
        query.view = {camera.x, camera.y, camera.z, radius};
        query.width = width;
        query.height = height;
        query.mask = mask;
        for (unsigned i = 0; i < 32; ++i) {
            if (mask & (1u << i)) {
                query.emitterRadii[i] = emitterRadii[i];
                std::memcpy(query.lights.data() + i * sizeof(Light), &packed[i], sizeof(Light));
            }
        }
        if (!width || !height || !mask) {
            return;
        }
        // Unjittered clip sides plus positive w. Leave depth unbounded to
        // include distant terrain. Orthographic jitter needs a different guard.
        for (int k = 0; k < 5; ++k) {
            const int axis = k / 2;
            const float sign = k == 4 ? 0.f : (k % 2 ? -1.f : 1.f);
            const float guard = 1.f + 4.f / float(axis ? height : width);
            const auto term = [&](int j) {
                return float(guard * vp.m[3][j] + sign * vp.m[axis][j]);
            };
            Vec3 n(term(0), term(1), term(2));
            const float len = n.length();
            if (!(len > 1e-6f) || !std::isfinite(len) || !std::isfinite(term(3) / len)) {
                return;
            }
            planes[k] = {n * (1.f / len), term(3) / len};
            planes[k].prepare();
        }
        for (unsigned t = 0; radius > 0 && t < limits.size(); ++t) {
            if (!(limits[t] > 0)) {
                continue; // All pixels in this tile trace fullScene.
            }
            auto& tile = regions[regionCount++];
            tile.radius = limits[t];
            for (int k = 0; k < 4; ++k) {
                const int axis = k / 2;
                const float sign = k % 2 ? -1.f : 1.f;
                const float edge = axis ? float(t / 4 + k % 2) - 1.f
                                        : float(t % 4 + k % 2) * 0.5f - 1.f;
                const float w = 4.f / float(axis ? height : width) - sign * edge;
                const auto term = [&](int j) {
                    return float(w * vp.m[3][j] + sign * vp.m[axis][j]);
                };
                Vec3 n(term(0), term(1), term(2));
                const float len = n.length();
                if (!(len > 1e-6f) || !std::isfinite(len) || !std::isfinite(term(3) / len)) {
                    return;
                }
                tile.sides[k] = {n * (1.f / len), term(3) / len};
                tile.sides[k].prepare();
            }
        }
        unsigned active = 0;
        for (unsigned i = 0; i < 32; ++i) {
            if (!(mask & (1u << i))) {
                continue;
            }
            const bool sun = packed[i].positionType[3] > 0.5f;
            const auto* data = sun ? packed[i].toLight : packed[i].positionType;
            Vec3 v(data[0], data[1], data[2]);
            if (!finite3(v)) {
                return;
            }
            if (sun) {
                const float len = v.length();
                if (!(len > 1e-6f) || !std::isfinite(len)) {
                    return;
                }
                v = v * (1.f / len);
            }
            auto& light = lights[active++];
            light.end = sun ? 100001.f : 1.f;
            // Receiver ball swept to the sun or to a local point. A capsule
            // overestimates the latter cone and includes all segment endpoints.
            light.sweepAxis = sun ? v : v - eye;
            light.sweepLength = sun ? light.end : light.sweepAxis.length();
            if (!sun && light.sweepLength > 1e-6f) {
                light.sweepAxis = light.sweepAxis * (1.f / light.sweepLength);
            }
            if (!sun) {
                light.local = true;
                light.emitterRadius = emitterRadii[i];
                if (!(light.emitterRadius >= 0) || !std::isfinite(light.emitterRadius) ||
                    !std::isfinite(light.sweepLength)) {
                    return; // Unknown active emitter: preserve the full set.
                }
                light.position = v;
                const auto& sphere = packed[i].sphere;
                const Vec3 origin(sphere[0], sphere[1], sphere[2]);
                if (sphere[3] > 0 && std::isfinite(sphere[3]) && finite3(origin)) {
                    light.range = sphere[3] + (origin - v).length();
                }
                const auto& cone = packed[i].toLight;
                light.axis = Vec3(cone[0], cone[1], cone[2]);
                if (packed[i].positionType[3] < -0.5f && cone[3] >= 0 && cone[3] <= 1 &&
                    std::abs(light.axis.length() - 1.f) < 0.0001f) {
                    // Negative cutoff needs the farthest distance instead.
                    light.cutoff = cone[3] - 0.0002f;
                }
            }
            for (unsigned t = 0; t < regionCount; ++t) {
                for (int k = 0; k < 4; ++k) {
                    const auto& p = regions[t].sides[k];
                    const float slope = dot3(p.n, v) + (sun ? 0.f : p.w - light.emitterRadius);
                    if (!std::isfinite(slope)) {
                        return;
                    }
                    light.regionSlope[t][k] = slope - 1e-5f * (1.f + std::abs(slope));
                }
            }
            for (int k = 0; k < 5; ++k) {
                const auto& p = planes[k];
                // For inside-positive planes P, a caster C on a shadow ray
                // satisfies P(C) >= t*n.D or P(C) >= t*P(local source).
                // Minimize P over the entire source ball, including its center.
                const float slope = dot3(p.n, v) + (sun ? 0.f : p.w - light.emitterRadius);
                if (!std::isfinite(slope)) {
                    return;
                }
                light.slope[k] = slope - 1e-5f * (1.f + std::abs(slope));
            }
        }
        count = active;
    }

    bool intersects(const Vec3& center, const Vec3& extent, bool& tested) const {
        if (!count || !finite3(center) || !finite3(extent) ||
            extent.x < 0 || extent.y < 0 || extent.z < 0) {
            return true;
        }
        float support[5];
        bool prepared = false;
        const float x = center.x - eye.x;
        const float y = center.y - eye.y;
        const float z = center.z - eye.z;
        const float radius = std::sqrt(dot3(extent, extent));
        const float reach = receiverRadius + radius + 0.5f;
        if (!std::isfinite(reach)) {
            return true;
        }
        tested = true;
        for (unsigned i = 0; i < count; ++i) {
            const auto& light = lights[i];
            float distanceSq = 0, projection = 0;
            if (receiverRadius > 0 && light.sweepLength > 1e-6f) {
                const auto& axis = light.sweepAxis;
                projection = x * axis.x + y * axis.y + z * axis.z;
                const float along = std::clamp(projection, 0.f, light.sweepLength);
                const float dx = x - axis.x * along;
                const float dy = y - axis.y * along;
                const float dz = z - axis.z * along;
                distanceSq = dx * dx + dy * dy + dz * dz;
                if (!std::isfinite(distanceSq)) {
                    return true;
                }
                const float bound = (std::max)(reach, light.emitterRadius + radius + 0.5f);
                if (distanceSq > bound * bound ||
                    light.missesHull(receiverRadius, projection, distanceSq, radius + 0.5f)) {
                    continue;
                }
            }
            // Most distant plants miss every sweep. Only evaluate clip planes
            // once a light survives the capsule test, then reuse across lights.
            if (!prepared) {
                bool inside = true;
                for (int k = 0; k < 5; ++k) {
                    const auto& p = planes[k];
                    support[k] = p.supportAt(center, extent)
                               + 0.25f + 1e-5f * std::abs(p.w);
                    if (!std::isfinite(support[k])) {
                        return true;
                    }
                    inside &= support[k] >= 0;
                }
                if (inside && receiverRadius <= 0) {
                    return true;
                }
                prepared = true;
            }
            if (light.outsideLocal(center, extent)) {
                continue;
            }
            float lo = 0, hi = lights[i].end;
            for (int k = 0; k < 5; ++k) {
                const float d = lights[i].slope[k];
                if (d > 0) {
                    hi = (std::min)(hi, support[k] / d);
                } else if (d < 0) {
                    lo = (std::max)(lo, support[k] / d);
                } else if (support[k] < 0) {
                    hi = -1;
                }
                if (lo > hi) {
                    break;
                }
            }
            if (lo <= hi && (!regionCount ||
                reachesRegion(light, center, extent, distanceSq, projection, radius + 0.5f, lo, hi))) {
                return true;
            }
        }
        return false;
    }

    // Bound the *entire* region where either cut could change a receiver.
    // No surface normal estimate or continuity assumption across depth edges.
    // The perspective projection of a convex hull with positive w stays
    // inside the projected endpoint hull. Test every active light separately.
    bool subpixelShadow(const Vec3& center, const Vec3& extent) const {
        if (!count || !(receiverRadius > 0) || !std::isfinite(receiverRadius)) return false;
        const double size = extent.length();
        if (!(size > 0) || !finite3(center) || !finite3(eye)) return false;
        // Leave room for float transforms and normalization in the ray pass.
        const double precision = 2e-6 * (1.0 + center.length() + eye.length());
        const double r = size * 1.0001 + precision;
        const double reach = (double((center - eye).length()) + r + receiverRadius) * 1.0001;
        if (!std::isfinite(reach)) return false;

        // Enclose the world sphere with a cube. Row norms bound clip-space
        // perturbations, including the denominator at off-axis positions.
        const auto row = [&](int i, double x, double y, double z) {
            const float* a = query.matrix.data() + 4*i;
            return a[0]*x + a[1]*y + a[2]*z + a[3];
        };
        const auto norm = [&](int i) {
            const float* a = query.matrix.data() + 4*i;
            return std::abs(double(a[0])) + std::abs(double(a[1])) + std::abs(double(a[2]));
        };
        const double w = row(3, center.x, center.y, center.z);
        const double nw = norm(3);
        if (!(w > r*nw)) return false;
        const double base[] = {row(0,center.x,center.y,center.z)/w,
                               row(1,center.x,center.y,center.z)/w};
        const double guard[] = {norm(0) + std::abs(base[0])*nw,
                                norm(1) + std::abs(base[1])*nw};
        // Bound distance to the common projected center by 0.25 pixels,
        // hence any pair of affected receiver points differs by <= 0.5 px.
        const auto fits = [&](double x, double y, double z, double radius) {
            const double cw = row(3,x,y,z);
            const double nearW = cw - radius*nw;
            if (!(nearW > 0)) return false;
            const double dx = (std::abs(row(0,x,y,z) - base[0]*cw) + radius*guard[0])
                            * query.width;
            const double dy = (std::abs(row(1,x,y,z) - base[1]*cw) + radius*guard[1])
                            * query.height;
            return dx*dx + dy*dy <= 0.249 * nearW*nearW;
        };
        if (!fits(center.x,center.y,center.z,r)) return false;
        for (unsigned i = 0; i < count; ++i) {
            const auto& light = lights[i];
            const Vec3 delta = light.local ? center - light.position : light.sweepAxis * -1.f;
            double t = (std::min)(reach, double(light.end));
            double radius = r + t*2e-6;
            if (light.local) {
                // R = C + t(C-S). Near the emitter magnification is unbounded.
                const double separation = double(delta.length())*0.9999 - r - light.emitterRadius;
                if (!(separation > 0)) return false;
                t = reach / separation;
                radius = r + t * (r + light.emitterRadius + 2e-6 * delta.length());
            }
            if (!fits(center.x+t*delta.x, center.y+t*delta.y, center.z+t*delta.z, radius))
                return false;
        }
        return true;
    }

    // Only reused during one traversal of an immutable mesh and hierarchy.
    struct WindEnvelope {
        uint32_t record = UINT32_MAX;
        std::array<float, 6> bounds{};
        Vec3 pivot{};
        float radius = 0;
    };

    template<class Placement>
    static bool bounds(const Placement& ri, uint32_t source,
                       const std::vector<uint32_t>& words, WindEnvelope& cached,
                       Vec3& center, Vec3& extent) {
        const auto& box = ri.worldBBox;
        if (!box.is_valid() || !finite3(box.min) || !finite3(box.max)) {
            return false;
        }
        if (source == UINT32_MAX) {
            center = (box.min + box.max) * 0.5f;
            extent = (box.max - box.min) * 0.5f;
            return finite3(center) && finite3(extent);
        }
        // Enclose every rotation about the GPU pivot, including nonuniform
        // scale and shear. Plant angles are GPU-only and may change this frame.
        const auto& local = ri.localBBox;
        const size_t mesh = words[words[2] + size_t(source) * 2 + 1];
        const size_t entry = words[4] + mesh * 4;
        if (!local.is_valid() || !finite3(local.min) || !finite3(local.max) ||
            entry >= words.size() || size_t(words[entry]) + 8 > words.size()) {
            return false;
        }
        const std::array<float, 6> bounds = {local.min.x, local.min.y, local.min.z,
                                             local.max.x, local.max.y, local.max.z};
        if (cached.record != words[entry] || cached.bounds != bounds) {
            float data[6];
            std::memcpy(data, words.data() + words[entry] + 2, sizeof(data));
            const Vec3 pivot(data[0], data[1], data[2]);
            const Vec3 up(data[3], data[4], data[5]);
            if (!finite3(pivot) || !finite3(up) || std::abs(up.length() - 1.f) > 0.001f) {
                return false;
            }
            const float radius = 1.01f * (((local.min + local.max) * 0.5f - pivot).length()
                                          + (local.max - local.min).length() * 0.5f);
            cached = {words[entry], bounds, pivot, radius};
        }
        const auto& pivot = cached.pivot;
        float c[3], e[3];
        for (int k = 0; k < 3; ++k) {
            const auto& row = ri.transform.m[k];
            c[k] = row[0] * pivot.x + row[1] * pivot.y + row[2] * pivot.z + row[3];
            e[k] = cached.radius * std::sqrt(row[0] * row[0] + row[1] * row[1] + row[2] * row[2]);
        }
        center = Vec3(c[0], c[1], c[2]);
        extent = Vec3(e[0], e[1], e[2]);
        return finite3(center) && finite3(extent);
    }
};
} // namespace Backend
