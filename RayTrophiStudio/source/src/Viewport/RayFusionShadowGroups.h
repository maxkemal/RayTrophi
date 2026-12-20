#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace Backend {

// Immutable full-resolution cuts. A new raster upload gets a new identity
// even when the driver recycles both buffer addresses.
struct ShadowGroupPlan {
    inline static std::atomic<uint64_t> allocated{0};
    uint64_t reservation = 0;
    uint32_t material = 0;
    uint32_t overlappingPairs = 0;
    float originalTransform[16]{};
    std::vector<uint32_t> corners;
    std::vector<uint32_t> ends;

    // Compute once at upload, in object space. Include touching boxes so
    // coplanar terrain is measurable even when a box has zero volume.
    void measureOverlap(const std::vector<float>& positions) {
        struct Box {
            float low[3];
            float high[3];
        };
        std::vector<Box> boxes;
        boxes.reserve(ends.size());
        size_t first = 0;
        for (const auto end : ends) {
            Box box{};
            for (size_t i = first; i < end; ++i) {
                const auto vertex = 3ull * corners[i];
                for (unsigned axis = 0; axis < 3; ++axis) {
                    const float value = positions[vertex + axis];
                    if (i == first || value < box.low[axis]) {
                        box.low[axis] = value;
                    }
                    if (i == first || value > box.high[axis]) {
                        box.high[axis] = value;
                    }
                }
            }
            for (const auto& other : boxes) {
                bool intersects = true;
                for (unsigned axis = 0; axis < 3; ++axis) {
                    if (box.high[axis] < other.low[axis] || other.high[axis] < box.low[axis]) {
                        intersects = false;
                        break;
                    }
                }
                if (intersects) {
                    ++overlappingPairs;
                }
            }
            boxes.push_back(box);
            first = end;
        }
    }

    ~ShadowGroupPlan() {
        allocated.fetch_sub(reservation);
    }

    static unsigned width() {
        static const unsigned value = [] {
            const char* s = std::getenv("RT_SHADOW_MESHLETS");
            if (!s) {
                return 0u;
            }
            if (std::strcmp(s, "8") == 0) {
                return 8u;
            }
            if (std::strcmp(s, "32") == 0) {
                return 32u;
            }
            return std::strcmp(s, "128") == 0 ? 128u : 0u;
        }();
        return value;
    }

    template<class Mesh, class Matrix>
    static std::shared_ptr<const ShadowGroupPlan> make(
        const Mesh& mesh, const std::vector<uint32_t>& indices, const Matrix& transform) {
        const unsigned pack = width();
        const auto count = mesh.indexCount ? mesh.indexCount : mesh.vertexCount;
        if (!pack || mesh.hasSkinning || mesh.indexCount != indices.size() ||
            count < 3u * 4096 || count % 3 || mesh.vertexCount < 3 ||
            mesh.cpuPositions.size() != 3ull * mesh.vertexCount ||
            mesh.cpuMatIds.size() != mesh.vertexCount || mesh.shadowGeometryRevision ||
            !mesh.vertexBuffer.deviceAddress || !mesh.matIdBuffer.deviceAddress) {
            return {};
        }
        const auto id = mesh.cpuMatIds.front();
        if (std::any_of(mesh.cpuMatIds.begin(), mesh.cpuMatIds.end(),
                        [id](uint32_t m) { return m != id; })) {
            return {};
        }

        auto plan = std::make_shared<ShadowGroupPlan>();
        // Reserve before sorting, including worst-case Morton workspace and
        // group offsets. Keep the charge conservative until the last reader.
        constexpr uint64_t limit = 32ull << 20;
        const uint64_t charge = 8ull * count + 4096;
        plan->reservation = charge;
        if (allocated.fetch_add(charge) + charge > limit) {
            return {};
        }
        plan->material = id;
        static_assert(sizeof(Matrix) == sizeof(plan->originalTransform));
        std::memcpy(plan->originalTransform, &transform, sizeof(Matrix));
        const auto& p = mesh.cpuPositions;
        double lo[3] = {p[0], p[1], p[2]};
        double hi[3] = {p[0], p[1], p[2]};
        for (size_t i = 0; i < p.size(); ++i) {
            if (!std::isfinite(p[i])) {
                return {};
            }
            lo[i % 3] = (std::min)(lo[i % 3], double(p[i]));
            hi[i % 3] = (std::max)(hi[i % 3], double(p[i]));
        }
        const auto vertex = [&](uint32_t i) {
            return indices.empty() ? i : indices[i];
        };
        std::vector<uint64_t> order;
        order.reserve(count / 3);
        for (uint32_t t = 0; t < count; t += 3) {
            double center[3]{};
            for (unsigned j = 0; j < 3; ++j) {
                const auto v = vertex(t + j);
                if (v >= mesh.vertexCount) {
                    return {};
                }
                for (unsigned a = 0; a < 3; ++a) {
                    center[a] += p[3ull * v + a];
                }
            }
            uint64_t code = 0;
            for (unsigned a = 0; a < 3; ++a) {
                const double span = hi[a] - lo[a];
                const double u = span ? (center[a] / 3 - lo[a]) / span : 0;
                const auto q = uint32_t(std::clamp(u, 0., 1.) * 1023.);
                for (unsigned bit = 0; bit < 10; ++bit) {
                    code |= uint64_t((q >> bit) & 1u) << (3 * bit + a);
                }
            }
            order.push_back((code << 32) | t);
        }
        std::sort(order.begin(), order.end());
        plan->corners.reserve(count);
        // Even three previously unseen vertices fit through triangle 21.
        plan->ends.reserve(1 + count / (63 * pack));
        uint32_t local[64]{};
        unsigned used = 0, triangles = 0, leaves = 0;
        for (uint64_t entry : order) {
            uint32_t tri[3]{};
            unsigned added = 0;
            for (unsigned j = 0; j < 3; ++j) {
                tri[j] = vertex(uint32_t(entry) + j);
                if (std::find(local, local + used, tri[j]) == local + used) {
                    ++added;
                }
            }
            if (used + added > 64 || triangles == 124) {
                used = triangles = 0;
                if (++leaves == pack) {
                    plan->ends.push_back(uint32_t(plan->corners.size()));
                    leaves = 0;
                }
            }
            for (auto v : tri) {
                if (std::find(local, local + used, v) == local + used) {
                    local[used++] = v;
                }
                plan->corners.push_back(v);
            }
            ++triangles;
        }
        plan->ends.push_back(count);
        if (plan->ends.size() < 2 || plan->ends.size() > 1024) {
            return {};
        }
        plan->measureOverlap(p);
        return plan;
    }
};
} // namespace Backend
