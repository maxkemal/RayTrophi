#pragma once

#include "Viewport/ShadowDirtyReasons.h"
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace Backend {

// A moving cascade should render once, without also copying a snapshot that
// will be obsolete next frame. Admit a new snapshot on the second matching
// static key. An existing exact snapshot can always be restored immediately.
struct ShadowCascadePolicy {
    using Counts = RayFusion::ShadowCascadeCounts;
    struct History {
        std::uint64_t candidate = 0;
        std::uint64_t lastDraw = 0;
        std::uint64_t poseGuard = 0;
    };

    std::vector<History> tiles;

    // A local-light draw can replace a directional tile at any time.
    //
    // Deferral (period > 1, cascades after the nearest one only): the tile is
    // kept while its view matrix, material base and caster set are unchanged,
    // even though caster CONTENT changed (wind sway, skin poses, moving
    // objects, camera-culled scatter lists). The atlas record is rewritten
    // every frame with the current matrix, so the guard MUST include the view:
    // a kept tile sampled through another matrix would be a wrong shadow, not
    // a late one. Content lag is bounded by the period.
    template<class Parts>
    static bool reuse(History& tile, Counts* counts, unsigned period,
                      std::uint64_t frame, bool exact, const Parts& parts, unsigned phase = 0) {
        if (!counts) {
            // Local-light face. Lamps are lit together (dusk, storm), so each
            // keeps its own phase: the redraws spread over the period.
            if (exact) {
                return true;
            }
            const std::uint64_t key = guardOf(parts);
            if (period > 1 && tile.lastDraw && tile.poseGuard == key &&
                frame - tile.lastDraw < period && (frame + phase) % period != 0) {
                return true;
            }
            tile.lastDraw = period > 1 ? frame : 0;
            tile.poseGuard = key;
            return false;
        }
        ++counts->views;
        if (exact) {
            ++counts->cached;
            return true;
        }
        if (period > 1) {
            if (defer(tile, period, frame, guardOf(parts))) {
                ++counts->deferred;
                return true;
            }
        } else {
            tile.lastDraw = 0;
        }
        return false;
    }

    template<class Parts>
    static std::uint64_t guardOf(const Parts& parts) {
        std::uint64_t guard = 1469598103934665603ull;
        for (auto input : {parts.view, parts.base, parts.casterSet}) {
            guard ^= input + 0x9e3779b97f4a7c15ull + (guard << 6) + (guard >> 2);
        }
        return guard;
    }

    // Redraw period of a local light by its distance to the camera. A person
    // walks 2-5 cm in one or two frames: beyond 12 m that is under a pixel.
    static constexpr unsigned localInterval(float distance, int farInterval) {
        if (farInterval <= 1 || distance < 12.0f) return 1u;
        return distance < 45.0f ? 2u : 4u;
    }

    static void draw(Counts* counts, bool dynamic, std::uint64_t triangles) {
        if (counts) {
            ++(dynamic ? counts->dynamic_draws : counts->static_draws);
            counts->triangles += triangles;
        }
    }

    // Projected-size cull for sun cascades: a caster whose largest instance
    // (bounding-box diagonal, world units) spans fewer than `texels` texels of
    // the cascade cannot cast a resolvable shadow there; grass in the middle
    // and far cascades is the typical case. Unknown sizes (0) are kept.
    static constexpr bool smallCaster(float diagonal, float texelWorld, float texels) {
        return texels > 0.0f && diagonal > 0.0f && texelWorld > 0.0f &&
               diagonal < texels * texelWorld;
    }

    // Stable cascade center. `desired` and `kept` are light-space coordinates
    // (side, up, along-light) of the desired and the currently used center,
    // `camera` the camera position in the same basis. The kept center stays
    // while the desired one is within `fraction` of the radius on every axis
    // and the camera is still inside the inner (blend-free) part of the tile.
    static constexpr bool keepCenter(const float desired[3], const float kept[3],
                                     const float camera[2], float radius, float fraction) {
        if (!(fraction > 0.0f) || !(radius > 0.0f)) return false;
        const float limit = fraction * radius;
        for (int axis = 0; axis < 3; ++axis) {
            const float d = desired[axis] - kept[axis];
            if (d > limit || d < -limit) return false;
        }
        // The shader blends to the next cascade over the outer 6% of uv
        // (= 12% of the radius); keep the camera out of that band.
        const float inner = 0.88f * radius;
        for (int axis = 0; axis < 2; ++axis) {
            const float c = camera[axis] - kept[axis];
            if (c > inner || c < -inner) return false;
        }
        return true;
    }

    // A 1024-square D32 restore transfers 4 MiB even if it saves a single
    // draw. Count only opaque global draws that enter the static snapshot.
    struct Work {
        std::uint64_t triangles = 0;
        unsigned draws = 0;

        void add(std::uint64_t perInstance, unsigned instances) {
            triangles += perInstance * instances;
            draws += instances != 0;
        }

        constexpr bool worthwhile(unsigned side) const {
            return draws >= 128 || triangles >= std::uint64_t(side) * side;
        }

        bool enabled(unsigned side) const {
            static const char mode = [] {
                const char* value = std::getenv("RT_SHADOW_CASCADE_DEPTH");
                return value ? value[0] : 'a';
            }();
            if (mode == '0' || mode == '1') {
                return mode == '1';
            }
            return worthwhile(side);
        }
    };

    // In Full quality the global instance buffer still holds all transforms
    // in source order. Reject non-intersecting instances before vertex shading
    // and issue runs of adjacent survivors. Other presets need the GPU's proxy
    // split and keep the existing indirect path. Limit fragmentation and CPU
    // work, falling back to the complete indirect command on any uncertainty.
    struct Ranges {
        struct Run {
            unsigned first;
            unsigned count;
        };
        Run runs[64];
        unsigned size = 0;
        unsigned kept = 0;

        constexpr bool append(unsigned first) {
            if (size && runs[size - 1].first + runs[size - 1].count == first) {
                ++runs[size - 1].count;
            } else if (size < 64) {
                runs[size++] = {first, 1};
            } else {
                return false;
            }
            ++kept;
            return true;
        }

        template<class Mesh, class Instances, class Frustum>
        bool select(const Mesh& mesh, const Instances& instances, const Frustum& frustum,
                    unsigned capacity, std::uint64_t triangles) {
            static const bool enabled = [] {
                const char* value = std::getenv("RT_SHADOW_SCATTER_RANGES");
                return !value || value[0] != '0';
            }();
            const unsigned count = mesh.allocatedInstanceSlots;
            if (!enabled || !mesh.isScatterGroup || mesh.isScatterProxy ||
                mesh.scatterLodExempt || mesh.hasSkinning || count < 8 || count > 8192 ||
                count != mesh.instanceIndices.size() || triangles * count < 150000 ||
                mesh.firstInstance > capacity || count > capacity - mesh.firstInstance) {
                return false;
            }
            for (unsigned i = 0; i < count; ++i) {
                const auto index = mesh.instanceIndices[i];
                if (index >= instances.size()) {
                    return false;
                }
                const auto& instance = instances[index];
                if (!instance.mask) {
                    continue;
                }
                if (!instance.worldBBox.is_valid()) {
                    return false;
                }
                if (frustum.rejects(instance.worldBBox)) {
                    continue;
                }
                if (!append(mesh.firstInstance + i)) {
                    return false;
                }
                // Already too many survivors for direct runs: stop scanning
                // (the caller falls back to the complete indirect command).
                if (kept * 4 > count) {
                    return false;
                }
            }
            return kept * 4 <= count;
        }

        template<class Cmd, class Mesh, class Stats, class Light>
        void submit(Cmd cmd, const Mesh& mesh, Stats& stats, Light* light, Counts& counts,
                    std::uint64_t triangles) const {
            const bool indexed = mesh.indexBuffer.buffer && mesh.indexCount;
            if (indexed) {
                vkCmdBindIndexBuffer(cmd, mesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
            }
            for (unsigned i = 0; i < size; ++i) {
                const auto& run = runs[i];
                if (indexed) {
                    vkCmdDrawIndexed(cmd, mesh.indexCount, run.count, 0, 0, run.first);
                } else {
                    vkCmdDraw(cmd, mesh.vertexCount, run.count, 0, run.first);
                }
            }
            stats.totalDrawCalls += size;
            stats.totalTriangles += triangles * kept;
            counts.dynamic_draws += size;
            counts.triangles += triangles * kept;
            if (light) {
                light->drawCalls += size;
                light->triangles += triangles * kept;
            }
        }
    };

    // Redraw period of a sun cascade (ShadowCascadeTuning::far_update_interval).
    // The nearest drawn cascade always follows every change; a sole cascade
    // covers the foreground and is the nearest. Middle: N, far: 2N (max 16).
    static constexpr unsigned interval(unsigned profile, unsigned ordinal, int farInterval) {
        if (ordinal == 0 || farInterval <= 1) return 1u;
        const unsigned n = static_cast<unsigned>(farInterval);
        const unsigned period = profile >= 2 ? 2u * n : n;
        return period > 16u ? 16u : period;
    }

    static constexpr bool admit(History& tile, std::uint64_t key, std::uint64_t saved) {
        const bool stable = key != 0 && (saved == key || tile.candidate == key);
        tile.candidate = key;
        return stable;
    }

    // Deferral must never advance the real tile signature or last draw time.
    static constexpr bool defer(History& tile, unsigned period, std::uint64_t frame,
                                std::uint64_t guard) {
        if (period > 1 && tile.lastDraw && tile.poseGuard == guard &&
            frame - tile.lastDraw < period) {
            return true;
        }
        tile.lastDraw = frame;
        tile.poseGuard = guard;
        return false;
    }

    template<class Mesh>
    static void changed(Counts* counts, const Mesh& mesh, bool contentChanged) {
        if (!counts || !contentChanged) {
            return;
        }
        if (mesh.hasSkinning) {
            ++counts->changed_skin;
        } else if (mesh.isScatterGroup || mesh.isScatterProxy) {
            ++counts->changed_scatter;
        } else {
            ++counts->changed_other;
        }
    }

    static void record(Counts* counts, bool split, bool restore, unsigned side) {
        if (!counts) {
            return;
        }
        if (!split) {
            ++counts->full;
            return;
        }
        if (restore) {
            ++counts->restores;
        } else {
            ++counts->stores;
        }
        counts->copy_bytes += std::uint64_t(side) * side * sizeof(float);
    }
};

static_assert(!ShadowCascadePolicy::Work{25000, 5}.worthwhile(1024));
static_assert(ShadowCascadePolicy::Work{2000000, 4}.worthwhile(1024));
static_assert(ShadowCascadePolicy::Work{100000, 152}.worthwhile(1024));

static_assert([] {
    ShadowCascadePolicy::Ranges ranges{};
    if (!ranges.append(17) || !ranges.append(18) || !ranges.append(25) ||
        ranges.size != 2 || ranges.runs[0].count != 2 || ranges.runs[1].first != 25) {
        return false;
    }
    for (unsigned i = 0; i < 62; ++i) {
        if (!ranges.append(30 + 2 * i)) {
            return false;
        }
    }
    return ranges.kept == 65 && !ranges.append(200);
}(), "Fragmented batches must fall back without submitting partial draws");

static_assert([] {
    ShadowCascadePolicy::History tile{};
    return !ShadowCascadePolicy::admit(tile, 10, 0) &&
           !ShadowCascadePolicy::admit(tile, 11, 0) &&
            ShadowCascadePolicy::admit(tile, 11, 0) &&
            ShadowCascadePolicy::admit(tile, 12, 12) &&
           !ShadowCascadePolicy::admit(tile, 0, 0);
}(), "Changing projections must not stream new depth snapshots");

static_assert(ShadowCascadePolicy::interval(0, 0, 4) == 1 &&
              ShadowCascadePolicy::interval(2, 0, 4) == 1 &&
              ShadowCascadePolicy::interval(1, 1, 2) == 2 &&
              ShadowCascadePolicy::interval(2, 2, 2) == 4 &&
              ShadowCascadePolicy::interval(2, 2, 1) == 1 &&
              ShadowCascadePolicy::interval(2, 2, 8) == 16,
              "The nearest cascade must never be deferred");

static_assert(ShadowCascadePolicy::localInterval(5.0f, 2) == 1 &&
              ShadowCascadePolicy::localInterval(20.0f, 2) == 2 &&
              ShadowCascadePolicy::localInterval(90.0f, 2) == 4 &&
              ShadowCascadePolicy::localInterval(90.0f, 1) == 1,
              "Lamps next to the camera must follow every pose");

static_assert(!ShadowCascadePolicy::smallCaster(0.5f, 0.05f, 2.0f) &&
               ShadowCascadePolicy::smallCaster(0.5f, 0.4f, 2.0f) &&
              !ShadowCascadePolicy::smallCaster(0.5f, 0.4f, 0.0f) &&
              !ShadowCascadePolicy::smallCaster(0.0f, 0.4f, 2.0f),
              "Small-caster cull must keep unknown sizes and honour 0 = off");

static_assert([] {
    const float kept[3] = {0.0f, 0.0f, 0.0f};
    const float nearby[3] = {0.9f, -0.9f, 0.5f};
    const float beyond[3] = {1.1f, 0.0f, 0.0f};
    const float camIn[2] = {8.0f, 0.0f};
    const float camEdge[2] = {9.0f, 0.0f};
    return ShadowCascadePolicy::keepCenter(nearby, kept, camIn, 10.0f, 0.1f) &&
          !ShadowCascadePolicy::keepCenter(beyond, kept, camIn, 10.0f, 0.1f) &&
          !ShadowCascadePolicy::keepCenter(nearby, kept, camEdge, 10.0f, 0.1f) &&
          !ShadowCascadePolicy::keepCenter(nearby, kept, camIn, 10.0f, 0.0f);
}(), "A kept cascade center must stay near the desired one and keep the camera inside");

static_assert([] {
    ShadowCascadePolicy::History tile{};
    return !ShadowCascadePolicy::defer(tile, 4, 1, 42) &&
            ShadowCascadePolicy::defer(tile, 4, 2, 42) &&
            ShadowCascadePolicy::defer(tile, 4, 4, 42) &&
           !ShadowCascadePolicy::defer(tile, 4, 5, 42) &&
           !ShadowCascadePolicy::defer(tile, 4, 6, 43) &&
           !ShadowCascadePolicy::defer(tile, 1, 7, 43);
}(), "Cascade expiry and hard invalidation must use the last actual draw");

} // namespace Backend
