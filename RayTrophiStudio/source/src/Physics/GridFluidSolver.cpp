/*
* =========================================================================
* Project:       RayTrophi Studio
* Repository:    https://github.com/maxkemal/RayTrophi
* File:          GridFluidSolver.cpp
* Author:        Kemal Demirtas
* License:       MIT
* =========================================================================
*/
#include "GridFluidSolver.h"
#ifdef RT_NO_OPENVDB
#include "Utils/OpenVdbUnavailable.h"
#endif
#include "Fluid/GasSourceProvenance.h"
#include "GridAdvectionTrace.h"

#include "SimulationWorld.h" // SimulationForceFieldSnapshot, SimulationSystemKind
#include "CurlNoise.h"       // Physics::Noise::curlFBM_animated
#include "Fluid/GasSaturation.h"  // Tv <-> air temperature (CombustionAir)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

#if defined(OPENVDB_ENABLED) && !defined(RT_NO_OPENVDB)
#include <openvdb/openvdb.h>
#include <openvdb/tools/GridSampler.h>
#endif

namespace RayTrophiSim {
namespace GridFluid {
namespace {

using FluidSim::FluidGrid;

inline Vec3 upFromGravity(const Vec3& g) {
    const float len = std::sqrt(g.x * g.x + g.y * g.y + g.z * g.z);
    if (len < 1e-6f) {
        return Vec3(0.0f, 1.0f, 0.0f);
    }
    return Vec3(-g.x / len, -g.y / len, -g.z / len);
}

// World-space positions of the staggered MAC samples.
inline Vec3 faceXPos(const FluidGrid& g, int i, int j, int k) {
    return g.origin + Vec3(static_cast<float>(i) * g.voxel_size,
                           (static_cast<float>(j) + 0.5f) * g.voxel_size,
                           (static_cast<float>(k) + 0.5f) * g.voxel_size);
}
inline Vec3 faceYPos(const FluidGrid& g, int i, int j, int k) {
    return g.origin + Vec3((static_cast<float>(i) + 0.5f) * g.voxel_size,
                           static_cast<float>(j) * g.voxel_size,
                           (static_cast<float>(k) + 0.5f) * g.voxel_size);
}
inline Vec3 faceZPos(const FluidGrid& g, int i, int j, int k) {
    return g.origin + Vec3((static_cast<float>(i) + 0.5f) * g.voxel_size,
                           (static_cast<float>(j) + 0.5f) * g.voxel_size,
                           static_cast<float>(k) * g.voxel_size);
}

// Cell-centered velocity reconstructed from the surrounding MAC faces.
inline Vec3 cellVelocity(const FluidGrid& g, int i, int j, int k) {
    i = std::clamp(i, 0, g.nx - 1);
    j = std::clamp(j, 0, g.ny - 1);
    k = std::clamp(k, 0, g.nz - 1);
    const float u = 0.5f * (g.velXAt(i, j, k) + g.velXAt(i + 1, j, k));
    const float v = 0.5f * (g.velYAt(i, j, k) + g.velYAt(i, j + 1, k));
    const float w = 0.5f * (g.velZAt(i, j, k) + g.velZAt(i, j, k + 1));
    return Vec3(u, v, w);
}

// ─────────────────────────────────────────────────────────────────────────
// Advection (semi-Lagrangian + MacCormack)
// ─────────────────────────────────────────────────────────────────────────

// Cell fetch that honours the domain boundary mode.
//
// This is what makes an Open domain actually open for the SCALAR fields. A
// border-clamped fetch (zero-gradient) copies the edge cell back in, so smoke
// that reaches the wall can never leave and the domain reads as Closed no
// matter what the user picked. Open must instead pull in the background beyond
// the wall: 0 for density/fuel, ambient for temperature. Closed keeps the
// zero-gradient clamp and Periodic wraps.
float fetchCell(const FluidGrid& grid,
                const std::vector<float>& field,
                int i, int j, int k,
                Boundary boundary,
                float background) {
    if (boundary == Boundary::Periodic) {
        i = ((i % grid.nx) + grid.nx) % grid.nx;
        j = ((j % grid.ny) + grid.ny) % grid.ny;
        k = ((k % grid.nz) + grid.nz) % grid.nz;
        return field[grid.cellIndex(i, j, k)];
    }
    if (i < 0 || i >= grid.nx || j < 0 || j >= grid.ny || k < 0 || k >= grid.nz) {
        if (boundary == Boundary::Open) {
            return background;
        }
        i = std::clamp(i, 0, grid.nx - 1);
        j = std::clamp(j, 0, grid.ny - 1);
        k = std::clamp(k, 0, grid.nz - 1);
    }
    return field[grid.cellIndex(i, j, k)];
}

// Boundary-aware trilinear scalar sample at a world position.
float sampleScalarAt(const FluidGrid& grid,
                     const std::vector<float>& field,
                     const Vec3& world_pos,
                     Boundary boundary,
                     float background) {
    const Vec3 local = (world_pos - grid.origin) / grid.voxel_size - Vec3(0.5f, 0.5f, 0.5f);
    const int i0 = static_cast<int>(std::floor(local.x));
    const int j0 = static_cast<int>(std::floor(local.y));
    const int k0 = static_cast<int>(std::floor(local.z));
    const float tx = local.x - i0, ty = local.y - j0, tz = local.z - k0;

    auto at = [&](int di, int dj, int dk) {
        return fetchCell(grid, field, i0 + di, j0 + dj, k0 + dk, boundary, background);
    };
    const float c00 = at(0,0,0) + (at(1,0,0) - at(0,0,0)) * tx;
    const float c10 = at(0,1,0) + (at(1,1,0) - at(0,1,0)) * tx;
    const float c01 = at(0,0,1) + (at(1,0,1) - at(0,0,1)) * tx;
    const float c11 = at(0,1,1) + (at(1,1,1) - at(0,1,1)) * tx;
    const float c0 = c00 + (c10 - c00) * ty;
    const float c1 = c01 + (c11 - c01) * ty;
    return c0 + (c1 - c0) * tz;
}

// Min/max of the eight cell-centred samples the trilinear fetch at @p world_pos
// would blend. MacCormack's correction is only conditionally stable, so the
// corrected value must be clamped into this range; without the limiter the
// second-order term overshoots at sharp fronts and the overshoot compounds into
// a blow-up within a few dozen frames.
void cellStencilRange(const FluidGrid& grid,
                      const std::vector<float>& field,
                      const Vec3& world_pos,
                      Boundary boundary,
                      float background,
                      float& lo,
                      float& hi) {
    const Vec3 local = (world_pos - grid.origin) / grid.voxel_size - Vec3(0.5f, 0.5f, 0.5f);
    const int i0 = static_cast<int>(std::floor(local.x));
    const int j0 = static_cast<int>(std::floor(local.y));
    const int k0 = static_cast<int>(std::floor(local.z));

    lo = std::numeric_limits<float>::max();
    hi = -std::numeric_limits<float>::max();
    for (int dk = 0; dk <= 1; ++dk)
        for (int dj = 0; dj <= 1; ++dj)
            for (int di = 0; di <= 1; ++di) {
                const float v = fetchCell(grid, field, i0 + di, j0 + dj, k0 + dk,
                                          boundary, background);
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
}

// Extent / stride description of one staggered MAC face array.
// @p component selects the array: 0 = x, 1 = y, 2 = z.
struct FaceLayout {
    int max_i, max_j, max_k;   // inclusive index bounds
    int stride_j, stride_k;
};

FaceLayout faceLayout(const FluidGrid& grid, int component) {
    FaceLayout l{};
    l.max_i = (component == 0 ? grid.nx : grid.nx - 1);
    l.max_j = (component == 1 ? grid.ny : grid.ny - 1);
    l.max_k = (component == 2 ? grid.nz : grid.nz - 1);
    l.stride_j = (component == 0 ? grid.nx + 1 : grid.nx);
    l.stride_k = (component == 0 ? (grid.nx + 1) * grid.ny
                : component == 1 ? grid.nx * (grid.ny + 1)
                                 : grid.nx * grid.ny);
    return l;
}

// Trilinear fetch from a face array in its own index space (border-clamped).
float sampleFaceComponent(const std::vector<float>& faces,
                          int component,
                          const FluidGrid& grid,
                          float fi, float fj, float fk) {
    const FaceLayout l = faceLayout(grid, component);
    const int i0 = static_cast<int>(std::floor(fi));
    const int j0 = static_cast<int>(std::floor(fj));
    const int k0 = static_cast<int>(std::floor(fk));
    const float tx = fi - i0, ty = fj - j0, tz = fk - k0;

    auto at = [&](int i, int j, int k) -> float {
        i = std::clamp(i, 0, l.max_i);
        j = std::clamp(j, 0, l.max_j);
        k = std::clamp(k, 0, l.max_k);
        return faces[static_cast<std::size_t>(i) + j * l.stride_j + k * l.stride_k];
    };
    const float c00 = at(i0, j0, k0)     + (at(i0 + 1, j0, k0)     - at(i0, j0, k0))     * tx;
    const float c10 = at(i0, j0 + 1, k0) + (at(i0 + 1, j0 + 1, k0) - at(i0, j0 + 1, k0)) * tx;
    const float c01 = at(i0, j0, k0 + 1)     + (at(i0 + 1, j0, k0 + 1)     - at(i0, j0, k0 + 1))     * tx;
    const float c11 = at(i0, j0 + 1, k0 + 1) + (at(i0 + 1, j0 + 1, k0 + 1) - at(i0, j0 + 1, k0 + 1)) * tx;
    const float c0 = c00 + (c10 - c00) * ty;
    const float c1 = c01 + (c11 - c01) * ty;
    return c0 + (c1 - c0) * tz;
}

// Min/max of the eight face samples the trilinear fetch would blend.
void faceStencilRange(const FluidGrid& grid,
                      const std::vector<float>& faces,
                      int component,
                      float fi, float fj, float fk,
                      float& lo,
                      float& hi) {
    const FaceLayout l = faceLayout(grid, component);
    const int i0 = static_cast<int>(std::floor(fi));
    const int j0 = static_cast<int>(std::floor(fj));
    const int k0 = static_cast<int>(std::floor(fk));

    lo = std::numeric_limits<float>::max();
    hi = -std::numeric_limits<float>::max();
    for (int dk = 0; dk <= 1; ++dk)
        for (int dj = 0; dj <= 1; ++dj)
            for (int di = 0; di <= 1; ++di) {
                const int i = std::clamp(i0 + di, 0, l.max_i);
                const int j = std::clamp(j0 + dj, 0, l.max_j);
                const int k = std::clamp(k0 + dk, 0, l.max_k);
                const float v = faces[static_cast<std::size_t>(i) + j * l.stride_j + k * l.stride_k];
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
}

void advectVelocity(FluidGrid& grid, const SolverParams& params, float dt) {
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    const float inv_h = grid.voxel_size > 1e-6f ? 1.0f / grid.voxel_size : 1.0f;
    std::vector<float> nvx(grid.vel_x.size(), 0.0f);
    std::vector<float> nvy(grid.vel_y.size(), 0.0f);
    std::vector<float> nvz(grid.vel_z.size(), 0.0f);

    // Forward trace: v^ = A(v, +dt).
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                const Vec3 p = faceXPos(grid, i, j, k);
                const Vec3 back = p - grid.sampleVelocity(p) * dt;
                nvx[grid.velXIndex(i, j, k)] = grid.sampleVelocity(back).x;
            }
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const Vec3 p = faceYPos(grid, i, j, k);
                const Vec3 back = p - grid.sampleVelocity(p) * dt;
                nvy[grid.velYIndex(i, j, k)] = grid.sampleVelocity(back).y;
            }
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const Vec3 p = faceZPos(grid, i, j, k);
                const Vec3 back = p - grid.sampleVelocity(p) * dt;
                nvz[grid.velZIndex(i, j, k)] = grid.sampleVelocity(back).z;
            }

    if (params.advection == Advection::SemiLagrange) {
        grid.vel_x.swap(nvx);
        grid.vel_y.swap(nvy);
        grid.vel_z.swap(nvz);
        return;
    }

    // Backward trace of the forward result, then the MacCormack correction
    // v_new = v^ + (v - A(v^, -dt)) / 2, clamped to the forward source stencil.
    // The reverse pass advects with the ORIGINAL velocity field (grid.vel_*),
    // which is still intact because the forward result went to nvx/nvy/nvz.
    const std::vector<float>& ox = grid.vel_x;
    const std::vector<float>& oy = grid.vel_y;
    const std::vector<float>& oz = grid.vel_z;

    std::vector<float> cvx(nvx.size(), 0.0f);
    std::vector<float> cvy(nvy.size(), 0.0f);
    std::vector<float> cvz(nvz.size(), 0.0f);

    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                const std::size_t c = grid.velXIndex(i, j, k);
                const Vec3 p = faceXPos(grid, i, j, k);
                const Vec3 vel = grid.sampleVelocity(p);
                const Vec3 back = p - vel * dt;
                const Vec3 fwd_pos = p + vel * dt;
                const Vec3 lf = (fwd_pos - grid.origin) * inv_h;
                const float reverse = sampleFaceComponent(nvx, 0, grid, lf.x, lf.y - 0.5f, lf.z - 0.5f);
                float lo = 0.0f, hi = 0.0f;
                const Vec3 lb = (back - grid.origin) * inv_h;
                faceStencilRange(grid, ox, 0, lb.x, lb.y - 0.5f, lb.z - 0.5f, lo, hi);
                cvx[c] = std::clamp(nvx[c] + 0.5f * (ox[c] - reverse), lo, hi);
            }
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const std::size_t c = grid.velYIndex(i, j, k);
                const Vec3 p = faceYPos(grid, i, j, k);
                const Vec3 vel = grid.sampleVelocity(p);
                const Vec3 back = p - vel * dt;
                const Vec3 fwd_pos = p + vel * dt;
                const Vec3 lf = (fwd_pos - grid.origin) * inv_h;
                const float reverse = sampleFaceComponent(nvy, 1, grid, lf.x - 0.5f, lf.y, lf.z - 0.5f);
                float lo = 0.0f, hi = 0.0f;
                const Vec3 lb = (back - grid.origin) * inv_h;
                faceStencilRange(grid, oy, 1, lb.x - 0.5f, lb.y, lb.z - 0.5f, lo, hi);
                cvy[c] = std::clamp(nvy[c] + 0.5f * (oy[c] - reverse), lo, hi);
            }
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const std::size_t c = grid.velZIndex(i, j, k);
                const Vec3 p = faceZPos(grid, i, j, k);
                const Vec3 vel = grid.sampleVelocity(p);
                const Vec3 back = p - vel * dt;
                const Vec3 fwd_pos = p + vel * dt;
                const Vec3 lf = (fwd_pos - grid.origin) * inv_h;
                const float reverse = sampleFaceComponent(nvz, 2, grid, lf.x - 0.5f, lf.y - 0.5f, lf.z);
                float lo = 0.0f, hi = 0.0f;
                const Vec3 lb = (back - grid.origin) * inv_h;
                faceStencilRange(grid, oz, 2, lb.x - 0.5f, lb.y - 0.5f, lb.z, lo, hi);
                cvz[c] = std::clamp(nvz[c] + 0.5f * (oz[c] - reverse), lo, hi);
            }

    grid.vel_x.swap(cvx);
    grid.vel_y.swap(cvy);
    grid.vel_z.swap(cvz);
}

// @p background is what lies beyond an OPEN wall for this field: 0 for
// density/fuel, ambient for temperature. Ignored for Closed / Periodic.
void advectScalar(FluidGrid& grid,
                  const SolverParams& params,
                  std::vector<float>& field,
                  float background,
                  float dt,
                  int min_i,
                  int min_j,
                  int min_k,
                  int max_i,
                  int max_j,
                  int max_k) {
    if (field.empty()) {
        return;
    }
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    const Boundary boundary = params.boundary;

    // Forward trace: phi^ = A(phi, +dt).
    const auto trace = [&](const Vec3& p, float signedDt) {
        return traceScalarMidpoint(p, signedDt,
            [&](const Vec3& sample) { return grid.sampleVelocity(sample); });
    };
    static thread_local std::vector<float> forward;
    forward.assign(field.size(), 0.0f);
    for (int k = min_k; k <= max_k; ++k)
        for (int j = min_j; j <= max_j; ++j)
            for (int i = min_i; i <= max_i; ++i) {
                const Vec3 p = grid.gridToWorld(i, j, k);
                const Vec3 back = trace(p, dt);
                forward[grid.cellIndex(i, j, k)] =
                    sampleScalarAt(grid, field, back, boundary, background);
            }

    if (params.advection == Advection::SemiLagrange) {
        field.swap(forward);
        return;
    }

    // Reverse trace of the forward result + limited correction. The reverse
    // sample uses the ORIGINAL velocity field, which the scalar pass never
    // touches, so no extra velocity copy is needed.
    static thread_local std::vector<float> next;
    next.assign(field.size(), 0.0f);
    for (int k = min_k; k <= max_k; ++k)
        for (int j = min_j; j <= max_j; ++j)
            for (int i = min_i; i <= max_i; ++i) {
                const std::size_t c = grid.cellIndex(i, j, k);
                const Vec3 p = grid.gridToWorld(i, j, k);
                const Vec3 back = trace(p, dt);
                const Vec3 ahead = trace(p, -dt);
                const float reverse =
                    sampleScalarAt(grid, forward, ahead, boundary, background);
                float lo = 0.0f, hi = 0.0f;
                cellStencilRange(grid, field, back, boundary, background, lo, hi);
                next[c] = std::clamp(forward[c] + 0.5f * (field[c] - reverse), lo, hi);
            }
    field.swap(next);
}

// ─────────────────────────────────────────────────────────────────────────
// Forces
// ─────────────────────────────────────────────────────────────────────────
void addToFaces(FluidGrid& grid, int i, int j, int k, const Vec3& f) {
    grid.velXAt(i, j, k)     += f.x * 0.5f;
    grid.velXAt(i + 1, j, k) += f.x * 0.5f;
    grid.velYAt(i, j, k)     += f.y * 0.5f;
    grid.velYAt(i, j + 1, k) += f.y * 0.5f;
    grid.velZAt(i, j, k)     += f.z * 0.5f;
    grid.velZAt(i, j, k + 1) += f.z * 0.5f;
}

// Density at which a cell counts as fully "smoke" rather than open air, in the
// absolute units of the density channel. Matches the default threshold
// gas.measure_plume uses to decide what is plume, so the solver and the
// measurement agree on where the cloud is.
inline constexpr float kStratificationPresenceDensity = 0.01f;

// Buoyant anomaly of one cell against a possibly stratified environment.
//
// ★ `ambient_stratification` is a POTENTIAL-temperature gradient, not the
// meteorological lapse rate, and it is POSITIVE for a stable atmosphere — the
// opposite sign to the "air gets colder as you climb" intuition. The reason is
// that this solver has no adiabatic cooling: a rising parcel carries its
// temperature unchanged. That is exactly what a parcel does in potential-
// temperature coordinates, where a stably stratified environment's value RISES
// with height. Writing it as a lapse rate would have made the plume accelerate
// upward forever instead of stopping.
//
// The height is measured from the DOMAIN FLOOR, not from world zero, so moving
// a domain moves its atmosphere with it. That keeps the neutral-buoyancy height
// a property the author sets (h* = anomaly / stratification) rather than a
// consequence of where the box happens to sit.
//
// ***** THE ENVIRONMENT TERM IS GATED ON SMOKE PRESENCE, NOT CLAMPED.
//
// This used to end in `std::max(excess - env, -std::abs(excess))`. The clamp
// existed for a real reason: without it, still empty air (excess == 0) picks
// up a downward force that grows with height, a domain-wide phantom downdraft
// that reads as "the smoke settles nicely" and never gets reported as a bug.
//
// But bounding the RESULT by the parcel's own anomaly inverts the ordering it
// was meant to protect. MEASURED 2026-09-21 on the nuclear scene, cap centre
// at 17.0 m with stratification 0.25, so env = 4.25:
//
//     excess = 1.20 (warm)  ->  max(-3.05, -1.20) = -1.20  ->  force -3.1
//     excess = 0.00 (cold)  ->  max(-4.25,  0.00) =  0.00  ->  force  0.0
//
// Warm gas sank and cold gas hovered, and the warmer the parcel the harder it
// was pushed down, up to the clamp. The heat still left in the cap was the
// very thing dragging it to the ground - exactly backwards, and precisely what
// "it still looks hot, why is it collapsing?" was seeing.
//
// The honest fix is to remove the reason the clamp was needed. Empty air is
// not a cold parcel, it is NOT A PARCEL: the solver could not tell the two
// apart because it only looked at temperature, and temperature is 0 for both.
// Density can tell them apart. Gating `env` on smoke presence makes an empty
// cell contribute nothing BY CONSTRUCTION, so the restoring term can be the
// true (excess - env) with no bound, and the ordering is restored:
//
//     excess = 1.20 (warm)  ->  -3.05
//     excess = 0.00 (cold)  ->  -4.25   <- now sinks HARDER than the warm gas
//
// ! This makes a cooled cloud descend FASTER than before, not slower. That is
// correct physics for a dissipating temperature field - a parcel that has
// radiated its heat away really is colder than the environment it climbed into
// - and it means buoyancy_heat and ambient_stratification both have to be
// re-tuned against the corrected term. The old numbers were fitted to a bound
// that no longer exists.
//
// ! With no density channel there is no way to distinguish smoke from air, so
// stratification is switched OFF rather than guessed at. Deliberate: a silent
// phantom downdraft is worse than a documented missing feature.
inline float buoyantAnomaly(const SolverParams& params,
                            float temp,
                            float density,
                            float height_above_floor) {
    const float excess = temp - params.ambient_temperature;
    if (params.ambient_stratification == 0.0f) return excess;
    // Ramped rather than a hard test, so a cell drifting across the threshold
    // does not gain the whole restoring force in a single step.
    const float presence =
        std::clamp(density / kStratificationPresenceDensity, 0.0f, 1.0f);
    if (presence <= 0.0f) return excess;
    const float env = params.ambient_stratification *
                      std::max(height_above_floor, 0.0f) * presence;
    // ***** THE ENVIRONMENT CAN CANCEL BUOYANCY, IT CANNOT REVERSE IT.
    //
    // Two earlier shapes of this line were measured and both collapse the cap:
    //
    //   max(excess - env, -|excess|)   the original clamp. Warm gas sank and
    //       cold gas hovered - the ordering was inverted, so the heat left in
    //       the cap was the thing dragging it down.
    //
    //   excess - env                   unbounded. The cloud DOES reach neutral
    //       buoyancy (measured: parked at 30 m on f130, anomaly -0.02) and then
    //       its temperature carries on past the equilibrium, so the anomaly
    //       settles at -strat*h and never comes back. Equilibrium was a moment
    //       the cloud passed through, not a state it could hold. Relaxing the
    //       temperature toward the environment profile instead was tried next
    //       and does hold the total heat - but an EXPANDING cloud keeps filling
    //       fresh cells at T=0 whose target is strat*h, so the growing edge
    //       manufactures its own downward force faster than the relaxation can
    //       charge it. Measured at strat 0.05: cells 1.39M -> 1.96M while the
    //       mean sat 0.70 below target, and the cap still sank.
    //
    // One-sided is the shape that matches what the dial is FOR. The preset note
    // says it plainly: it exists to give the plume "a ceiling of its own" so the
    // cap is not shaped by the domain lid. A ceiling stops a rise; it does not
    // push down. Above h* the parcel simply stops being lifted and stays where
    // it stopped, which is what a stabilising cap does.
    //
    // * And nothing is lost, because the downward force for cold heavy smoke
    // ALREADY EXISTS as its own correctly-signed term: buoyancy_density * d in
    // addBuoyancy(). Letting stratification push down too was duplicating a
    // force that was already there, with the wrong sign convention attached.
    //
    // * Written as a bound on `env` rather than on the result so it stays
    // continuous with the unstratified case: for excess <= 0 the environment
    // contributes exactly nothing and the anomaly is `excess`, bit-identical to
    // the `ambient_stratification == 0` early-out above. Every preset other
    // than the nuclear one leaves this at 0, so they must not see a step here.
    return excess - std::min(env, std::max(excess, 0.0f));
}

// ── Surface dust lofting (wind erosion / saltation threshold) ───────────────
//
// ★★★ THIS REPLACES A FLOW SOURCE THAT FAKED IT. A blast's ground skirt is not
// a dust emitter someone placed at the origin: the shock sweeps outward, its
// wind scours whatever surface it crosses, and the dust ring EXPANDS with the
// front. Authored as a source, the ring has a radius the author typed; here it
// has a radius the blast earned, it follows terrain, and it appears wherever
// any fast wind touches a surface - a landing thruster, a car, a door blown in.
//
// The model is the standard threshold one: a surface releases material only
// once the wind over it exceeds a threshold, and then in proportion to the
// EXCESS. Below the threshold nothing moves at all, which is why still air over
// dust is still air and not a permanent haze.
//
// ★ The velocity read is HORIZONTAL only. Dust is lifted by the shear of wind
// blowing ACROSS a surface, not by the flow into or out of it. Including the
// normal component would make every rising plume manufacture dust out of its
// own updraft - a feedback loop that looks like "lots of nice dust" until you
// notice it never stops.
//
// ★ Surfaces are the domain's bottom layer plus any cell resting on a solid.
// The solid scan is skipped entirely when the domain holds no colliders, so the
// common case costs O(nx*nz), not O(cells) - this stage is a SURFACE pass and
// deliberately has no GPU counterpart: uploading and reading back the MAC field
// would cost more than the sweep it saves.
//
// ★★★ THE SURFACE HAS A FINITE RESERVOIR, and that is what makes the skirt a
// travelling RING rather than a carpet. A shock scours the ground it crosses
// and moves on; with an unlimited supply every cell that ever saw the threshold
// wind keeps producing behind the front and the ring fills itself in. Measured
// 2026-09-20: a uniform sheet at 0.07 m growing 4 -> 10 m, and a stem as thick
// as the cap. `surface_dust_supply` = 0 restores the old unlimited behaviour.
void addSurfaceDust(FluidGrid& grid, const SolverParams& params, float dt) {
    if (!params.surface_dust_enabled) return;
    if (!params.channel_density) return;
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    const std::size_t cells =
        static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);
    if (cells == 0u || grid.density.size() != cells) return;

    const bool has_solid = (grid.solid.size() == cells);
    // ***** has_solid DOES NOT MEAN "THERE IS A SOLID".
    //
    // grid.solid is allocated for every domain by FluidGrid::resize, so the
    // size check below is true even when nothing has ever been voxelised. The
    // "tops of solids" pass at the bottom of this function therefore walked all
    // nx*ny*nz cells every step to prove there were none - most of this
    // function's 3.2 ms, spent on a domain with no colliders at all.
    //
    // The compact list is the thing that actually answers the question: valid
    // and empty means "the voxeliser ran and found nothing".
    const bool any_solid =
        has_solid && !(grid.solid_cells_valid && grid.solid_cells.empty());
    const bool has_temp = (params.channel_temperature && grid.temperature.size() == cells);
    const float threshold = std::max(0.0f, params.surface_dust_threshold);
    const float emission = std::max(0.0f, params.surface_dust_emission);
    const float ceiling = std::max(0.0f, params.surface_dust_max_density);
    const float supply = std::max(0.0f, params.surface_dust_supply);
    if (emission <= 0.0f) return;

    // Lazily size the reservoir to the ground footprint. Full means untouched.
    const std::size_t columns = static_cast<std::size_t>(nx) * static_cast<std::size_t>(nz);
    if (supply > 0.0f && grid.surface_dust_supply.size() != columns) {
        grid.surface_dust_supply.assign(columns, 1.0f);
    }

    // Cell-centred horizontal speed from the two MAC face pairs.
    auto horizontalSpeed = [&](int i, int j, int k) {
        const float ux = 0.5f * (grid.velXAt(i, j, k) + grid.velXAt(i + 1, j, k));
        const float uz = 0.5f * (grid.velZAt(i, j, k) + grid.velZAt(i, j, k + 1));
        return std::sqrt(ux * ux + uz * uz);
    };

    auto loft = [&](int i, int j, int k) {
        const float speed = horizontalSpeed(i, j, k);
        if (speed <= threshold) return;
        const std::size_t c = grid.cellIndex(i, j, k);
        if (has_solid && grid.solid[c] != 0u) return;   // inside the obstacle
        float added = emission * (speed - threshold) * dt;
        if (added <= 0.0f) return;
        if (supply > 0.0f) {
            const std::size_t col =
                static_cast<std::size_t>(i) + static_cast<std::size_t>(k) *
                                              static_cast<std::size_t>(nx);
            float& remaining = grid.surface_dust_supply[col];
            // ★ Take what is left, not what the wind asked for. A strong enough
            // gust strips the column in one step and that column is finished;
            // clamping the RATE instead would leave every column producing
            // forever at a lower level, which is the carpet again in slow motion.
            const float available = remaining * supply;
            if (available <= 0.0f) return;
            added = std::min(added, available);
            remaining = std::max(0.0f, remaining - added / supply);
        }
        float& d = grid.density[c];
        d = (ceiling > 0.0f) ? std::min(d + added, ceiling) : (d + added);
        // ★ Dust is COLD, and saying so matters. Lofted ground is what makes the
        // skirt read as separate from the cap; give it heat and it rises with
        // the fireball and the two merge into one shapeless cloud.
        if (has_temp) {
            grid.temperature[c] +=
                (params.surface_dust_temperature - grid.temperature[c]) *
                std::min(1.0f, added);
        }
    };

    // Floor layer.
    if (ny > 0) {
        for (int k = 0; k < nz; ++k)
            for (int i = 0; i < nx; ++i) loft(i, 0, k);
    }
    // Tops of solids. Skipped entirely when the domain has no colliders.
    if (any_solid) {
        const std::size_t stride_y = static_cast<std::size_t>(nx);
        for (int k = 0; k < nz; ++k)
            for (int j = 1; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const std::size_t c = grid.cellIndex(i, j, k);
                    if (grid.solid[c] != 0u) continue;
                    if (grid.solid[c - stride_y] == 0u) continue;  // nothing under it
                    loft(i, j, k);
                }
    }
}

void addBuoyancy(FluidGrid& grid, const SolverParams& params, float dt) {
    const Vec3 up = upFromGravity(params.gravity);
    const bool has_density = params.channel_density;
    const bool has_temp = params.channel_temperature;
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j) {
            // Cell centre height above the domain floor; matches the GPU kernel,
            // which derives the same quantity from its MAC face index.
            const float height = (static_cast<float>(j) + 0.5f) * grid.voxel_size;
            for (int i = 0; i < nx; ++i) {
                const std::size_t c = grid.cellIndex(i, j, k);
                const float dens = has_density ? grid.density[c] : 0.0f;
                const float temp = has_temp ? grid.temperature[c] : 0.0f;
                const float b = (params.buoyancy_heat *
                                     buoyantAnomaly(params, temp, dens, height) +
                                 params.buoyancy_density * dens) * dt;
                if (b != 0.0f) {
                    addToFaces(grid, i, j, k, up * b);
                }
            }
        }
}

void addForceFields(FluidGrid& grid,
                    float dt,
                    const SimulationForceFieldSnapshot* forces,
                    float time) {
    if (!forces || forces->empty()) {
        return;
    }
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const Vec3 wp = grid.gridToWorld(i, j, k);
                const Vec3 vel = cellVelocity(grid, i, j, k);
                const Vec3 accel = forces->evaluateAt(wp, time, vel, SimulationSystemKind::Gas);
                addToFaces(grid, i, j, k, accel * dt);
            }
}

void vorticityConfinement(FluidGrid& grid, const SolverParams& params, float dt) {
    if (params.vorticity <= 0.0f || grid.nx < 3 || grid.ny < 3 || grid.nz < 3) {
        return;
    }
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    const float h = grid.voxel_size;
    const float inv2h = h > 1e-6f ? 1.0f / (2.0f * h) : 0.0f;
    const std::size_t cells = grid.getCellCount();

    std::vector<Vec3> omega(cells, Vec3(0.0f));
    std::vector<float> mag(cells, 0.0f);

    for (int k = 1; k < nz - 1; ++k)
        for (int j = 1; j < ny - 1; ++j)
            for (int i = 1; i < nx - 1; ++i) {
                const std::size_t c = grid.cellIndex(i, j, k);
                if (grid.solid.size() == cells && grid.solid[c] != 0u) {
                    continue;
                }
                const Vec3 vxp = cellVelocity(grid, i + 1, j, k);
                const Vec3 vxm = cellVelocity(grid, i - 1, j, k);
                const Vec3 vyp = cellVelocity(grid, i, j + 1, k);
                const Vec3 vym = cellVelocity(grid, i, j - 1, k);
                const Vec3 vzp = cellVelocity(grid, i, j, k + 1);
                const Vec3 vzm = cellVelocity(grid, i, j, k - 1);

                const float wx = (vyp.z - vym.z) * inv2h - (vzp.y - vzm.y) * inv2h;
                const float wy = (vzp.x - vzm.x) * inv2h - (vxp.z - vxm.z) * inv2h;
                const float wz = (vxp.y - vxm.y) * inv2h - (vyp.x - vym.x) * inv2h;
                omega[c] = Vec3(wx, wy, wz);
                mag[c] = std::sqrt(wx * wx + wy * wy + wz * wz);
            }

    const float eps = params.vorticity * h;
    for (int k = 1; k < nz - 1; ++k)
        for (int j = 1; j < ny - 1; ++j)
            for (int i = 1; i < nx - 1; ++i) {
                const std::size_t c = grid.cellIndex(i, j, k);
                if (grid.solid.size() == cells && grid.solid[c] != 0u) {
                    continue;
                }
                // Vorticity confinement is an artificial detail-restoration
                // force, not physical wall momentum. Fade it by the six MAC-face
                // open fractions so a moving collider cannot pump confinement
                // energy inside/against its solid band; the open wake remains
                // fully detailed one cell away.
                float open_fraction = 1.0f;
                if (grid.u_weight.size() == grid.vel_x.size() &&
                    grid.v_weight.size() == grid.vel_y.size() &&
                    grid.w_weight.size() == grid.vel_z.size()) {
                    const float inv255 = 1.0f / 255.0f;
                    open_fraction = (
                        grid.u_weight[grid.velXIndex(i, j, k)] +
                        grid.u_weight[grid.velXIndex(i + 1, j, k)] +
                        grid.v_weight[grid.velYIndex(i, j, k)] +
                        grid.v_weight[grid.velYIndex(i, j + 1, k)] +
                        grid.w_weight[grid.velZIndex(i, j, k)] +
                        grid.w_weight[grid.velZIndex(i, j, k + 1)]) *
                        (inv255 / 6.0f);
                    open_fraction = std::clamp(open_fraction, 0.0f, 1.0f);
                }
                const float gx = (mag[grid.cellIndex(i + 1, j, k)] - mag[grid.cellIndex(i - 1, j, k)]) * inv2h;
                const float gy = (mag[grid.cellIndex(i, j + 1, k)] - mag[grid.cellIndex(i, j - 1, k)]) * inv2h;
                const float gz = (mag[grid.cellIndex(i, j, k + 1)] - mag[grid.cellIndex(i, j, k - 1)]) * inv2h;
                const float glen = std::sqrt(gx * gx + gy * gy + gz * gz) + 1e-12f;
                const float nx_ = gx / glen, ny_ = gy / glen, nz_ = gz / glen;

                const Vec3 w = omega[c];
                // force = eps * (N x omega)
                const Vec3 force(
                    eps * (ny_ * w.z - nz_ * w.y),
                    eps * (nz_ * w.x - nx_ * w.z),
                    eps * (nx_ * w.y - ny_ * w.x));
                addToFaces(grid, i, j, k, force * (dt * open_fraction * open_fraction));
            }
}

// Divergence-free curl-noise turbulence. Adds animated FBM swirl modulated by
// local activity (density / heat / density-edge) so still air stays still.
// Ported from the legacy GasSimulator; uses the same Physics::Noise field but
// reads parameters from SolverParams and deposits onto MAC faces.
void curlNoiseTurbulence(FluidGrid& grid, const SolverParams& params, float dt, float time_seconds) {
    if (params.turbulence_strength < 1e-3f || grid.nx < 3 || grid.ny < 3 || grid.nz < 3) {
        return;
    }
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    const float h = grid.voxel_size;
    const float inv2h = h > 1e-6f ? 1.0f / (2.0f * h) : 0.0f;
    const float strength = params.turbulence_strength;
    const float freq = params.turbulence_scale;
    const int octaves = std::clamp(params.turbulence_octaves, 1, 8);
    const float lacunarity = params.turbulence_lacunarity;
    const float persistence = params.turbulence_persistence;
    const float anim_speed = params.turbulence_speed;
    const int seed = params.turbulence_seed;
    const bool has_density = params.channel_density && !grid.density.empty();
    const bool has_temp = params.channel_temperature && !grid.temperature.empty();
    const float heat_range = std::max(params.ignition_temperature - params.ambient_temperature, 1.0f);
    std::vector<Vec3> cell_force(grid.getCellCount(), Vec3(0.0f));

#if defined(_MSC_VER) && !defined(__clang__)
    #pragma omp parallel for
#else
    #pragma omp parallel for collapse(2)
#endif
    for (int k = 1; k < nz - 1; ++k) {
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                const std::size_t c = grid.cellIndex(i, j, k);
                const float density = has_density ? grid.density[c] : 0.0f;
                const float temperature = has_temp ? grid.temperature[c] : 0.0f;
                const float heat_norm = std::clamp((temperature - params.ambient_temperature) / heat_range, 0.0f, 3.0f);
                const float flame_norm = std::clamp(grid.interaction[c] * 0.05f, 0.0f, 2.0f);

                float edge_norm = 0.0f;
                if (has_density) {
                    const float gx = (grid.densityAt(i + 1, j, k) - grid.densityAt(i - 1, j, k)) * inv2h;
                    const float gy = (grid.densityAt(i, j + 1, k) - grid.densityAt(i, j - 1, k)) * inv2h;
                    const float gz = (grid.densityAt(i, j, k + 1) - grid.densityAt(i, j, k - 1)) * inv2h;
                    edge_norm = std::clamp(std::sqrt(gx * gx + gy * gy + gz * gz) * 0.08f, 0.0f, 2.0f);
                }
                const float activity = std::max({ density, heat_norm * 0.35f, flame_norm * 0.5f, edge_norm * 0.25f });
                if (activity < 0.01f) {
                    continue;
                }

                // Push more breakup into hot cores and density edges, not just bulk smoke.
                const float local_strength = strength * std::clamp(
                    0.18f + 0.45f * std::sqrt(std::max(density, 0.0f)) +
                    0.40f * std::min(heat_norm, 1.5f) +
                    0.30f * std::min(flame_norm, 1.5f) +
                    0.35f * std::min(edge_norm, 1.0f),
                    0.0f, 2.5f);

                const Vec3 wp = grid.gridToWorld(i, j, k);
                const Vec3 curl = Physics::Noise::curlFBM_animated(
                    wp, time_seconds, octaves, freq, lacunarity, persistence, anim_speed, seed);

                cell_force[c] = curl * (local_strength * dt);
            }
        }
    }

    // Gather cell-centred turbulence onto MAC faces. The former parallel
    // addToFaces call let adjacent cells race on the same face, creating a
    // nondeterministic velocity bias that grew during long fire simulations.
#if defined(_MSC_VER) && !defined(__clang__)
    #pragma omp parallel for schedule(static)
#else
    #pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float delta = 0.0f;
                if (i > 0) delta +=
                    0.5f * cell_force[grid.cellIndex(i - 1, j, k)].x;
                if (i < nx) delta +=
                    0.5f * cell_force[grid.cellIndex(i, j, k)].x;
                grid.velXAt(i, j, k) += delta;
            }
#if defined(_MSC_VER) && !defined(__clang__)
    #pragma omp parallel for schedule(static)
#else
    #pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i < nx; ++i) {
                float delta = 0.0f;
                if (j > 0) delta +=
                    0.5f * cell_force[grid.cellIndex(i, j - 1, k)].y;
                if (j < ny) delta +=
                    0.5f * cell_force[grid.cellIndex(i, j, k)].y;
                grid.velYAt(i, j, k) += delta;
            }
#if defined(_MSC_VER) && !defined(__clang__)
    #pragma omp parallel for schedule(static)
#else
    #pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                float delta = 0.0f;
                if (k > 0) delta +=
                    0.5f * cell_force[grid.cellIndex(i, j, k - 1)].z;
                if (k < nz) delta +=
                    0.5f * cell_force[grid.cellIndex(i, j, k)].z;
                grid.velZAt(i, j, k) += delta;
            }
}

// ─────────────────────────────────────────────────────────────────────────
// Dissipation / clamping
// ─────────────────────────────────────────────────────────────────────────
void dissipate(std::vector<float>& field, float rate, float dt) {
    if (rate <= 0.0f || field.empty()) {
        return;
    }
    const float factor = std::exp(-rate * dt);
    for (float& v : field) {
        v *= factor;
    }
}

void clampVelocity(FluidGrid& grid, float max_velocity) {
    const float m = std::max(0.0f, max_velocity);
    auto sanitize = [m](std::vector<float>& values) {
        for (float& v : values) {
            if (!std::isfinite(v)) v = 0.0f;
            else if (m > 0.0f) v = std::clamp(v, -m, m);
        }
    };
    sanitize(grid.vel_x);
    sanitize(grid.vel_y);
    sanitize(grid.vel_z);
}

// ─────────────────────────────────────────────────────────────────────────
// Combustion (opt-in fire). Bounded one-way burn; no neighbor-flame spread —
// fire moves only because advection transports hot temperature into fuel.
// ─────────────────────────────────────────────────────────────────────────
void processCombustion(FluidGrid& grid, const SolverParams& params, float dt) {
    burnFuel(grid, params, dt);
}

// ─────────────────────────────────────────────────────────────────────────
// Boundary conditions
// ─────────────────────────────────────────────────────────────────────────
void setWallBcs(FluidGrid& grid, Boundary boundary) {
    if (boundary != Boundary::Closed) {
        return; // Open allows outflow; Periodic handled in the pressure solve.
    }
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j) {
            grid.velXAt(0, j, k) = 0.0f;
            grid.velXAt(nx, j, k) = 0.0f;
        }
    for (int k = 0; k < nz; ++k)
        for (int i = 0; i < nx; ++i) {
            grid.velYAt(i, 0, k) = 0.0f;
            grid.velYAt(i, ny, k) = 0.0f;
        }
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            grid.velZAt(i, j, 0) = 0.0f;
            grid.velZAt(i, j, nz) = 0.0f;
        }
}

// ─────────────────────────────────────────────────────────────────────────
// Solid (collider) coupling
// ─────────────────────────────────────────────────────────────────────────
// grid.solid[] is stamped by the collider voxelizer before the step. These two
// helpers make the gas solver honour those solids the same way the APIC liquid
// path does: MAC faces touching a solid cell carry the solid's velocity (no
// penetration; a MOVING collider hands its momentum to the gas), and scalar
// content inside solids is wiped so smoke never accumulates inside a collider.
// All guarded so a domain with no colliders (grid.solid all-zero) pays nothing
// beyond a single empty-check.
inline bool gridHasSolid(const FluidGrid& grid) {
    return grid.solid.size() == static_cast<std::size_t>(grid.getCellCount());
}

void enforceSolidBoundaries(FluidGrid& grid) {
    if (!gridHasSolid(grid)) return;
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    const bool has_vel = grid.solid_vel.size() == grid.solid.size();
    auto solidVel = [&](int i, int j, int k) -> Vec3 {
        return has_vel ? grid.solid_vel[grid.cellIndex(i, j, k)] : Vec3(0.0f, 0.0f, 0.0f);
    };

    // ── Sparse path: walk the collider's cells, not the domain ───────────────
    // Only faces adjacent to a solid cell are written, and a collider covers a
    // percent or two of a domain — so the dense triple sweep below spent >98% of
    // its time proving "not solid". The voxelizer hands us the compact cell list;
    // when it is present this loop touches the same faces and writes the same
    // values, because the per-face formula is symmetric in the two adjacent cells
    // (a solid|solid face gets the same average whichever side visits it).
    if (grid.solid_cells_valid) {
        if (grid.solid_cells.empty()) return;
        const std::size_t stride_y = static_cast<std::size_t>(nx);
        const std::size_t stride_z = static_cast<std::size_t>(nx) * ny;
        const uint8_t* solid = grid.solid.data();
        for (uint32_t cell : grid.solid_cells) {
            const std::size_t c = cell;
            const int i = static_cast<int>(c % stride_y);
            const int j = static_cast<int>((c / stride_y) % ny);
            const int k = static_cast<int>(c / stride_z);
            const Vec3 sv = has_vel ? grid.solid_vel[c] : Vec3(0.0f, 0.0f, 0.0f);
            // X faces i and i+1.
            {
                const bool nL = (i > 0) && solid[c - 1] != 0u;
                grid.velXAt(i, j, k) =
                    nL ? 0.5f * (solidVel(i - 1, j, k).x + sv.x) : sv.x;
                const bool nR = (i + 1 < nx) && solid[c + 1] != 0u;
                grid.velXAt(i + 1, j, k) =
                    nR ? 0.5f * (sv.x + solidVel(i + 1, j, k).x) : sv.x;
            }
            // Y faces j and j+1.
            {
                const bool nD = (j > 0) && solid[c - stride_y] != 0u;
                grid.velYAt(i, j, k) =
                    nD ? 0.5f * (solidVel(i, j - 1, k).y + sv.y) : sv.y;
                const bool nU = (j + 1 < ny) && solid[c + stride_y] != 0u;
                grid.velYAt(i, j + 1, k) =
                    nU ? 0.5f * (sv.y + solidVel(i, j + 1, k).y) : sv.y;
            }
            // Z faces k and k+1.
            {
                const bool nB = (k > 0) && solid[c - stride_z] != 0u;
                grid.velZAt(i, j, k) =
                    nB ? 0.5f * (solidVel(i, j, k - 1).z + sv.z) : sv.z;
                const bool nF = (k + 1 < nz) && solid[c + stride_z] != 0u;
                grid.velZAt(i, j, k + 1) =
                    nF ? 0.5f * (sv.z + solidVel(i, j, k + 1).z) : sv.z;
            }
        }
        return;
    }

    // Dense fallback: the reference sweep, for a grid whose solid mask did not
    // come from the voxelizer (deserialized snapshot, hand-built test grid).
    // X faces: face (i,j,k) borders cells (i-1) and (i).
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                const bool sL = (i > 0)  && grid.isSolid(i - 1, j, k);
                const bool sR = (i < nx) && grid.isSolid(i, j, k);
                if (!sL && !sR) continue;
                float v = 0.0f;
                if (sL && sR)      v = 0.5f * (solidVel(i - 1, j, k).x + solidVel(i, j, k).x);
                else if (sL)       v = solidVel(i - 1, j, k).x;
                else               v = solidVel(i, j, k).x;
                grid.velXAt(i, j, k) = v;
            }
    // Y faces.
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const bool sL = (j > 0)  && grid.isSolid(i, j - 1, k);
                const bool sR = (j < ny) && grid.isSolid(i, j, k);
                if (!sL && !sR) continue;
                float v = 0.0f;
                if (sL && sR)      v = 0.5f * (solidVel(i, j - 1, k).y + solidVel(i, j, k).y);
                else if (sL)       v = solidVel(i, j - 1, k).y;
                else               v = solidVel(i, j, k).y;
                grid.velYAt(i, j, k) = v;
            }
    // Z faces.
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const bool sL = (k > 0)  && grid.isSolid(i, j, k - 1);
                const bool sR = (k < nz) && grid.isSolid(i, j, k);
                if (!sL && !sR) continue;
                float v = 0.0f;
                if (sL && sR)      v = 0.5f * (solidVel(i, j, k - 1).z + solidVel(i, j, k).z);
                else if (sL)       v = solidVel(i, j, k - 1).z;
                else               v = solidVel(i, j, k).z;
                grid.velZAt(i, j, k) = v;
            }
}

void clearSolidScalars(FluidGrid& grid, const SolverParams& params) {
    if (!gridHasSolid(grid)) return;
    const std::size_t cells = static_cast<std::size_t>(grid.getCellCount());
    const bool clr_d = params.channel_density     && grid.density.size()     == cells;
    const bool clr_t = params.channel_temperature && grid.temperature.size() == cells;
    const bool clr_f = params.channel_fuel        && grid.fuel.size()        == cells;
    if (!clr_d && !clr_t && !clr_f) return;
    if (grid.solid_cells_valid) {
        for (uint32_t cell : grid.solid_cells) {
            const std::size_t c = cell;
            if (clr_d) grid.density[c]     = 0.0f;
            if (clr_t) grid.temperature[c] = 0.0f;
            if (clr_f) grid.fuel[c]        = 0.0f;
        }
        return;
    }
    for (std::size_t c = 0; c < cells; ++c) {
        if (!grid.solid[c]) continue;
        if (clr_d) grid.density[c]     = 0.0f;
        if (clr_t) grid.temperature[c] = 0.0f;
        if (clr_f) grid.fuel[c]        = 0.0f;
    }
}

// ─────────────────────────────────────────────────────────────────────────
// Pressure projection (make velocity divergence-free)
// ─────────────────────────────────────────────────────────────────────────
void project(FluidGrid& grid, const SolverParams& params, float dt) {
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    const float h = grid.voxel_size > 1e-6f ? grid.voxel_size : 1.0f;
    const float inv_h = 1.0f / h;

    std::vector<float>& div = grid.divergence;
    std::vector<float>& P = grid.pressure;
    if (div.size() != grid.getCellCount() || P.size() != grid.getCellCount()) {
        return;
    }
    // Cold-starting prevents the pressure null-space and accumulated SOR error
    // from drifting across a long-running source.
    std::fill(P.begin(), P.end(), 0.0f);

    // Solid (collider) mask. When present, solid cells act as internal Neumann
    // walls: their pressure is never solved, the Laplacian stencil mirrors the
    // centre cell across a solid face (zero flux), and the pressure gradient is
    // not subtracted on faces touching a solid (their velocity is already the
    // enforced solid velocity). With no colliders has_solid is false and every
    // branch below collapses to the original divergence-free interior solve.
    const bool has_solid = gridHasSolid(grid);
    auto isSolidCell = [&](int ii, int jj, int kk) -> bool {
        return has_solid && ii >= 0 && ii < nx && jj >= 0 && jj < ny && kk >= 0 && kk < nz &&
               grid.solid[grid.cellIndex(ii, jj, kk)] != 0u;
    };

    // Combustion expansion target. Expansion follows the bounded flame/burn-rate
    // field rather than absolute temperature: hot gas can remain hot for many
    // frames and would otherwise inject fresh divergence energy every frame.
    const bool use_expansion =
        params.expansion > 0.0f &&
        grid.interaction.size() == static_cast<std::size_t>(grid.getCellCount());
    const float expansion = params.expansion;

    // 1) Divergence of the current velocity field (skip solid cells).
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const std::size_t c = grid.cellIndex(i, j, k);
                if (has_solid && grid.solid[c]) { div[c] = 0.0f; continue; }
                const float du = grid.velXAt(i + 1, j, k) - grid.velXAt(i, j, k);
                const float dv = grid.velYAt(i, j + 1, k) - grid.velYAt(i, j, k);
                const float dw = grid.velZAt(i, j, k + 1) - grid.velZAt(i, j, k);
                float d = (du + dv + dw) * inv_h;
                if (use_expansion) {
                    const float phi =
                        expansion * std::clamp(grid.interaction[c], 0.0f, 1.0f);
                    d -= phi; // target divergence φ instead of 0
                }
                div[c] = d;
            }

    const bool open = (params.boundary == Boundary::Open);
    const bool periodic = (params.boundary == Boundary::Periodic);
    const float h2 = h * h;
    const float inv_dt = dt > 1e-8f ? 1.0f / dt : 0.0f;

    // Pressure sample honoring the boundary mode (Dirichlet 0 / Neumann / wrap).
    auto getP = [&](int ii, int jj, int kk) -> float {
        if (periodic) {
            ii = (ii % nx + nx) % nx;
            jj = (jj % ny + ny) % ny;
            kk = (kk % nz + nz) % nz;
            return P[grid.cellIndex(ii, jj, kk)];
        }
        if (ii < 0 || ii >= nx || jj < 0 || jj >= ny || kk < 0 || kk >= nz) {
            if (open) {
                return 0.0f; // Dirichlet p = 0 outside -> outflow
            }
            ii = std::clamp(ii, 0, nx - 1); // Neumann: mirror to the boundary cell
            jj = std::clamp(jj, 0, ny - 1);
            kk = std::clamp(kk, 0, nz - 1);
            return P[grid.cellIndex(ii, jj, kk)];
        }
        return P[grid.cellIndex(ii, jj, kk)];
    };

    // 2) Solve the Poisson system with SOR-relaxed Gauss-Seidel. A solid
    // neighbour mirrors the centre cell's pressure (Neumann: zero flux through
    // the solid face), matching how the closed-domain walls are treated, so the
    // fixed 6-point stencil is preserved and the no-collider path is unchanged.
    const int iterations = std::max(1, params.pressure_iterations);
    for (int iter = 0; iter < iterations; ++iter) {
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const std::size_t c = grid.cellIndex(i, j, k);
                    if (has_solid && grid.solid[c]) continue; // solid: pressure not solved
                    const float pc = P[c];
                    auto nb = [&](int ii, int jj, int kk) -> float {
                        return isSolidCell(ii, jj, kk) ? pc : getP(ii, jj, kk);
                    };
                    const float sum =
                        nb(i - 1, j, k) + nb(i + 1, j, k) +
                        nb(i, j - 1, k) + nb(i, j + 1, k) +
                        nb(i, j, k - 1) + nb(i, j, k + 1);
                    const float rhs = div[c] * h2 * inv_dt;
                    const float p_gs = (sum - rhs) / 6.0f;
                    P[c] += params.sor_omega * (p_gs - P[c]);
                }
    }

    // 3) Subtract the pressure gradient from velocity (boundary-aware). Faces
    // touching a solid cell are skipped — their velocity is the enforced solid
    // velocity and must not be perturbed by the projection.
    const float scale = dt * inv_h;
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                if (isSolidCell(i - 1, j, k) || isSolidCell(i, j, k)) continue;
                grid.velXAt(i, j, k) -= scale * (getP(i, j, k) - getP(i - 1, j, k));
            }
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i < nx; ++i) {
                if (isSolidCell(i, j - 1, k) || isSolidCell(i, j, k)) continue;
                grid.velYAt(i, j, k) -= scale * (getP(i, j, k) - getP(i, j - 1, k));
            }
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                if (isSolidCell(i, j, k - 1) || isSolidCell(i, j, k)) continue;
                grid.velZAt(i, j, k) -= scale * (getP(i, j, k) - getP(i, j, k - 1));
            }
}

#if defined(OPENVDB_ENABLED) && !defined(RT_NO_OPENVDB)
// Sparse, active-voxel-only pressure projection for the OpenVDB solver path.
// Mirrors project() exactly — forward-difference divergence, 7-point SOR
// Gauss-Seidel Poisson, backward-difference gradient subtraction, all at
// spacing h — but iterates ONLY the active velocity topology instead of the
// full nx*ny*nz grid. Inactive neighbours read as background (velocity 0 /
// pressure 0): an open (Dirichlet p=0) boundary at the active-region edge,
// the natural smoke/gas outflow case. THIS is the real sparsity win
// (O(active voxels), not O(cells)) and it replaces the old dense project()
// that stepSparseVDB used to run on the full grid after a dense write-back.
//
// Velocity is stored collocated at cell centres here (the convention the rest
// of stepSparseVDB uses), so the staggered project() math lands on the
// collocated samples — identical to what the old dense project() did to the
// written-back values, just restricted to the active set.
static void projectSparseVDB(const openvdb::FloatGrid::Ptr& velx,
                             const openvdb::FloatGrid::Ptr& vely,
                             const openvdb::FloatGrid::Ptr& velz,
                             const SolverParams& params, float h, float dt) {
    const float inv_h  = (h > 1e-6f) ? (1.0f / h) : 1.0f;
    const float h2     = h * h;
    const float inv_dt = (dt > 1e-8f) ? (1.0f / dt) : 0.0f;

    // Solve domain = union of the three velocity components' active voxels.
    openvdb::FloatGrid::Ptr pressure = openvdb::FloatGrid::create(0.0f);
    pressure->topologyUnion(*velx);
    pressure->topologyUnion(*vely);
    pressure->topologyUnion(*velz);
    if (pressure->activeVoxelCount() == 0) return;
    openvdb::FloatGrid::Ptr divg = pressure->deepCopy(); // same topology, zeros

    // 1) Divergence (forward differences), per active voxel.
    {
        openvdb::FloatGrid::ConstAccessor vxA = velx->getConstAccessor();
        openvdb::FloatGrid::ConstAccessor vyA = vely->getConstAccessor();
        openvdb::FloatGrid::ConstAccessor vzA = velz->getConstAccessor();
        for (openvdb::FloatGrid::ValueOnIter it = divg->beginValueOn(); it; ++it) {
            const openvdb::Coord c = it.getCoord();
            const float du = vxA.getValue(c.offsetBy(1, 0, 0)) - vxA.getValue(c);
            const float dv = vyA.getValue(c.offsetBy(0, 1, 0)) - vyA.getValue(c);
            const float dw = vzA.getValue(c.offsetBy(0, 0, 1)) - vzA.getValue(c);
            it.setValue((du + dv + dw) * inv_h);
        }
    }

    // 2) SOR Gauss-Seidel Poisson on active voxels (Dirichlet p=0 outside).
    {
        const int   iterations = std::max(1, params.pressure_iterations);
        const float omega = params.sor_omega;
        openvdb::FloatGrid::Accessor      pA = pressure->getAccessor();
        openvdb::FloatGrid::ConstAccessor dA = divg->getConstAccessor();
        for (int iter = 0; iter < iterations; ++iter) {
            for (openvdb::FloatGrid::ValueOnIter it = pressure->beginValueOn(); it; ++it) {
                const openvdb::Coord c = it.getCoord();
                const float sum =
                    pA.getValue(c.offsetBy(-1, 0, 0)) + pA.getValue(c.offsetBy(1, 0, 0)) +
                    pA.getValue(c.offsetBy(0, -1, 0)) + pA.getValue(c.offsetBy(0, 1, 0)) +
                    pA.getValue(c.offsetBy(0, 0, -1)) + pA.getValue(c.offsetBy(0, 0, 1));
                const float rhs  = dA.getValue(c) * h2 * inv_dt;
                const float p_gs = (sum - rhs) / 6.0f;
                it.setValue(it.getValue() + omega * (p_gs - it.getValue()));
            }
        }
    }

    // 3) Subtract pressure gradient (backward differences) from velocity.
    {
        const float scale = dt * inv_h;
        openvdb::FloatGrid::ConstAccessor pA  = pressure->getConstAccessor();
        openvdb::FloatGrid::Accessor      vxA = velx->getAccessor();
        openvdb::FloatGrid::Accessor      vyA = vely->getAccessor();
        openvdb::FloatGrid::Accessor      vzA = velz->getAccessor();
        for (openvdb::FloatGrid::ValueOnCIter it = pressure->cbeginValueOn(); it; ++it) {
            const openvdb::Coord c = it.getCoord();
            const float p  = it.getValue();
            const float gx = p - pA.getValue(c.offsetBy(-1, 0, 0));
            const float gy = p - pA.getValue(c.offsetBy(0, -1, 0));
            const float gz = p - pA.getValue(c.offsetBy(0, 0, -1));
            vxA.setValue(c, vxA.getValue(c) - scale * gx);
            vyA.setValue(c, vyA.getValue(c) - scale * gy);
            vzA.setValue(c, vzA.getValue(c) - scale * gz);
        }
    }
}
#endif

} // namespace

void step(FluidGrid& grid,
          const SolverParams& params,
          float dt,
          const SimulationForceFieldSnapshot* forces,
          float time_seconds,
          GasSolverStats* stats) {
    if (stats) *stats = GasSolverStats{};
    if (grid.nx <= 0 || grid.ny <= 0 || grid.nz <= 0 || dt <= 0.0f) {
        return;
    }

    // Stage timing. Each probe is one steady_clock read against a stage that is
    // at least a full O(cells) sweep, and it collapses to a predictable null
    // check when the caller passed no sink.
    using Clock = std::chrono::steady_clock;
    const auto step_begin = Clock::now();
    auto mark = [&](Clock::time_point& cursor, float* sink) {
        if (!stats) return;
        const auto now = Clock::now();
        *sink += std::chrono::duration<float, std::milli>(now - cursor).count();
        cursor = now;
    };
    Clock::time_point cursor = step_begin;

    // 1) Transport.
    if (params.channel_velocity && !params.skip_velocity_advection) {
        advectVelocity(grid, params, dt);
        mark(cursor, stats ? &stats->advect_velocity_ms : nullptr);
    }
    if (params.source_provenance && !params.skip_scalar_advection) {
        Fluid::gasSourceStage(*params.source_provenance, params, dt,
            Fluid::GasSourceStage::Prepare);
        Fluid::gasSourceStage(*params.source_provenance, params, dt,
            Fluid::GasSourceStage::Advect);
    }
    if (params.channel_density && !params.skip_scalar_advection) {
        advectScalar(grid, params, grid.density, 0.0f, dt,
                     0, 0, 0, grid.nx - 1, grid.ny - 1, grid.nz - 1);
    }
    if (params.channel_temperature && !params.skip_scalar_advection) {
        advectScalar(grid, params, grid.temperature, params.ambient_temperature, dt,
                     0, 0, 0, grid.nx - 1, grid.ny - 1, grid.nz - 1);
    }
    if (params.channel_fuel && !params.skip_scalar_advection) {
        advectScalar(grid, params, grid.fuel, 0.0f, dt,
                     0, 0, 0, grid.nx - 1, grid.ny - 1, grid.nz - 1);
    }
    mark(cursor, stats ? &stats->advect_scalar_ms : nullptr);

    setWallBcs(grid, params.boundary);
    // Collider coupling: stop scalar content from advecting into solids, and pin
    // the velocity at solid faces (no-op when the domain has no colliders).
    clearSolidScalars(grid, params);
    if (params.channel_velocity) enforceSolidBoundaries(grid);
    mark(cursor, stats ? &stats->boundary_ms : nullptr);

    if (params.source_provenance && !params.skip_scalar_advection) {
        Fluid::gasSourceStage(*params.source_provenance, params, dt,
            Fluid::GasSourceStage::Transported);
    }
    // 1b) Surface dust. A source, and it runs BEFORE buoyancy so the dust this
    // step's wind lifted is part of what this step's buoyancy sorts out. After
    // the boundary pass, so a wind that has just been zeroed at a wall does not
    // get to scour it.
    if (!params.skip_surface_dust) {
        addSurfaceDust(grid, params, dt);
        mark(cursor, stats ? &stats->surface_dust_ms : nullptr);
    }

    // 2) Combustion: burn fuel -> heat + smoke (before buoyancy so released heat
    // lifts this step). Opt-in; no-op when fire is disabled.
    if (!params.skip_combustion) {
        if (params.source_provenance) {
            Fluid::gasSourceStage(*params.source_provenance, params, dt,
                Fluid::GasSourceStage::Prepare);
        }
        processCombustion(grid, params, dt);
        if (params.source_provenance) {
            Fluid::gasSourceStage(*params.source_provenance, params, dt,
                Fluid::GasSourceStage::Reacted);
        }
        mark(cursor, stats ? &stats->combustion_ms : nullptr);
    }

    // 3) Body forces.
    if (params.channel_velocity) {
        if (!params.skip_buoyancy) {
            addBuoyancy(grid, params, dt);
            mark(cursor, stats ? &stats->buoyancy_ms : nullptr);
        }
        if (!params.skip_force_fields) {
            addForceFields(grid, dt, forces, time_seconds);
            mark(cursor, stats ? &stats->force_fields_ms : nullptr);
        }
        if (!params.skip_vorticity) {
            vorticityConfinement(grid, params, dt);
            mark(cursor, stats ? &stats->vorticity_ms : nullptr);
        }
        if (!params.skip_turbulence) {
            curlNoiseTurbulence(grid, params, dt, time_seconds);
            mark(cursor, stats ? &stats->turbulence_ms : nullptr);
        }
    }
    cursor = Clock::now();

    // 4) Dissipation.
    if (!params.skip_scalar_dissipation) {
        if (params.channel_density) {
            dissipate(grid.density, params.density_dissipation, dt);
        }
        if (params.channel_temperature) {
            dissipate(grid.temperature, params.temperature_dissipation, dt);
        }
        if (params.channel_fuel) {
            dissipate(grid.fuel, params.fuel_dissipation, dt);
        }
        mark(cursor, stats ? &stats->dissipation_ms : nullptr);
    }

    // 5) Make the velocity field incompressible.
    if (params.channel_velocity) {
        if (!params.skip_velocity_dissipation_clamp) {
            dissipate(grid.vel_x, params.velocity_dissipation, dt);
            dissipate(grid.vel_y, params.velocity_dissipation, dt);
            dissipate(grid.vel_z, params.velocity_dissipation, dt);
            clampVelocity(grid, params.max_velocity);
            mark(cursor, stats ? &stats->dissipation_ms : nullptr);
        }
        // Re-pin solid faces after the body forces / dissipation perturbed them,
        // so the projection's divergence sees the true (possibly moving) solid
        // velocity and the result stays incompressible around the collider.
        // Only the LOCAL projection needs this pre-pin: when it is skipped (an
        // external GPU path owns projection) the trailing re-pin below writes the
        // same faces the same values with nothing reading velocity in between,
        // so this call would be a third full boundary pass for nothing.
        if (!params.skip_pressure_projection) {
            enforceSolidBoundaries(grid);
            mark(cursor, stats ? &stats->boundary_ms : nullptr);
        }
        if (!params.skip_pressure_projection) {
            project(grid, params, dt);
            mark(cursor, stats ? &stats->pressure_ms : nullptr);
            if (stats) stats->pressure_iterations = std::max(1, params.pressure_iterations);
        }
        // Projection itself can create a velocity spike even when the
        // pre-projection field was CFL-clamped (especially around strong local
        // divergence and coarse/open boundaries). Never carry that spike into
        // the next advection/vorticity step.
        // ***** THE CLAMP BELONGS TO THE PROJECTION, SO IT GOES WHERE THE
        // PROJECTION WENT.
        //
        // Its whole justification is the spike a pressure solve can create. If
        // an external GPU path owns projection, none happened HERE, and that
        // caller clamps on the device straight afterwards - so this call was a
        // serial scan of ~10.3M floats per step to clamp a field nothing had
        // disturbed since the last clamp.
        //
        // * It was also billed to boundary_ms, a row named after the two cheap
        // calls beside it: with an OPEN boundary setWallBcs returns on its
        // first line and enforceSolidBoundaries early-outs on an empty solid
        // list, so ~23 ms sat under a label that accounted for none of it.
        // This is the same reasoning already written for the pre-projection
        // enforceSolidBoundaries above.
        if (!params.skip_pressure_projection) {
            clampVelocity(grid, params.max_velocity);
        }
        setWallBcs(grid, params.boundary);
        enforceSolidBoundaries(grid);
        mark(cursor, stats ? &stats->boundary_ms : nullptr);
    }

    if (stats) {
        stats->total_ms =
            std::chrono::duration<float, std::milli>(Clock::now() - step_begin).count();
    }
}

void stepSparseVDB(FluidGrid& grid,
                   const SolverParams& params,
                   float dt,
                   const SimulationForceFieldSnapshot* forces,
                   float time_seconds,
                   GasSolverStats* stats) {
#if defined(RT_NO_OPENVDB)
    (void)grid;
    (void)params;
    (void)dt;
    (void)forces;
    (void)time_seconds;
    if (stats) {
        *stats = {};
    }
    OpenVdbUnavailable::report();
#elif defined(OPENVDB_ENABLED)
    if (stats) *stats = GasSolverStats{};
    if (grid.nx <= 0 || grid.ny <= 0 || grid.nz <= 0 || dt <= 0.0f) {
        return;
    }
    // The sparse path fuses transport/forces/projection over the active
    // topology instead of running the dense operator chain, so it reports one
    // honest total plus the two stages that keep their own identity here.
    // Splitting the fused loops further would need probes inside them.
    using SparseClock = std::chrono::steady_clock;
    const auto sparse_begin = SparseClock::now();

    // 1) First run combustion (processCombustion) on the dense grid to utilize all existing features.
    processCombustion(grid, params, dt);
    if (stats) {
        stats->sparse_vdb = true;
        stats->combustion_ms =
            std::chrono::duration<float, std::milli>(
                SparseClock::now() - sparse_begin).count();
        stats->pressure_iterations = std::max(1, params.pressure_iterations);
    }

    // 2) Create sparse OpenVDB grids
    openvdb::FloatGrid::Ptr density_vdb = openvdb::FloatGrid::create(0.0f);
    openvdb::FloatGrid::Ptr temp_vdb = openvdb::FloatGrid::create(params.ambient_temperature);
    openvdb::FloatGrid::Ptr fuel_vdb = openvdb::FloatGrid::create(0.0f);
    openvdb::FloatGrid::Ptr velx_vdb = openvdb::FloatGrid::create(0.0f);
    openvdb::FloatGrid::Ptr vely_vdb = openvdb::FloatGrid::create(0.0f);
    openvdb::FloatGrid::Ptr velz_vdb = openvdb::FloatGrid::create(0.0f);

    openvdb::FloatGrid::Accessor density_acc = density_vdb->getAccessor();
    openvdb::FloatGrid::Accessor temp_acc = temp_vdb->getAccessor();
    openvdb::FloatGrid::Accessor fuel_acc = fuel_vdb->getAccessor();
    openvdb::FloatGrid::Accessor velx_acc = velx_vdb->getAccessor();
    openvdb::FloatGrid::Accessor vely_acc = vely_vdb->getAccessor();
    openvdb::FloatGrid::Accessor velz_acc = velz_vdb->getAccessor();

    const bool has_density = params.channel_density && !grid.density.empty();
    const bool has_temp = params.channel_temperature && !grid.temperature.empty();
    const bool has_fuel = params.channel_fuel && !grid.fuel.empty();

    // Populate VDB grids from the dense grid
    for (int k = 0; k < grid.nz; ++k) {
        for (int j = 0; j < grid.ny; ++j) {
            for (int i = 0; i < grid.nx; ++i) {
                size_t idx = grid.cellIndex(i, j, k);
                float d = has_density ? grid.density[idx] : 0.0f;
                float t = has_temp ? grid.temperature[idx] : params.ambient_temperature;
                float f = has_fuel ? grid.fuel[idx] : 0.0f;
                float vx = grid.vel_x[grid.velXIndex(i, j, k)];
                float vy = grid.vel_y[grid.velYIndex(i, j, k)];
                float vz = grid.vel_z[grid.velZIndex(i, j, k)];

                openvdb::Coord coord(i, j, k);
                if (d > 0.0001f) density_acc.setValue(coord, d);
                if (std::abs(t - params.ambient_temperature) > 0.1f) temp_acc.setValue(coord, t);
                if (f > 0.0001f) fuel_acc.setValue(coord, f);
                if (std::abs(vx) > 0.0001f) velx_acc.setValue(coord, vx);
                if (std::abs(vy) > 0.0001f) vely_acc.setValue(coord, vy);
                if (std::abs(vz) > 0.0001f) velz_acc.setValue(coord, vz);
            }
        }
    }

    // 3) Apply Buoyancy and Gravity sparsely inside VDB grids
    const Vec3 up = upFromGravity(params.gravity);
    openvdb::CoordBBox bbox = density_vdb->evalActiveVoxelBoundingBox();
    if (!bbox.empty()) {
        for (int k = bbox.min().z(); k <= bbox.max().z(); ++k) {
            for (int j = bbox.min().y(); j <= bbox.max().y(); ++j) {
                for (int i = bbox.min().x(); i <= bbox.max().x(); ++i) {
                    openvdb::Coord coord(i, j, k);
                    float d = density_acc.getValue(coord);
                    float t = temp_acc.getValue(coord);
                    // Same stratified anomaly as the dense CPU and GPU paths.
                    // VDB coordinates are cell indices on the same lattice, so
                    // the height measure is identical.
                    float temp_diff = buoyantAnomaly(
                        params, t, d, (static_cast<float>(j) + 0.5f) * grid.voxel_size);
                    float buoyancy_force = params.buoyancy_heat * temp_diff + params.buoyancy_density * d;
                    
                    // Apply buoyancy and gravity to velocity Y
                    if (params.channel_velocity) {
                        float vx = velx_acc.getValue(coord) + (up.x * buoyancy_force + params.gravity.x) * dt;
                        float vy = vely_acc.getValue(coord) + (up.y * buoyancy_force + params.gravity.y) * dt;
                        float vz = velz_acc.getValue(coord) + (up.z * buoyancy_force + params.gravity.z) * dt;
                        velx_acc.setValue(coord, vx);
                        vely_acc.setValue(coord, vy);
                        velz_acc.setValue(coord, vz);
                    }
                }
            }
        }
    }

    // 4) Sparse Semi-Lagrangian Advection
    openvdb::FloatGrid::Ptr prev_density = density_vdb->deepCopy();
    openvdb::FloatGrid::Ptr prev_temp = temp_vdb->deepCopy();
    openvdb::FloatGrid::Ptr prev_fuel = fuel_vdb->deepCopy();
    openvdb::FloatGrid::Ptr prev_velx = velx_vdb->deepCopy();
    openvdb::FloatGrid::Ptr prev_vely = vely_vdb->deepCopy();
    openvdb::FloatGrid::Ptr prev_velz = velz_vdb->deepCopy();

    openvdb::tools::GridSampler<openvdb::FloatGrid, openvdb::tools::BoxSampler> sampler_d(*prev_density);
    openvdb::tools::GridSampler<openvdb::FloatGrid, openvdb::tools::BoxSampler> sampler_t(*prev_temp);
    openvdb::tools::GridSampler<openvdb::FloatGrid, openvdb::tools::BoxSampler> sampler_f(*prev_fuel);
    openvdb::tools::GridSampler<openvdb::FloatGrid, openvdb::tools::BoxSampler> sampler_vx(*prev_velx);
    openvdb::tools::GridSampler<openvdb::FloatGrid, openvdb::tools::BoxSampler> sampler_vy(*prev_vely);
    openvdb::tools::GridSampler<openvdb::FloatGrid, openvdb::tools::BoxSampler> sampler_vz(*prev_velz);

    density_vdb->clear();
    temp_vdb->clear();
    fuel_vdb->clear();
    velx_vdb->clear();
    vely_vdb->clear();
    velz_vdb->clear();

    openvdb::CoordBBox active_bbox = prev_density->evalActiveVoxelBoundingBox();
    if (!active_bbox.empty()) {
        active_bbox.expand(1);
        active_bbox.min().setX(std::max(0, active_bbox.min().x()));
        active_bbox.min().setY(std::max(0, active_bbox.min().y()));
        active_bbox.min().setZ(std::max(0, active_bbox.min().z()));
        active_bbox.max().setX(std::min(grid.nx - 1, active_bbox.max().x()));
        active_bbox.max().setY(std::min(grid.ny - 1, active_bbox.max().y()));
        active_bbox.max().setZ(std::min(grid.nz - 1, active_bbox.max().z()));

        for (int k = active_bbox.min().z(); k <= active_bbox.max().z(); ++k) {
            for (int j = active_bbox.min().y(); j <= active_bbox.max().y(); ++j) {
                for (int i = active_bbox.min().x(); i <= active_bbox.max().x(); ++i) {
                    openvdb::Coord coord(i, j, k);

                    float vx = sampler_vx.isSample(openvdb::Vec3R(i, j, k));
                    float vy = sampler_vy.isSample(openvdb::Vec3R(i, j, k));
                    float vz = sampler_vz.isSample(openvdb::Vec3R(i, j, k));

                    openvdb::Vec3R back_pos(
                        i - vx * (dt / grid.voxel_size),
                        j - vy * (dt / grid.voxel_size),
                        k - vz * (dt / grid.voxel_size)
                    );

                    back_pos.x() = std::clamp(back_pos.x(), 0.0, double(grid.nx - 1));
                    back_pos.y() = std::clamp(back_pos.y(), 0.0, double(grid.ny - 1));
                    back_pos.z() = std::clamp(back_pos.z(), 0.0, double(grid.nz - 1));

                    float advected_d = sampler_d.isSample(back_pos);
                    float advected_t = sampler_t.isSample(back_pos);
                    float advected_f = sampler_f.isSample(back_pos);
                    float advected_vx = sampler_vx.isSample(back_pos);
                    float advected_vy = sampler_vy.isSample(back_pos);
                    float advected_vz = sampler_vz.isSample(back_pos);

                    if (advected_d > 0.0001f) density_acc.setValue(coord, advected_d);
                    if (std::abs(advected_t - params.ambient_temperature) > 0.1f) temp_acc.setValue(coord, advected_t);
                    if (advected_f > 0.0001f) fuel_acc.setValue(coord, advected_f);
                    if (std::abs(advected_vx) > 0.0001f) velx_acc.setValue(coord, advected_vx);
                    if (std::abs(advected_vy) > 0.0001f) vely_acc.setValue(coord, advected_vy);
                    if (std::abs(advected_vz) > 0.0001f) velz_acc.setValue(coord, advected_vz);
                }
            }
        }
    }

    // 5) Apply physical dissipation
    float d_factor = std::exp(-params.density_dissipation * dt);
    float t_factor = std::exp(-params.temperature_dissipation * dt);
    float f_factor = std::exp(-params.fuel_dissipation * dt);
    float v_factor = std::exp(-params.velocity_dissipation * dt);

    for (openvdb::FloatGrid::ValueOnIter iter = density_vdb->beginValueOn(); iter; ++iter) {
        iter.setValue(*iter * d_factor);
    }
    for (openvdb::FloatGrid::ValueOnIter iter = temp_vdb->beginValueOn(); iter; ++iter) {
        float current_t = *iter;
        float new_t = params.ambient_temperature + (current_t - params.ambient_temperature) * t_factor;
        iter.setValue(new_t);
    }
    for (openvdb::FloatGrid::ValueOnIter iter = fuel_vdb->beginValueOn(); iter; ++iter) {
        iter.setValue(*iter * f_factor);
    }
    for (openvdb::FloatGrid::ValueOnIter iter = velx_vdb->beginValueOn(); iter; ++iter) {
        iter.setValue(*iter * v_factor);
    }
    for (openvdb::FloatGrid::ValueOnIter iter = vely_vdb->beginValueOn(); iter; ++iter) {
        iter.setValue(*iter * v_factor);
    }
    for (openvdb::FloatGrid::ValueOnIter iter = velz_vdb->beginValueOn(); iter; ++iter) {
        iter.setValue(*iter * v_factor);
    }

    // 6) Sparse pressure projection — make the velocity field divergence-free
    // on the ACTIVE topology only (O(active voxels), not O(nx*ny*nz)). Replaces
    // the old "dense write-back then dense project()" which negated all sparsity
    // (full-grid Poisson + full grid still allocated). See projectSparseVDB.
    if (params.channel_velocity && !params.skip_pressure_projection) {
        projectSparseVDB(velx_vdb, vely_vdb, velz_vdb, params, grid.voxel_size, dt);
    }

    // 7) Write the result to the dense FluidGrid the renderer consumes. The
    // dense arrays are only the rendering hand-off — the solve above stayed
    // sparse, so iterate ACTIVE voxels per channel rather than every cell.
    grid.clear();
    if (!grid.temperature.empty()) {
        std::fill(grid.temperature.begin(), grid.temperature.end(), params.ambient_temperature);
    }
    auto inBounds = [&](const openvdb::Coord& c) {
        return c.x() >= 0 && c.x() < grid.nx &&
               c.y() >= 0 && c.y() < grid.ny &&
               c.z() >= 0 && c.z() < grid.nz;
    };
    if (has_density) {
        for (auto it = density_vdb->cbeginValueOn(); it; ++it) {
            const openvdb::Coord c = it.getCoord();
            if (!inBounds(c) || *it <= 0.0001f) continue;
            grid.density[grid.cellIndex(c.x(), c.y(), c.z())] = *it;
        }
    }
    if (has_temp) {
        for (auto it = temp_vdb->cbeginValueOn(); it; ++it) {
            const openvdb::Coord c = it.getCoord();
            if (!inBounds(c) || *it <= 0.001f) continue;
            grid.temperature[grid.cellIndex(c.x(), c.y(), c.z())] =
                std::min(*it, params.max_temperature);
        }
    }
    if (has_fuel) {
        for (auto it = fuel_vdb->cbeginValueOn(); it; ++it) {
            const openvdb::Coord c = it.getCoord();
            if (!inBounds(c) || *it <= 0.0001f) continue;
            grid.fuel[grid.cellIndex(c.x(), c.y(), c.z())] = *it;
        }
    }
    if (params.channel_velocity) {
        const float vmax = params.max_velocity;
        for (auto it = velx_vdb->cbeginValueOn(); it; ++it) {
            const openvdb::Coord c = it.getCoord();
            if (inBounds(c)) grid.vel_x[grid.velXIndex(c.x(), c.y(), c.z())] = std::clamp(*it, -vmax, vmax);
        }
        for (auto it = vely_vdb->cbeginValueOn(); it; ++it) {
            const openvdb::Coord c = it.getCoord();
            if (inBounds(c)) grid.vel_y[grid.velYIndex(c.x(), c.y(), c.z())] = std::clamp(*it, -vmax, vmax);
        }
        for (auto it = velz_vdb->cbeginValueOn(); it; ++it) {
            const openvdb::Coord c = it.getCoord();
            if (inBounds(c)) grid.vel_z[grid.velZIndex(c.x(), c.y(), c.z())] = std::clamp(*it, -vmax, vmax);
        }
        // Enforce wall BCs on the dense field (cheap; matches the dense path).
        setWallBcs(grid, params.boundary);
    }
    if (stats) {
        stats->total_ms =
            std::chrono::duration<float, std::milli>(
                SparseClock::now() - sparse_begin).count();
    }
#else
    // Fallback if OpenVDB not enabled. The dense step fills `stats` itself, so
    // the panel reports the operator chain that actually ran, not a sparse one.
    step(grid, params, dt, forces, time_seconds, stats);
#endif
}

void projectPressure(FluidGrid& grid, const SolverParams& params, float dt) {
    if (grid.nx <= 0 || grid.ny <= 0 || grid.nz <= 0 || dt <= 0.0f) {
        return;
    }
    project(grid, params, dt);
    setWallBcs(grid, params.boundary);
}

void advectVelocityField(FluidGrid& grid, const SolverParams& params, float dt) {
    if (grid.nx <= 0 || grid.ny <= 0 || grid.nz <= 0 || dt <= 0.0f || !params.channel_velocity) {
        return;
    }
    advectVelocity(grid, params, dt);
}

void advectPassiveScalarField(FluidGrid& grid,
                              const SolverParams& params,
                              std::vector<float>& field,
                              float background,
                              float dt) {
    if (grid.nx <= 0 || grid.ny <= 0 || grid.nz <= 0 ||
        !(dt > 0.0f) || !std::isfinite(dt) ||
        field.size() != grid.getCellCount()) {
        return;
    }
    int min_i = grid.nx;
    int min_j = grid.ny;
    int min_k = grid.nz;
    int max_i = -1;
    int max_j = -1;
    int max_k = -1;
    for (int k = 0; k < grid.nz; ++k) {
        for (int j = 0; j < grid.ny; ++j) {
            for (int i = 0; i < grid.nx; ++i) {
                float& value = field[grid.cellIndex(i, j, k)];
                if (!std::isfinite(value) || value < 0.0f) {
                    value = 0.0f;
                }
                if (value == 0.0f) continue;
                min_i = std::min(min_i, i);
                min_j = std::min(min_j, j);
                min_k = std::min(min_k, k);
                max_i = std::max(max_i, i);
                max_j = std::max(max_j, j);
                max_k = std::max(max_k, k);
            }
        }
    }
    if (max_i < min_i || max_j < min_j || max_k < min_k) return;

    if (params.boundary == Boundary::Periodic) {
        min_i = min_j = min_k = 0;
        max_i = grid.nx - 1;
        max_j = grid.ny - 1;
        max_k = grid.nz - 1;
    } else {
        const float travel_cells =
            std::max(0.0f, params.max_velocity) * dt /
            std::max(grid.voxel_size, 1e-6f);
        // MacCormack traces backward and forward, so reserve two trips plus
        // the trilinear stencil. Semi-Lagrange safely gets the same bound.
        const int padding = std::max(
            static_cast<int>(std::ceil(2.0f * travel_cells)) + 2, 2);
        min_i = std::max(0, min_i - padding);
        min_j = std::max(0, min_j - padding);
        min_k = std::max(0, min_k - padding);
        max_i = std::min(grid.nx - 1, max_i + padding);
        max_j = std::min(grid.ny - 1, max_j + padding);
        max_k = std::min(grid.nz - 1, max_k + padding);
    }
    advectScalar(grid, params, field, background, dt,
                 min_i, min_j, min_k, max_i, max_j, max_k);
}

void burnFuel(FluidGrid& grid, const SolverParams& params, float dt) {
    CombustionStats stats;
    if (!params.fire_enabled || !params.channel_fuel || grid.fuel.empty() ||
        grid.temperature.empty()) {
        if (params.combustion_stats) *params.combustion_stats = stats;
        return;
    }
    const std::size_t n = grid.getCellCount();
    const float flame_decay = std::exp(-std::max(0.0f, params.flame_dissipation) * dt);
    const float inv_dt = dt > 1e-5f ? 1.0f / dt : 0.0f;
    const CombustionAir& air = params.combustion_air;
    const bool humid = air.vapour_kg && air.vapour_cells == n &&
        air.vapour_molar > 0.0f && air.cell_volume > 0.0f && air.kelvin_per_unit > 0.0f;
    constexpr float kGasConstant = 8.314462f, kAtmosphere = 101325.0f;
    const float oxygen = std::clamp(air.oxygen, 0.0f, 1.0f);
    const float oxygen_span = kAirOxygenFraction - kSteamLimitingOxygenFraction;
    const bool has_flame = grid.interaction.size() == n;
    int64_t burning = 0, inerted = 0, masked = 0;
    double burned_total = 0.0;
    float min_oxygen = 2.0f;
    // Serial: the CPU reference. MSVC OpenMP 2.0 has no reduction(min:).
    for (std::ptrdiff_t ci = 0; ci < static_cast<std::ptrdiff_t>(n); ++ci) {
        const std::size_t c = static_cast<std::size_t>(ci);
        // Flame field always relaxes; re-lit below where fuel actually burns.
        if (has_flame) grid.interaction[c] *= flame_decay;
        const float f = grid.fuel[c];
        const float t = grid.temperature[c];
        if (f <= 1e-5f) continue;
        // Air temperature and vapour mole fraction of this cell.
        float air_t = t, air_k = 0.0f, vapour = 0.0f, x_vapour = 0.0f;
        if (humid) vapour = std::max(0.0f, air.vapour_kg[c]);
        if (vapour > 0.0f) {
            const float tv_k = std::max(1.0f,
                air.ambient_kelvin + (t - air.gas_ambient) * air.kelvin_per_unit);
            air_k = Fluid::airKelvinFromVirtual(tv_k, vapour, air.cell_volume,
                                                air.vapour_molar, air.ambient_kelvin);
            air_t = air.gas_ambient + (air_k - air.ambient_kelvin) / air.kelvin_per_unit;
            x_vapour = std::min(1.0f, vapour * kGasConstant * air_k /
                                      (air.vapour_molar * kAtmosphere * air.cell_volume));
        }
        if (air_t < params.ignition_temperature) {
            if (t >= params.ignition_temperature) ++masked;
            continue;
        }
        const float o2 = kAirOxygenFraction * oxygen * (1.0f - x_vapour);
        min_oxygen = std::min(min_oxygen, o2);
        const float supply = std::clamp(
            (o2 - kSteamLimitingOxygenFraction) / oxygen_span, 0.0f, 1.0f);
        // Same tolerance as the shader, whose division is not correctly rounded.
        if (supply < 0.9999f) ++inerted;
        // Consume a bounded fraction of the available fuel this step.
        const float burned = std::min(f, std::max(0.0f, params.burn_rate) * f * dt * supply);
        if (burned <= 0.0f) continue;
        ++burning;
        burned_total += burned;
        grid.fuel[c] = f - burned;
        float heated = t + params.heat_release * burned;
        if (vapour > 0.0f) {
            // The heat warms the AIR; the field takes its Tv difference.
            const float after_k = air_k + params.heat_release * burned * air.kelvin_per_unit;
            heated = t + (Fluid::virtualKelvinFromAir(after_k, vapour, air.cell_volume,
                                                      air.vapour_molar) -
                          Fluid::virtualKelvinFromAir(air_k, vapour, air.cell_volume,
                                                      air.vapour_molar)) /
                         air.kelvin_per_unit;
        }
        grid.temperature[c] = std::min(heated, params.max_temperature);
        if (!grid.density.empty()) {
            grid.density[c] += params.smoke_generation * burned;
        }
        if (has_flame) {
            grid.interaction[c] = std::min(1.0f, grid.interaction[c] + burned * inv_dt);
        }
    }
    stats.measured = true;
    stats.burning_cells = static_cast<uint64_t>(burning);
    stats.inerted_cells = static_cast<uint64_t>(inerted);
    stats.steam_masked_cells = static_cast<uint64_t>(masked);
    stats.min_oxygen_fraction = min_oxygen <= 1.0f ? min_oxygen : -1.0f;
    stats.burned_fuel = burned_total;
    if (params.combustion_stats) *params.combustion_stats = stats;
}

} // namespace GridFluid
} // namespace RayTrophiSim
