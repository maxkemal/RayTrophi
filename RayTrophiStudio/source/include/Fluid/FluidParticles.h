/*
 * =========================================================================
 * Project:       RayTrophi Studio
 * File:          FluidParticles.h
 * Author:        Kemal Demirtas
 * License:       MIT
 * =========================================================================
 *
 * APIC (Affine Particle-In-Cell) particle storage for liquid simulation.
 *
 * Layout is SoA so future Vulkan compute upload is a flat memcpy. Particles
 * carry an affine velocity matrix C (Jiang et al. 2015) instead of plain
 * velocity, which preserves angular momentum during P2G/G2P without the
 * dissipation of PIC or the noise of FLIP.
 *
 * This is the source of truth for liquid mass. The MAC grid (FluidGrid) is
 * a transient scratchpad used per step for pressure projection. The narrow
 * band level set (FluidLevelSet, Phase 2) is derived from these particles
 * for rendering — not advected.
 */

#pragma once

#include "../Vec3.h"
#include "MatterConstitutive.h"
#include "MatterParticleIdentity.h"
#include "DemBondNetwork.h"
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <cstdint>
#include <cmath>
#include <cstddef>
#include <limits>

namespace RayTrophiSim {
namespace Fluid {

// Affine velocity matrix (3x3) stored as three column vectors. Used by APIC
// to weight particle-grid transfers; degenerates to plain PIC when zero.
struct AffineC {
    Vec3 col0;
    Vec3 col1;
    Vec3 col2;

    AffineC() : col0(0,0,0), col1(0,0,0), col2(0,0,0) {}
};

// Bits of FluidParticles::flags. Bit 1 is the advection pass's outflow mark
// (APICFluidSolver.cpp, FLAG_OUTFLOW); keep new bits clear of it.
// Bits 8..11 hold the simulation label (FluidParticleLabels.h). Copy/compact
// the complete flags word so labels follow their parcels.
//
// FROZEN: a thermal-liquid parcel that cooled below the freeze temperature
// while touching a support (collider, closed domain wall or another frozen
// parcel). It is SOLID - stamped into grid.solid through the solid-phase
// overlay - and PINNED: its velocity is held at zero, so it neither flows nor
// falls. Set and cleared only by Fluid::updateThermalFreeze; see
// FluidThermalLiquid.h for why freezing needs a support.
constexpr uint32_t kParticleFlagFrozen = 1u << 3;
// granular_support_accel before a parcel's first settle: not yet measured.
constexpr float kGranularSupportFresh = 1.0e30f;

class FluidParticles {
public:
    std::vector<uint64_t> particle_id;
    uint64_t next_particle_id = 1;
    DemBond::Network dem_bonds;

    void ensureParticleIdentities() {
        extendMatterParticleIds(particle_id, next_particle_id, position.size());
        birth_source_uid.resize(position.size(), 0);
    }

    std::vector<Vec3>     position;   // world space
    std::vector<Vec3>     velocity;   // world space, m/s
    std::vector<AffineC>  affine;     // APIC velocity gradient
    std::vector<uint32_t> flags;      // see kParticleFlag* above
    // Remaining material mass relative to the authored particle mass.  This
    // is deliberately kept separate from position/velocity so combustion can
    // evaporate or burn a liquid without changing APIC momentum until the
    // hysteresis-based lifecycle pass safely compacts particles.
    std::vector<float>    mass_fraction;
    // Physical mass represented by this parcel when mass_fraction == 1.
    // Unlike APIC's normalized particle weight, this is measured in kg and is
    // stable for the parcel's lifetime. Phase exchanges debit
    // rest_mass_kg * delta(mass_fraction), so the source loss and target gain
    // can be recorded as the same MatterExchangeLedger event.
    std::vector<float>    rest_mass_kg;
    // C5: stored water belongs to the carrier identity; saturation is derived.
    std::vector<float>    pore_water_mass_kg;
    std::vector<float>    pore_capacity_kg;
    std::vector<float>    pore_porosity;
    std::vector<float>    pore_water_energy_j;
    // ★★★ KELVIN, ABSOLUTE. Not the gas grid's convention.
    //
    // The gas grid stores temperature in EITHER normalised 0..1 OR Kelvin and
    // disambiguates by magnitude (`> 20` means Kelvin). This field must never
    // inherit that: every threshold read against it (softening_temperature,
    // ignition) is authored in Kelvin, and a normalised 0..1 value compared to
    // 380 K silently never fires. Convert at the boundary, not here.
    //
    // ★★ This field had NO writer until the thermal chain was added. Reseed
    // copied it, splits inherited 0.0f, and SimCache assigned 0.0f outright, so
    // every fluid particle was permanently 0 K. Nothing noticed because the only
    // consumer (softening) defaults to disabled. Seed/emit now start it at the
    // domain ambient — 0 K is not a cold particle, it is an unwritten one, and
    // conduction toward the gas from 0 K produces nonsense heating rates.
    std::vector<float>    temperature;
    std::vector<float>    combustible_fraction;
    // Solid share of a meltable parcel, 0 = all liquid, 1 = all solid. The
    // latent heat of fusion is paid through this value: a parcel at its melt
    // point stays there while L*m*dF crosses, so melting and freezing take
    // real energy instead of flipping at a threshold. NaN = not resolved yet
    // (a new birth, a disk-cache frame): the next fusion pass derives it from
    // the parcel's state. See Fluid::updateThermalFreeze.
    // ★ Every birth pushes it (emit), so a partition rebuilt by emit +
    // copyParticleFrom (MatterModelBatch) carries it. A column that was only
    // allocated "when used" was silently dropped there, and the partial melt
    // of every snow parcel in a mixed domain reset each step.
    std::vector<float>    fusion_solid_fraction;
    std::vector<uint32_t> substance_tag;
    // Stable flow-source timeline identity, independent of substance and array order.
    // Zero denotes initial fills and non-emitter births.
    std::vector<uint64_t> birth_source_uid;
    // Per-parcel solver regime. Auto exists only for legacy/unresolved data;
    // emitters resolve it from the substance before creating new matter.
    std::vector<uint8_t> constitutive_model;
    // Granular-only state. Liquid particles keep identity deformation and zero
    // hardening; the Vulkan constitutive pass consumes these flat SoA arrays.
    std::vector<Vec3> granular_deformation_col0;
    std::vector<Vec3> granular_deformation_col1;
    std::vector<Vec3> granular_deformation_col2;
    std::vector<float> granular_plastic_volume;
    // Thermal/burn softening of the granular skeleton, 1 = cold and intact,
    // 0 = fully softened. Derived every step from `temperature` and
    // `mass_fraction`; it multiplies the AUTHORED stiffness inside the
    // constitutive update and is never written back into the domain params.
    std::vector<float> granular_softening;
    // Cohesion/tensile multiplier. Separate array because it does NOT track
    // granular_softening: see SofteningParams::tack_peak.
    std::vector<float> granular_bond_scale;
    std::vector<float> granular_hardening;
    std::vector<uint32_t> granular_material_flags;
    // Symmetric Cauchy stress: diagonal (xx,yy,zz) and shear (xy,xz,yz).
    // Stored explicitly for the rate-form Drucker-Prager MPM update.
    std::vector<Vec3> granular_stress_diag;
    std::vector<Vec3> granular_stress_shear;
    std::vector<float> granular_yield_value;
    std::vector<float> granular_plastic_increment;
    std::vector<float> granular_damage;
    // Maximum irreversible Rankine bond-opening strain. Kept separate from
    // frictional plastic strain: dry granular rearrangement may harden/flow
    // without falsely consuming the cohesive fracture budget. Deliberately
    // not integrated over solver substeps.
    std::vector<float> granular_fracture_history;
    // Support (settle, GranularConstitutive.h settleParticle): the velocity
    // along gravity the last settle left, and the running mean of the net
    // acceleration along gravity since (m/s^2). A parcel is "supported" only
    // when that mean is well below g. kGranularSupportFresh = not yet
    // measured: unsupported, so a new parcel is never damped or put to sleep
    // before it has shown it rests on something.
    std::vector<float> granular_support_prev_vg;
    std::vector<float> granular_support_accel;
    // ── Material coordinate (UVW) ────────────────────────────────────────────
    // Where this parcel of liquid WAS BORN, in world units. This is a texture
    // anchor, and it is Lagrangian: it rides the particle and is never
    // integrated, so it cannot drift and needs no re-normalisation.
    //
    // ★ Why birth POSITION and not a normalised [0,1] domain coordinate: at the
    // first frame of a resting body uvw == position exactly, so the rendered
    // result is IDENTICAL to the world-anchored tri-planar projection it
    // replaces, and the material's uv_scale keeps meaning "world units per
    // tile". Nothing to re-author, and no scene changes appearance on the frame
    // this shipped. What changes is only what should: once the liquid MOVES,
    // the texture goes with it instead of the body sliding through a stationary
    // projection.
    //
    // ★ It also fixes a carried container for free: a glass moved across the
    // scene carries its contents' uvw, because the coordinate is attached to the
    // material and not to the world or to the domain.
    //
    // ★★ THE LIMIT THIS SOLVES, and it is inherent to material coordinates
    // rather than to any implementation of them: a Lagrangian map STRETCHES
    // with the flow, without bound. A long pour or a melting body smears the
    // texture along the stretch direction, and after enough deformation the
    // mapping is chaotic. No amount of resolution fixes it — the map itself is
    // the thing degrading.
    //
    // TWO GENERATIONS, RESET ON STAGGERED PHASES. Each is periodically reset to
    // the identity (uvw = position); the phases are half a period apart, and the
    // renderer blends them with triangular weights. No generation is ever older
    // than one period, so accumulated distortion is bounded by construction.
    //
    // ★★★ THE WEIGHT IS ZERO EXACTLY WHEN A GENERATION IS RESET. That is what
    // makes the reset invisible: the discontinuity is multiplied by zero. A
    // scheme that reset at full weight would pop once per period, which is worse
    // than the stretching it cures because it is rhythmic and draws the eye.
    //
    // ★★ Why this is affordable, and why it is NOT "re-parametrise the surface
    // every frame": there is no surface parametrisation here at all. The
    // coordinate is volumetric and belongs to the MATERIAL, so bounding its
    // distortion costs one extra vector and a periodic assignment — no UV
    // layout, no temporal-coherence problem from a re-cut atlas.
    //
    // ★ And the blend is only well-posed because these are DISPLACEMENTS
    // downstream (see buildMaterialCoordinateGrid): blending two absolute
    // coordinates would average two positions and flatten the gradient, which is
    // the same failure the extrapolation sweep once had. A freshly reset
    // generation has displacement exactly zero, i.e. perfect identity quality,
    // and it earns weight as it deforms.
    std::vector<Vec3>     uvw;     // generation A
    std::vector<Vec3>     uvw_b;   // generation B, reset half a period later

    // Steps since the epoch, advanced by the solver. Drives both resets.
    // ★ Counts SOLVER STEPS, not timeline frames: the coordinate degrades with
    // simulated deformation, and that is what steps measure. Tying it to the
    // playhead would make the refresh rate depend on the frame rate.
    uint32_t              uvw_step = 0;
    // Steps between resets of the SAME generation. Larger = the texture is
    // carried further before being refreshed (more stretch, less blending);
    // smaller = crisper but more of the "two patterns crossfading" look.
    int                   uvw_refresh_period = 240;

    // Triangular hat over one period, peaking mid-life. The two generations are
    // half a period out of phase, so these ALWAYS sum to exactly 1 — the
    // coordinate is a weighted average, never brightened or dimmed by the
    // schedule.
    void materialCoordWeights(float& w_a, float& w_b) const {
        const int period = uvw_refresh_period > 1 ? uvw_refresh_period : 1;
        const int half = period / 2;
        const float inv = 1.0f / static_cast<float>(period);
        const float age_a = static_cast<float>(uvw_step % period) * inv;
        const float age_b = static_cast<float>((uvw_step + half) % period) * inv;
        w_a = 1.0f - std::fabs(2.0f * age_a - 1.0f);
        w_b = 1.0f - std::fabs(2.0f * age_b - 1.0f);
        // Guard the odd-period case, where the two hats can miss unity by a
        // fraction of a step. Normalising is cheaper than constraining the
        // period to be even, and it keeps the invariant true by construction
        // rather than by arithmetic that happens to work out.
        const float sum = w_a + w_b;
        if (sum > 1e-6f) { w_a /= sum; w_b /= sum; }
        else             { w_a = 1.0f; w_b = 0.0f; }
    }

    // Advance the schedule and reset whichever generation is due. Called once
    // per solver step, AFTER advection — a generation reset to the identity must
    // describe where the liquid is now, not where it was when the step began.
    void advanceMaterialCoordinates() {
        ++uvw_step;
        const int period = uvw_refresh_period > 1 ? uvw_refresh_period : 1;
        const int half = period / 2;
        const std::size_t n = position.size();
        if (uvw_b.size() != n) uvw_b.assign(uvw.begin(), uvw.end());
        if (uvw_step % period == 0u) {
            for (std::size_t i = 0; i < n && i < uvw.size(); ++i) uvw[i] = position[i];
        }
        if (half > 0 && (uvw_step + static_cast<uint32_t>(half)) % period == 0u) {
            for (std::size_t i = 0; i < n && i < uvw_b.size(); ++i) uvw_b[i] = position[i];
        }
    }

    void clear() {
        dem_bonds = {};
        particle_id.clear();
        position.clear();
        velocity.clear();
        affine.clear();
        flags.clear();
        mass_fraction.clear();
        rest_mass_kg.clear();
        pore_water_mass_kg.clear();
        pore_capacity_kg.clear();
        pore_porosity.clear();
        pore_water_energy_j.clear();
        temperature.clear();
        combustible_fraction.clear();
        fusion_solid_fraction.clear();
        substance_tag.clear();
        birth_source_uid.clear();
        constitutive_model.clear();
        granular_deformation_col0.clear(); granular_deformation_col1.clear();
        granular_deformation_col2.clear(); granular_plastic_volume.clear();
        granular_softening.clear();
        granular_bond_scale.clear();
        granular_hardening.clear(); granular_material_flags.clear();
        granular_stress_diag.clear(); granular_stress_shear.clear();
        granular_yield_value.clear(); granular_plastic_increment.clear();
        granular_damage.clear(); granular_fracture_history.clear();
        granular_support_prev_vg.clear(); granular_support_accel.clear();
        uvw.clear();
        uvw_b.clear();
        uvw_step = 0;
    }

    size_t size() const { return position.size(); }
    bool   empty() const { return position.empty(); }

    void ensureGranularStateSize() {
        const size_t n = position.size();
        granular_deformation_col0.resize(n, Vec3(1,0,0));
        granular_deformation_col1.resize(n, Vec3(0,1,0));
        granular_deformation_col2.resize(n, Vec3(0,0,1));
        granular_plastic_volume.resize(n, 1.0f);
        granular_softening.resize(n, 1.0f);
        granular_bond_scale.resize(n, 1.0f);
        granular_hardening.resize(n, 0.0f);
        granular_material_flags.resize(n, 0u);
        granular_stress_diag.resize(n, Vec3(0,0,0));
        granular_stress_shear.resize(n, Vec3(0,0,0));
        granular_yield_value.resize(n, 0.0f);
        granular_plastic_increment.resize(n, 0.0f);
        granular_damage.resize(n, 0.0f);
        granular_fracture_history.resize(n, 0.0f);
        granular_support_prev_vg.resize(n, 0.0f);
        granular_support_accel.resize(n, kGranularSupportFresh);
    }

    void reserve(size_t n) {
        particle_id.reserve(n);
        position.reserve(n);
        velocity.reserve(n);
        affine.reserve(n);
        flags.reserve(n);
        mass_fraction.reserve(n);
        rest_mass_kg.reserve(n);
        pore_water_mass_kg.reserve(n);
        pore_capacity_kg.reserve(n);
        pore_porosity.reserve(n);
        pore_water_energy_j.reserve(n);
        temperature.reserve(n);
        combustible_fraction.reserve(n);
        fusion_solid_fraction.reserve(n);
        substance_tag.reserve(n);
        birth_source_uid.reserve(n);
        constitutive_model.reserve(n);
        granular_deformation_col0.reserve(n); granular_deformation_col1.reserve(n);
        granular_deformation_col2.reserve(n); granular_plastic_volume.reserve(n);
        granular_softening.reserve(n);
        granular_bond_scale.reserve(n);
        granular_hardening.reserve(n); granular_material_flags.reserve(n);
        granular_stress_diag.reserve(n); granular_stress_shear.reserve(n);
        granular_yield_value.reserve(n); granular_plastic_increment.reserve(n);
        granular_damage.reserve(n); granular_fracture_history.reserve(n);
        granular_support_prev_vg.reserve(n); granular_support_accel.reserve(n);
        uvw.reserve(n);
        uvw_b.reserve(n);
    }

    // `birth_uvw` defaults to the birth position, which is the correct seed for
    // every genuinely NEW parcel of liquid — an emitter, an initial fill, a
    // molten mass transfer. Only particles that are a CONTINUATION of existing
    // liquid pass it explicitly (the reseed top-up), and they must, because a
    // reseeded particle is not new material: it is a resampling of material that
    // already has a coordinate. Defaulting there would stamp a fresh coordinate
    // into the middle of an existing body and tear the texture exactly where
    // reseeding is busiest — in splashes.
    // ★ `birth_uvw_b` is the SECOND generation's seed and defaults to the first.
    // A reseed continuation must pass both: the two generations were reset at
    // different times, so a donor's A and B coordinates genuinely differ, and
    // copying A into both would silently collapse the pair into one generation
    // for every reseeded particle — i.e. the stretch cure would quietly stop
    // working exactly in splashes, where reseeding is busiest and stretch is
    // worst.
    void emit(const Vec3& p, const Vec3& v, float temp = 0.0f,
              float combustible = 0.0f, uint32_t material = 0u,
              const Vec3* birth_uvw = nullptr,
              const Vec3* birth_uvw_b = nullptr,
              float physical_rest_mass_kg = 0.0f,
              MatterConstitutiveModel model = MatterConstitutiveModel::Auto) {
        ensureParticleIdentities();
        // Pushed only while aligned: a lagging column (older producer) is
        // re-sized by the fusion pass, never shifted by one here.
        const bool fusion_aligned = fusion_solid_fraction.size() == position.size();
        const uint64_t identity = allocateMatterParticleId(next_particle_id);
        particle_id.push_back(identity);
        position.push_back(p);
        velocity.push_back(v);
        affine.emplace_back();
        flags.push_back(0u);
        mass_fraction.push_back(1.0f);
        rest_mass_kg.push_back(physical_rest_mass_kg);
        pore_water_mass_kg.push_back(0.0f);
        pore_capacity_kg.push_back(0.0f);
        pore_porosity.push_back(0.0f);
        pore_water_energy_j.push_back(0.0f);
        temperature.push_back(temp);
        combustible_fraction.push_back(combustible);
        // NaN: not yet resolved; the next fusion pass reads the birth state.
        if (fusion_aligned) {
            fusion_solid_fraction.push_back(std::numeric_limits<float>::quiet_NaN());
        }
        substance_tag.push_back(material);
        birth_source_uid.resize(position.size(), 0);
        constitutive_model.push_back(static_cast<uint8_t>(model));
        granular_deformation_col0.emplace_back(1.0f, 0.0f, 0.0f);
        granular_deformation_col1.emplace_back(0.0f, 1.0f, 0.0f);
        granular_deformation_col2.emplace_back(0.0f, 0.0f, 1.0f);
        granular_plastic_volume.push_back(1.0f);
        granular_softening.push_back(1.0f);
        granular_bond_scale.push_back(1.0f);
        granular_hardening.push_back(0.0f);
        granular_material_flags.push_back(0u);
        granular_stress_diag.emplace_back(0.0f, 0.0f, 0.0f);
        granular_stress_shear.emplace_back(0.0f, 0.0f, 0.0f);
        granular_yield_value.push_back(0.0f);
        granular_plastic_increment.push_back(0.0f);
        granular_damage.push_back(0.0f);
        granular_fracture_history.push_back(0.0f);
        granular_support_prev_vg.push_back(0.0f);
        granular_support_accel.push_back(kGranularSupportFresh);
        // Genuinely new material is the identity in both generations, which is
        // what the null defaults give.
        uvw.push_back(birth_uvw ? *birth_uvw : p);
        uvw_b.push_back(birth_uvw_b ? *birth_uvw_b
                                    : (birth_uvw ? *birth_uvw : p));
    }

    // Remove particle i in O(1) via swap-with-back. Order is not preserved.
    void removeSwap(size_t i) {
        ensureParticleIdentities();
        size_t last = position.size() - 1;
        const bool fusion_aligned = fusion_solid_fraction.size() == position.size();
        if (i != last) {
            particle_id[i] = particle_id[last];
            position[i] = position[last];
            velocity[i] = velocity[last];
            affine[i]   = affine[last];
            flags[i]    = flags[last];
            mass_fraction[i] = mass_fraction[last];
            rest_mass_kg[i] = rest_mass_kg[last];
            pore_water_mass_kg[i] = pore_water_mass_kg[last];
            pore_capacity_kg[i] = pore_capacity_kg[last];
            pore_porosity[i] = pore_porosity[last];
            pore_water_energy_j[i] = pore_water_energy_j[last];
            temperature[i] = temperature[last];
            combustible_fraction[i] = combustible_fraction[last];
            if (fusion_aligned) {
                fusion_solid_fraction[i] = fusion_solid_fraction[last];
            }
            substance_tag[i] = substance_tag[last];
            if (last < birth_source_uid.size()) {
                birth_source_uid[i] = birth_source_uid[last];
            }
            constitutive_model[i] = constitutive_model[last];
            granular_deformation_col0[i] = granular_deformation_col0[last];
            granular_deformation_col1[i] = granular_deformation_col1[last];
            granular_deformation_col2[i] = granular_deformation_col2[last];
            granular_plastic_volume[i] = granular_plastic_volume[last];
            granular_softening[i] = granular_softening[last];
            granular_bond_scale[i] = granular_bond_scale[last];
            granular_hardening[i] = granular_hardening[last];
            granular_material_flags[i] = granular_material_flags[last];
            granular_stress_diag[i] = granular_stress_diag[last];
            granular_stress_shear[i] = granular_stress_shear[last];
            granular_yield_value[i] = granular_yield_value[last];
            granular_plastic_increment[i] = granular_plastic_increment[last];
            granular_damage[i] = granular_damage[last];
            granular_fracture_history[i] = granular_fracture_history[last];
            granular_support_prev_vg[i] = granular_support_prev_vg[last];
            granular_support_accel[i] = granular_support_accel[last];
            uvw[i] = uvw[last];
            if (i < uvw_b.size() && last < uvw_b.size()) uvw_b[i] = uvw_b[last];
        }
        position.pop_back();
        particle_id.pop_back();
        velocity.pop_back();
        affine.pop_back();
        flags.pop_back();
        mass_fraction.pop_back();
        rest_mass_kg.pop_back();
        pore_water_mass_kg.pop_back();
        pore_capacity_kg.pop_back();
        pore_porosity.pop_back();
        pore_water_energy_j.pop_back();
        temperature.pop_back();
        combustible_fraction.pop_back();
        if (fusion_aligned) fusion_solid_fraction.pop_back();
        substance_tag.pop_back();
        if (!birth_source_uid.empty()) {
            birth_source_uid.pop_back();
        }
        constitutive_model.pop_back();
        granular_deformation_col0.pop_back(); granular_deformation_col1.pop_back();
        granular_deformation_col2.pop_back(); granular_plastic_volume.pop_back();
        granular_softening.pop_back();
        granular_bond_scale.pop_back();
        granular_hardening.pop_back(); granular_material_flags.pop_back();
        granular_stress_diag.pop_back(); granular_stress_shear.pop_back();
        granular_yield_value.pop_back(); granular_plastic_increment.pop_back();
        granular_damage.pop_back();
        granular_fracture_history.pop_back();
        granular_support_prev_vg.pop_back();
        granular_support_accel.pop_back();
        uvw.pop_back();
        if (!uvw_b.empty()) uvw_b.pop_back();
    }

    // Keep every particle whose mask byte is 0, in order, and shorten every
    // array. Returns the surviving count.
    //
    // ★★★ This exists because the reseed trim used to compact the primary arrays
    // in the SOLVER and leave the granular ones behind (measured 2026-08-17: 3987
    // granular entries against 3981 particles). The tail was the harmless half.
    // The damaging half is that after a trim, `granular_damage[i]` described a
    // DIFFERENT particle than `position[i]` — per-particle damage, softening and
    // bond scale silently attached to the wrong grains. Nothing crashes and the
    // sim still looks like sand.
    //
    // ★★ The list of arrays lives HERE, next to addParticle and removeSwap, and
    // not at the call site. A fourth place enumerating these arrays is a fourth
    // place to forget one, which is exactly how this bug happened.
    std::size_t compact(const std::vector<uint8_t>& remove_mask) {
        ensureParticleIdentities();
        const std::size_t n = position.size();
        std::size_t write = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (i < remove_mask.size() && remove_mask[i]) continue;
            if (write != i) moveParticle(write, i);
            ++write;
        }
        resizeAll(write);
        return write;
    }

    // Exact snapshot copy, not birth: solver partitions preserve identity and
    // every material/constitutive sidecar. Optional absent sidecars keep the
    // destination default. Source and destination slots must already exist.
    void copyParticleFrom(std::size_t dst, const FluidParticles& other, std::size_t src) {
        if (dst >= size() || src >= other.size()) {
            throw std::out_of_range("particle snapshot copy index");
        }
        forEachColumnPair(*this, other, [&](auto& target, const auto& values) {
            if (dst < target.size() && src < values.size()) {
                target[dst] = values[src];
            }
        });
    }

    // Column-wise copyParticleFrom of every particle of `other` onto slots
    // [dst, dst + other.size()), same per-sidecar guards. One sequential pass
    // per array instead of one 31-array visit per particle (1.3M grains).
    void copyRangeFrom(std::size_t dst, const FluidParticles& other) {
        if (dst + other.size() > size()) {
            throw std::out_of_range("particle range copy");
        }
        forEachColumnPair(*this, other, [&](auto& target, const auto& values) {
            const std::size_t room = target.size() > dst ? target.size() - dst : 0;
            const std::size_t n = std::min({other.size(), values.size(), room});
            std::copy_n(values.begin(), n, target.begin() + static_cast<std::ptrdiff_t>(dst));
        });
    }

    // This = `other` restricted to `order` (other's indices, in that order):
    // identity, every sidecar and the scalar schedule. An array `other` does
    // not carry stays empty; a lagging one is gathered where it reaches and
    // value-initialised past its end.
    void gatherFrom(const FluidParticles& other, const std::vector<std::size_t>& order) {
        next_particle_id = other.next_particle_id;
        uvw_step = other.uvw_step;
        uvw_refresh_period = other.uvw_refresh_period;
        forEachColumnPair(*this, other, [&](auto& target, const auto& values) {
            target.clear();
            if (values.empty()) {
                return;
            }
            target.resize(order.size());
            for (std::size_t k = 0; k < order.size(); ++k) {
                if (order[k] < values.size()) {
                    target[k] = values[order[k]];
                }
            }
        });
    }

    template <class Fn>
    void forEachStorageColumn(Fn&& fn) {
        FluidParticles unused;
        forEachColumnPair(*this, unused, [&](auto& col, auto&) { fn(col); });
    }

    template <class Fn>
    void forEachStorageColumn(Fn&& fn) const {
        FluidParticles unused;
        forEachColumnPair(*this, unused, [&](const auto& col, auto&) { fn(col); });
    }

private:
    // The one list of per-particle arrays the copy paths visit (see compact).
    template <class Self, class Other, class Fn>
    static void forEachColumnPair(Self& a, Other& b, Fn&& fn) {
        fn(a.particle_id, b.particle_id);
        fn(a.position, b.position);
        fn(a.velocity, b.velocity);
        fn(a.affine, b.affine);
        fn(a.flags, b.flags);
        fn(a.mass_fraction, b.mass_fraction);
        fn(a.rest_mass_kg, b.rest_mass_kg);
        fn(a.pore_water_mass_kg, b.pore_water_mass_kg);
        fn(a.pore_capacity_kg, b.pore_capacity_kg);
        fn(a.pore_porosity, b.pore_porosity);
        fn(a.pore_water_energy_j, b.pore_water_energy_j);
        fn(a.temperature, b.temperature);
        fn(a.combustible_fraction, b.combustible_fraction);
        fn(a.fusion_solid_fraction, b.fusion_solid_fraction);
        fn(a.substance_tag, b.substance_tag);
        fn(a.birth_source_uid, b.birth_source_uid);
        fn(a.constitutive_model, b.constitutive_model);
        fn(a.uvw, b.uvw);
        fn(a.uvw_b, b.uvw_b);
        fn(a.granular_deformation_col0, b.granular_deformation_col0);
        fn(a.granular_deformation_col1, b.granular_deformation_col1);
        fn(a.granular_deformation_col2, b.granular_deformation_col2);
        fn(a.granular_plastic_volume, b.granular_plastic_volume);
        fn(a.granular_softening, b.granular_softening);
        fn(a.granular_bond_scale, b.granular_bond_scale);
        fn(a.granular_hardening, b.granular_hardening);
        fn(a.granular_material_flags, b.granular_material_flags);
        fn(a.granular_stress_diag, b.granular_stress_diag);
        fn(a.granular_stress_shear, b.granular_stress_shear);
        fn(a.granular_yield_value, b.granular_yield_value);
        fn(a.granular_plastic_increment, b.granular_plastic_increment);
        fn(a.granular_damage, b.granular_damage);
        fn(a.granular_fracture_history, b.granular_fracture_history);
        fn(a.granular_support_prev_vg, b.granular_support_prev_vg);
        fn(a.granular_support_accel, b.granular_support_accel);
    }

    // Copy particle `src` onto slot `dst`. Every optional sidecar is guarded by
    // its own length: granular arrays are empty on a pure liquid domain, and
    // uvw_b can lag by a step.
    void moveParticle(std::size_t dst, std::size_t src) {
        copyParticleFrom(dst, *this, src);
    }

    // Shrink every array that is currently in use. An array that was never
    // allocated (granular state on a liquid domain) stays empty — resizing it up
    // here would fabricate granular state for particles that have none.
    void resizeAll(std::size_t n) {
        particle_id.resize(n);
        position.resize(n);
        velocity.resize(n);
        affine.resize(n);
        flags.resize(n);
        mass_fraction.resize(n);
        rest_mass_kg.resize(n);
        pore_water_mass_kg.resize(n);
        pore_capacity_kg.resize(n);
        pore_porosity.resize(n);
        pore_water_energy_j.resize(n);
        temperature.resize(n);
        combustible_fraction.resize(n);
        substance_tag.resize(n);
        birth_source_uid.resize(n);
        constitutive_model.resize(n);
        uvw.resize(n);
        auto shrink = [&](auto& v) { if (!v.empty()) v.resize(n); };
        shrink(uvw_b);
        shrink(fusion_solid_fraction);
        shrink(granular_deformation_col0);
        shrink(granular_deformation_col1);
        shrink(granular_deformation_col2);
        shrink(granular_plastic_volume);
        shrink(granular_softening);
        shrink(granular_bond_scale);
        shrink(granular_hardening);
        shrink(granular_material_flags);
        shrink(granular_stress_diag);
        shrink(granular_stress_shear);
        shrink(granular_yield_value);
        shrink(granular_plastic_increment);
        shrink(granular_damage);
        shrink(granular_fracture_history);
        shrink(granular_support_prev_vg);
        shrink(granular_support_accel);
    }
};

} // namespace Fluid
} // namespace RayTrophiSim
