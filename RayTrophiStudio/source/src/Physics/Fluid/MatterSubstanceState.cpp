#include "MatterOwnerList.h"

#include "Fluid/FluidDomainSubstance.h"
#include "Fluid/FluidParticles.h"
#include "Fluid/MatterGrain.h"
#include "Fluid/SubstanceTag.h"
#include "MaterialStateField.h"
#include "ParticleSimulation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace RayTrophiSim::Fluid {

void configureBuiltinMatterTransport(std::vector<SubstanceProfile>& profiles) {
    for (auto& profile : profiles) {
        profile.granular_transport = profile.name == "Sand" || profile.name == "Gravel" ||
            profile.name == "Ice" ? MatterGranularTransport::Dem : MatterGranularTransport::Mpm;
    }
}

MatterGrainOwnership matterGrainOwnership(const SimulationGridDomainDesc& domain,
                                          const std::vector<SimulationFlowSourceDesc>& sources,
                                          int domain_index, bool has_particles) {
    MatterGrainOwnership result;
    result.enabled = domain.fluid_params.grain.enabled;
    if (domain.type != SimulationDomainType::Matter || !simulationDomainHasLiquid(domain)) {
        result.enabled = false;
        return result;
    }
    bool wet_birth = false;
    const auto consider = [&](const std::string& name, const std::string& origin) {
        if (name.empty()) {
            return;
        }
        const auto* profile = tryFindSubstance(name);
        if (!profile) {
            return;
        }
        if (profile->category == SubstanceCategory::Liquid ||
            profile->category == SubstanceCategory::Fuel) {
            if (result.liquid.empty()) {
                result.liquid = name;
            }
            return;
        }
        if (profile->default_constitutive_model != MatterConstitutiveModel::Granular ||
            profile->granular_transport != MatterGranularTransport::Dem) {
            return;
        }
        if (result.substance.empty()) {
            result.substance = name;
            result.origin = origin;
        } else if (name != result.substance) {
            result.notes.push_back(name + " also asks for grains; one grain material per domain: " +
                result.substance + "'s is used.");
        }
    };
    // What is poured comes first: grains carry their source's substance tag,
    // so its material is the one that runs. Disabled sources count too:
    // `enabled` is keyable, and the owner is fixed when the first grain is
    // born. An untagged source pours the Default Substance, considered last.
    for (const auto& source : domain.matter_seed_sources) {
        if (domain.matter_seed_sources_enabled && source.enabled) {
            consider(source.substance, "seed source '" + source.name + "'");
            wet_birth |= source.grain_saturation > 0.0f;
        }
    }
    for (const auto& source : sources) {
        if (source.domain_index == domain_index &&
            source.phase != SimulationFlowSourceDesc::Phase::Gas) {
            consider(source.fluid_substance, "flow source '" + source.name + "'");
            wet_birth |= source.grain_birth_saturation > 0.0f;
        }
    }
    for (const auto& binding : domain.fluid_substance_materials) {
        // ★ The Default Substance's row is skipped: it is considered last below,
        // and letting a material binding move it ahead of other bindings would
        // make a look-only pick change which substance owns the grains.
        if (binding.phase != SubstancePhase::Solid &&
            binding.substance != domain.fluid_params.default_substance) {
            consider(binding.substance, "substance binding");
        }
    }
    consider(domain.fluid_params.default_substance, "default substance");
    // A damp seed is a wet birth exactly like a damp flow source.
    wet_birth |= domain.fluid_seed_grain_saturation > 0.0f;
    result.wanted = !result.substance.empty();
    if (result.wanted) {
        const auto* grain = tryFindSubstance(result.substance);
        const bool target_wet = grain && grain->grain_water_capacity_fraction > 0.0f &&
            (!result.liquid.empty() || wet_birth);
        // Grains born wet may hold water: they keep wet on until a reset.
        result.wet_grains = target_wet ||
            (has_particles && domain.fluid_params.grain.wet_grains);
    }
    if (result.wanted) {
        for (const auto& blocker : matterGrainBlockers(domain)) {
            result.blockers.push_back(blocker.message);
        }
    }
    const bool target = result.wanted && result.blockers.empty();
    // Carrier mass and contact ownership are fixed at birth (as for a
    // granular_transport edit): live particles keep the owner until a reset.
    if (target != result.enabled && has_particles) {
        result.reset_pending = true;
    } else {
        result.enabled = target;
    }
    return result;
}

MatterGrainOwnership matterGrainOwnership(const ParticleSimulationSystem& system,
                                          std::size_t index) {
    const auto& domains = system.gridDomains();
    const auto& states = system.gridDomainStates();
    if (index >= domains.size()) {
        return {};
    }
    return matterGrainOwnership(domains[index], system.flowSources(), static_cast<int>(index),
        index < states.size() && !states[index].particles.empty());
}

bool matterGrainsInUse(const ParticleSimulationSystem& system,
                       const SimulationGridDomainDesc& domain) {
    const auto& domains = system.gridDomains();
    for (std::size_t index = 0; index < domains.size(); ++index) {
        if (&domains[index] == &domain || domains[index].name == domain.name) {
            const auto ownership = matterGrainOwnership(system, index);
            return ownership.enabled || ownership.wanted;
        }
    }
    return domain.fluid_params.grain.enabled;
}

MatterTransportOwner substanceTransportOwner(uint32_t tag, MatterConstitutiveModel model,
                                            const APICSolverParams& params) {
    if (model == MatterConstitutiveModel::Fluid) {
        return MatterTransportOwner::Fluid;
    }
    if (model == MatterConstitutiveModel::Elastic) {
        return MatterTransportOwner::Mpm;
    }
    const auto* profile = particleSubstance(tag, params);
    if (params.grain.enabled && profile &&
        profile->granular_transport == MatterGranularTransport::Dem) {
        return MatterTransportOwner::Grain;
    }
    return MatterTransportOwner::Mpm;
}

static MatterOwnerSummary inspectOwners(const FluidParticles& particles,
                                        const APICSolverParams& params,
                                        std::vector<MatterTransportOwner>* owners) {
    MatterOwnerSummary summary;
    const auto* tags = params.solid_substance_tags;
    // Static blocks (substances bound Solid) have no owner in the grain step;
    // frozen liquid does since P3/P9 (held lane, met as held-ice triangles).
    std::size_t static_blocks = 0;
    bool elastic_mpm = false, granular_mpm = false;
    for (std::size_t index = 0; index < particles.size(); ++index) {
        const uint32_t tag = index < particles.substance_tag.size()
            ? particles.substance_tag[index] : kSubstanceUntagged;
        auto model = index < particles.constitutive_model.size()
            ? static_cast<MatterConstitutiveModel>(particles.constitutive_model[index])
            : MatterConstitutiveModel::Auto;
        if (model == MatterConstitutiveModel::Auto) {
            const float kelvin = index < particles.temperature.size()
                ? particles.temperature[index] : std::numeric_limits<float>::quiet_NaN();
            model = substanceBirthModel(tag, params, kelvin);
        }
        const bool obstacle = isMatterObstacle(particles, index,
            tags ? tags->data() : nullptr, tags ? tags->size() : 0u);
        if (obstacle && isMatterObstacle(particles, index,
                tags ? tags->data() : nullptr, tags ? tags->size() : 0u, false)) {
            ++static_blocks;
        }
        const auto owner = obstacle
            ? MatterTransportOwner::Obstacle : substanceTransportOwner(tag, model, params);
        if (owners) {
            owners->push_back(owner);
        }
        ++summary.particles[static_cast<std::size_t>(owner)];
        if (owner == MatterTransportOwner::Mpm) {
            (model == MatterConstitutiveModel::Elastic ? elastic_mpm : granular_mpm) = true;
        }
    }
    // The MPM lane runs ONE law per step (resolveParticleGranularPhysics takes
    // the first MPM parcel's substance). Mixing would run the other material
    // under the wrong law without a word, so it holds the step instead.
    if (elastic_mpm && granular_mpm) {
        summary.ready = false;
        summary.reason = "one MPM material per domain: elastic and granular MPM "
                         "parcels cannot share a domain yet";
    }
    // ★ P9 live (2026-10-20): water that froze completely held the whole
    // step here ("does not accept pinned ... carriers") - sand hung where it
    // was born - although frozen liquid is held and collided with since P3/P9.
    if (params.grain.enabled && static_blocks > 0) {
        summary.ready = false;
        summary.reason = "grain transport does not accept static block carriers "
                         "(a substance bound as Solid)";
    }
    return summary;
}

MatterOwnerSummary inspectMatterOwners(const FluidParticles& particles,
                                      const APICSolverParams& params) {
    return inspectOwners(particles, params, nullptr);
}

MatterOwnerSummary listMatterOwners(const FluidParticles& particles,
                                    const SimulationGridDomainDesc& domain,
                                    std::vector<MatterTransportOwner>& owners) {
    owners.clear();
    owners.reserve(particles.size());
    std::vector<uint32_t> tags;
    collectMatterStaticTags(domain, tags);
    auto params = domain.fluid_params;
    params.solid_substance_tags = tags.empty() ? nullptr : &tags;
    return inspectOwners(particles, params, &owners);
}

MatterOwnerSummary inspectMatterDomainOwners(const FluidParticles& particles,
                                            const SimulationGridDomainDesc& domain) {
    std::vector<uint32_t> tags;
    collectMatterStaticTags(domain, tags);
    auto params = domain.fluid_params;
    params.solid_substance_tags = tags.empty() ? nullptr : &tags;
    return inspectMatterOwners(particles, params);
}

bool validateMatterTransportEdit(const std::string& substance,
                                const std::vector<SimulationGridDomainDesc>& domains,
                                const std::vector<SimulationGridDomainState>& states,
                                std::string& error, const char* key) {
    const auto affected = [&](const SubstanceProfile* profile) {
        std::unordered_set<std::string> visited;
        while (profile && visited.insert(profile->name).second) {
            if (profile->name == substance) {
                return true;
            }
            profile = profile->based_on.empty() ? nullptr : tryFindSubstance(profile->based_on);
        }
        return false;
    };
    for (std::size_t domain = 0; domain < domains.size() && domain < states.size(); ++domain) {
        const auto& particles = states[domain].particles;
        std::unordered_set<uint32_t> examined;
        for (std::size_t index = 0; index < particles.size(); ++index) {
            const uint32_t tag = index < particles.substance_tag.size()
                ? particles.substance_tag[index] : kSubstanceUntagged;
            if (!examined.insert(tag).second) {
                continue;
            }
            if (affected(particleSubstance(tag, domains[domain].fluid_params))) {
                error = "reset domain '" + domains[domain].name +
                    "' before editing " + key + " of '" + substance +
                    "' (carrier mass and contact ownership are fixed at birth)";
                return false;
            }
        }
    }
    error.clear();
    return true;
}

const SubstanceProfile* particleSubstance(uint32_t tag, const APICSolverParams& params) {
    if (tag != kSubstanceUntagged) {
        if (const auto* profile = tryFindSubstanceByTag(tag)) {
            return profile;
        }
    }
    return domainSubstance(params);
}

bool substanceHasSolidSkeleton(const SubstanceProfile* profile) {
    return hasMatterSolidSkeleton(profile);
}

MatterConstitutiveModel substanceBirthModel(uint32_t tag, const APICSolverParams& params,
                                          float kelvin) {
    return resolveMatterConstitutiveState(particleSubstance(tag, params),
        params.granular_enabled, kelvin).model;
}

float substanceAmbientBirthKelvin(uint32_t tag, const APICSolverParams& params,
                                  float ambient_kelvin, bool* lowered) {
    if (lowered) {
        *lowered = false;
    }
    const auto* profile = particleSubstance(tag, params);
    // A liquid is poured as liquid: never above its boiling point. Water born
    // into a 450 K domain otherwise flash-boils the whole tank in one step.
    if (profile && profile->boiling_kelvin > 0.0f &&
        profile->latent_heat_vaporization > 0.0f &&
        (profile->default_constitutive_model == MatterConstitutiveModel::Fluid ||
         profile->default_constitutive_model == MatterConstitutiveModel::Auto) &&
        ambient_kelvin > profile->boiling_kelvin) {
        if (lowered) {
            *lowered = true;
        }
        return profile->boiling_kelvin;
    }
    if (!profile || !profile->meltable || !(profile->melt_kelvin > 0.0f) ||
        (profile->default_constitutive_model != MatterConstitutiveModel::Granular &&
         profile->default_constitutive_model != MatterConstitutiveModel::Elastic)) {
        return ambient_kelvin;
    }
    const float solid_kelvin =
        std::max(1.0f, profile->melt_kelvin - kSolidBirthBelowMeltKelvin);
    if (!(ambient_kelvin > solid_kelvin)) {
        return ambient_kelvin;
    }
    if (lowered) {
        *lowered = true;
    }
    return solid_kelvin;
}

namespace {
// One writer for a parcel's regime. A newly solidified carrier starts from its
// current shape: old stress from a preceding solid interval must not
// reappear after melting.
void assignMatterModel(FluidParticles& particles, std::size_t index,
                       MatterConstitutiveModel value) {
    const auto model = static_cast<uint8_t>(value);
    if (particles.constitutive_model[index] == model) {
        return;
    }
    particles.constitutive_model[index] = model;
    if (index < particles.granular_deformation_col0.size()) {
        particles.granular_deformation_col0[index] = Vec3(1.0f, 0.0f, 0.0f);
    }
    if (index < particles.granular_deformation_col1.size()) {
        particles.granular_deformation_col1[index] = Vec3(0.0f, 1.0f, 0.0f);
    }
    if (index < particles.granular_deformation_col2.size()) {
        particles.granular_deformation_col2[index] = Vec3(0.0f, 0.0f, 1.0f);
    }
    if (index < particles.granular_plastic_volume.size()) {
        particles.granular_plastic_volume[index] = 1.0f;
    }
    if (index < particles.granular_stress_diag.size()) {
        particles.granular_stress_diag[index] = Vec3(0.0f);
    }
    if (index < particles.granular_stress_shear.size()) {
        particles.granular_stress_shear[index] = Vec3(0.0f);
    }
}
} // namespace

void initializeMatterBirthModels(FluidParticles& particles, std::size_t begin,
                                const APICSolverParams& params) {
    particles.constitutive_model.resize(particles.size(),
        static_cast<uint8_t>(MatterConstitutiveModel::Auto));
    for (std::size_t index = begin; index < particles.size(); ++index) {
        const uint32_t tag = index < particles.substance_tag.size()
            ? particles.substance_tag[index] : kSubstanceUntagged;
        const float kelvin = index < particles.temperature.size()
            ? particles.temperature[index] : std::numeric_limits<float>::quiet_NaN();
        assignMatterModel(particles, index, substanceBirthModel(tag, params, kelvin));
    }
}

void refreshMatterConstitutiveModels(FluidParticles& particles,
                                    const APICSolverParams& params) {
    // Before the first fusion pass (or for a parcel born since) the state is
    // the birth rule. After it, a meltable skeleton carrier (Snow, Ice) is
    // solid while most of it is solid: the latent heat, not the thermometer,
    // decides when it turns to liquid.
    const std::vector<float>& solid = particles.fusion_solid_fraction;
    if (solid.size() != particles.size()) {
        initializeMatterBirthModels(particles, 0u, params);
        return;
    }
    particles.constitutive_model.resize(particles.size(),
        static_cast<uint8_t>(MatterConstitutiveModel::Auto));
    for (std::size_t index = 0; index < particles.size(); ++index) {
        const uint32_t tag = index < particles.substance_tag.size()
            ? particles.substance_tag[index] : kSubstanceUntagged;
        const float kelvin = index < particles.temperature.size()
            ? particles.temperature[index] : std::numeric_limits<float>::quiet_NaN();
        const auto resolved = resolveMatterConstitutiveState(particleSubstance(tag, params),
            params.granular_enabled, kelvin, solid[index]);
        assignMatterModel(particles, index, resolved.model);
    }
}

bool isMatterObstacle(const FluidParticles& particles, std::size_t index,
                      const uint32_t* static_tags, std::size_t tag_count,
                      bool include_frozen) {
    if (index >= particles.size() ||
        (index < particles.mass_fraction.size() &&
         !(particles.mass_fraction[index] > 0.02f))) {
        return false;
    }
    if (include_frozen && index < particles.flags.size() &&
        (particles.flags[index] & kParticleFlagFrozen) != 0u) {
        return true;
    }
    if (!static_tags || index >= particles.substance_tag.size()) {
        return false;
    }
    const uint32_t tag = particles.substance_tag[index];
    if (tag == kSubstanceUntagged) {
        return false;
    }
    return std::find(static_tags, static_tags + tag_count, tag) != static_tags + tag_count;
}

bool buildMatterObstacleMask(const FluidParticles& particles,
                            const std::vector<uint32_t>* static_tags,
                            std::vector<uint8_t>& mask, bool& any_frozen) {
    any_frozen = false;
    const uint32_t* tags = static_tags && !static_tags->empty() ? static_tags->data() : nullptr;
    const std::size_t tag_count = static_tags ? static_tags->size() : 0;
    bool any = false;
    mask.clear();
    for (std::size_t index = 0; index < particles.size(); ++index) {
        if (!isMatterObstacle(particles, index, tags, tag_count)) {
            continue;
        }
        if (!any) {
            mask.assign(particles.size(), 0u);
            any = true;
        }
        mask[index] = 1u;
        any_frozen |= index < particles.flags.size() &&
            (particles.flags[index] & kParticleFlagFrozen) != 0u;
    }
    return any;
}

float substanceFreezeKelvin(uint32_t tag, const APICSolverParams& params) {
    const auto* profile = particleSubstance(tag, params);
    if (!profile) {
        return -std::numeric_limits<float>::infinity();   // no substance, no freeze point
    }
    return profile->meltable ? profile->melt_kelvin
                             : -std::numeric_limits<float>::infinity();
}

void collectMatterStaticTags(const SimulationGridDomainDesc& domain,
                            std::vector<uint32_t>& tags) {
    tags.clear();
    if (!domain.fluid_solid_phase_enabled) {
        return;
    }
    for (const auto& binding : domain.fluid_substance_materials) {
        if (binding.substance.empty() || binding.phase != SubstancePhase::Solid) {
            continue;
        }
        const auto tag = substanceTag(binding.substance);
        if (tag != kSubstanceUntagged &&
            std::find(tags.begin(), tags.end(), tag) == tags.end()) {
            tags.push_back(tag);
        }
        if (tags.size() >= kMaxFluidSubstanceMaterials) {
            break;
        }
    }
}

float substanceThermalViscosity(uint32_t tag, float kelvin,
                               const APICSolverParams& params) {
    const auto* profile = particleSubstance(tag, params);
    if (!profile) {
        return std::max(0.0f, params.kinematic_viscosity);
    }
    const float hot = std::max(0.0f, profile->liquid_kinematic_viscosity);
    if (!profile->meltable) {
        return hot;
    }
    const float freeze = substanceFreezeKelvin(tag, params);
    const float range = std::max(1.0f, profile->liquid_freeze_viscosity_range);
    const float cold = std::max(1.0e-7f, profile->liquid_cold_viscosity);
    const float fraction = std::clamp((kelvin - freeze) / range, 0.0f, 1.0f);
    if (fraction >= 1.0f) {
        return hot;
    }
    return std::exp(fraction * std::log(std::max(1.0e-7f, hot)) +
                    (1.0f - fraction) * std::log(cold));
}

} // namespace RayTrophiSim::Fluid
