#pragma once

#include "Fluid/MatterSubstanceState.h"

namespace RayTrophiSim::Fluid {
MatterOwnerSummary listMatterOwners(const FluidParticles& particles,
                                    const SimulationGridDomainDesc& domain,
                                    std::vector<MatterTransportOwner>& owners);
}
