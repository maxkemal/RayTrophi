#pragma once

#include "Fluid/FluidParticleLabelsGpu.h"
#include "SimulationCompute.h"

namespace RayTrophiSim::Fluid {

// Borrowed for the post-step passes only. Never mark the APIC state resident
// just because labels and the density splat can read these positions.
struct PostStepInputs {
    ComputeBufferHandle positions;
    ComputeBufferHandle fractions;
};

PostStepInputs publishedGrainInputs(const SimulationGridDomainState& state,
                                   SimulationComputeContext& compute,
                                   const SimulationGridDomainComputeBuffers& buffers);

bool classifyPostStep(SimulationGridDomainState& state, SimulationComputeContext* compute,
                      SimulationGridDomainComputeBuffers& buffers, ParticleLabelStepStats& stats,
                      PostStepInputs inputs, bool upload_fractions);

} // namespace RayTrophiSim::Fluid
