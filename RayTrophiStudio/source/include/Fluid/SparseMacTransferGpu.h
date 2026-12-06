#pragma once

#include "SimulationCompute.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace RayTrophiSim {
struct SimulationGridDomainComputeBuffers;
namespace Fluid {
struct APICSolverStats;
struct APICSolverParams;

// Sparse transfer storage. With `compact_owner` the pages are the canonical
// device MAC velocity of the liquid lane and no dense velocity/FLIP/P2G or
// variational solid-face weight bank exists
// (docs/dev/MATTER_SPARSE_S1_SIVI_GPU.md); otherwise projection/contact consume
// a dense publication and the pages are additional memory.
struct SparseMacTransferGpuStorage {
    // map, list/count, velocity XYZ, P2G weight XYZ, FLIP baseline XYZ,
    // variational solid-face weight XYZ (canonical variational owners only).
    std::array<ComputeBufferHandle, 14> owned{};
    // Immutable, sparse byte-packed collider metadata. Refreshed once per mixed
    // frame; GPU gathers it into current P2G slots without reading the list back.
    ComputeBufferHandle solid_weight_source;
    ComputeBufferHandle indirect_groups;
    bool solid_weight_source_valid = false;
    bool indirect_active = false;
    uint64_t active_tiles = 0;
    uint64_t allocated_tiles = 0;
    uint64_t resident_bytes = 0;
    int nx = 0;
    int ny = 0;
    int nz = 0;
    bool used = false;
    bool snapshot_valid = false;
    bool flip_gather_used = false;
    // Persistent: this domain's liquid lane runs on compact pages, so the
    // buffer allocator skips dense velocity, FLIP and both face-weight banks.
    // Cleared by paths that need them (pure-liquid step, compact failure, sparse off).
    bool compact_owner = false;
    // A compact P2G failed with the bank released: the lane stays dense until
    // sparse mode is switched off and on again. Survives a pool release, so a
    // persistent failure does not reallocate the dense bank every frame.
    bool compact_blocked = false;
    // This substep's P2G left the canonical field on the pages (no publication).
    bool canonical = false;
    // Reset on every P2G topology rebuild; pressure uploads the matching pages.
    bool solid_weights_ready = false;
    std::string status;
};

// What a MAC velocity consumer binds this substep: the dense bank, or the
// compact pages plus the tile map and list it must add after its own buffers.
struct MacVelocityBinding {
    std::array<ComputeBufferHandle, 3> velocity{};
    std::array<ComputeBufferHandle, 3> weight{};
    std::array<ComputeBufferHandle, 3> flip{};
    std::array<ComputeBufferHandle, 3> solid_weight{};
    ComputeBufferHandle map;
    ComputeBufferHandle list;
    ComputeBufferHandle indirect_groups;
    bool compact = false;
    // Compact face lanes (active tiles x 576); a face kernel dispatches these.
    uint32_t face_lanes = 0;
};

MacVelocityBinding macVelocityBinding(const SimulationGridDomainComputeBuffers& buffers);

// Allocator hook: true for a compact owner, after releasing any dense velocity,
// FLIP, P2G and solid-face weight banks left from an earlier dense step. The caller skips
// all twelve banks, including variational solid-face weights. Gas and pure-liquid
// paths must clear compact_owner first.
bool releaseDenseMacForCompactOwner(SimulationComputeContext& compute,
                                    SimulationGridDomainComputeBuffers& buffers);

// The dense kernel name, or its compact twin when the binding is compact.
inline const char* macKernel(const MacVelocityBinding& binding, const char* dense,
                             const char* compact) {
    return binding.compact ? compact : dense;
}

// Host MAC arrays from the compact pages: one map + page download, then a
// scatter into the dense host layout (the host grid stays dense until S2).
// Faces without a page are 0, which is what the dense device field held.
bool publishCompactMacToHost(SimulationComputeContext& compute,
                             const SimulationGridDomainComputeBuffers& buffers,
                             const std::array<std::vector<float>*, 3>& host,
                             std::string& error);

struct SparseMacTransferConstants {
    int32_t nx = 0;
    int32_t ny = 0;
    int32_t nz = 0;
    int32_t particle_count = 0;
    int32_t component = 0;
    float origin_x = 0.0f;
    float origin_y = 0.0f;
    float origin_z = 0.0f;
    float voxel_size = 1.0f;
};
static_assert(sizeof(SparseMacTransferConstants) == 36, "Sparse MAC transfer ABI");

// `canonical`: leave the field on the pages (no dense publication; the dense
// velocity/weight banks need not exist). Otherwise publish as before.
bool runSparseMacP2G(SimulationComputeContext& compute,
                     SimulationGridDomainComputeBuffers& buffers,
                     const APICSolverParams& params,
                     SparseMacTransferConstants constants,
                     bool canonical,
                     std::string& error);

// Capture the actual caller-selected pre-projection field, including its
// boundary policy. Never replace it with a post-viscosity/projection field.
bool captureSparseMacFlip(SimulationComputeContext& compute,
                          SimulationGridDomainComputeBuffers& buffers);
bool captureSparseMacPost(SimulationComputeContext& compute,
                          SimulationGridDomainComputeBuffers& buffers);
void publishSparseMacTransferStats(const SparseMacTransferGpuStorage& storage,
                                   APICSolverStats& stats);
void releaseSparseMacTransfer(SimulationComputeContext& compute,
                              SparseMacTransferGpuStorage& storage);

} // namespace Fluid
} // namespace RayTrophiSim
