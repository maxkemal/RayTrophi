#pragma once

// ===========================================================================
// Portable binary `.rtmlt` disk cache for built Meshlet DAGs
// (docs/dev/MESHLET_STREAMING_ROADMAP.md, Faz 3A).
// ===========================================================================

#include "Viewport/MeshletBuilder.h"

#include <cstdint>
#include <string>

namespace MeshletCache {

inline constexpr std::uint32_t kFormatVersion = 1u;

std::uint64_t computeKey(const ScatterLodBuilder::Input& in);
bool load(std::uint64_t key, MeshletBuilder::DagOutput& out);
bool save(std::uint64_t key, const MeshletBuilder::DagOutput& data);
std::string cacheDirectory();

} // namespace MeshletCache
