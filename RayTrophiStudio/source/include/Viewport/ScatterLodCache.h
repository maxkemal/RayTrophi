#pragma once

// ===========================================================================
// Portable disk cache for built scatter LOD meshes (ScatterLodBuilder::Output).
//
// Keyed by a 64-bit FNV-1a hash of the source geometry buffers, keep fraction,
// seed, and builder version. Stored as compact binary `.rtlod` files in the
// user cache directory (atomic write via temporary file + rename).
// ===========================================================================

#include "Viewport/ScatterLodBuilder.h"

#include <cstdint>
#include <string>

namespace ScatterLodCache {

inline constexpr std::uint32_t kCacheFormatVersion = 4u;

// Both levels share the same immutable geometry and selection seed.
std::uint64_t sourceKey(const ScatterLodBuilder::Input& in, std::uint32_t seed);
std::uint64_t levelKey(std::uint64_t source, float keep);

// Computes a deterministic 64-bit key for the source geometry + build params.
std::uint64_t computeKey(const ScatterLodBuilder::Input& in,
                         float keep,
                         std::uint32_t seed);

// Attempts to load a previously built LOD mesh from disk.
// Returns true on cache hit and populates `out`.
bool load(std::uint64_t key, ScatterLodBuilder::Output& out);

// Saves a built LOD mesh to disk atomically. Failures are non-fatal.
bool save(std::uint64_t key, const ScatterLodBuilder::Output& data);

// Returns the resolved cache directory path (empty if disabled).
std::string cacheDirectory();

} // namespace ScatterLodCache
