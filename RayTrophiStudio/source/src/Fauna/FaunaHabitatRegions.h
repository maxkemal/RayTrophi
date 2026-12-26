#pragma once

#include "Fauna/FaunaTypes.h"
#include "json.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace Fauna {

enum class HabitatRegionKind : uint8_t {
    Everywhere = 0,
    Polygon,
    ScatterGroup,
    TerrainMask
};

struct SpeciesHabitatRule {
    HabitatRegionKind kind = HabitatRegionKind::Everywhere;
    std::vector<std::array<float, 2>> polygonXZ; // >= 3 vertices for Polygon
    std::string scatterGroup;                    // group name/id for ScatterGroup
    float scatterRadiusM = 12.0f;                // proximity radius around scatter points
    std::string terrainMask;                     // terrain layer/mask id for TerrainMask
};

using TerrainMaskEvaluator = bool (*)(const std::string& mask, float x, float z,
                                      bool& knownMask, void* user);

// Per-species habitat region registry (density is owned by fauna.species_set).
// Mutating one species never alters any other species' rule.
class HabitatRegionRegistry {
  public:
    bool setRule(const std::string& speciesId, const SpeciesHabitatRule& rule, std::string& error);
    void clearRule(const std::string& speciesId);
    void clearAll();

    // Cached XZ positions for a scatter group (populated by FaunaSceneFeed::rebuildScatter).
    using ScatterPoints = std::vector<std::pair<std::string, std::vector<std::array<float, 2>>>>;
    void replaceScatterPoints(ScatterPoints points);
    bool usesScatter() const;
    void setScatterPoints(const std::string& groupKey,
                          std::vector<std::array<float, 2>> pointsXZ);

    // Evaluates whether `speciesId` may spawn at (x, z).
    // Unknown terrain masks or missing terrain evaluator return false and record `lastError()`.
    bool allowsPoint(const std::string& speciesId, float x, float z,
                     TerrainMaskEvaluator terrainMaskAt = nullptr, void* maskUser = nullptr) const;

    bool hasRule(const std::string& speciesId) const;
    bool empty() const;
    uint64_t revision() const;
    std::string lastError() const;

    // Builds a SpawnFilter for the 4 fauna worlds (null callback when no rules exist).
    SpawnFilter makeSpawnFilter(TerrainMaskEvaluator terrainMaskAt = nullptr,
                                void* maskUser = nullptr) const;

    nlohmann::json toJson() const;
    bool fromJson(const nlohmann::json& j, std::string& error);

  private:
    std::vector<std::pair<std::string, SpeciesHabitatRule>> rules_;
    std::vector<std::pair<std::string, std::vector<std::array<float, 2>>>> scatterCache_;
    uint64_t revision_ = 1;
    mutable std::string lastError_;
};

HabitatRegionRegistry& habitatRegions();

} // namespace Fauna
