#pragma once

#include "json.hpp"
#include "Fauna/FaunaTypes.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace Fauna {

enum class AlertSource : uint8_t {
    Player = 0,
    Npc,
    Vehicle,
    Gunshot,
    Manual
};

struct AlertEntry {
    Vec3 at{0.0f, 0.0f, 0.0f};
    Vec3 velocity{0.0f, 0.0f, 0.0f};
    float radius = 2.0f;
    AlertSource source = AlertSource::Manual;
    double expiresAt = 0.0;
};

// Shared threat/alert bus read by insects, animals, birds, and fish.
void pushAlert(const Vec3& at, float radius, AlertSource source,
               double nowSeconds, double ttlSeconds = 4.0,
               const Vec3& velocity = Vec3(0.0f));
void clearAlerts();
size_t activeAlertCount(double nowSeconds);

// Fills `out` with the player threat (when present) plus all unexpired shared alerts.
// Insects and fish pass hears = false: a distant gunshot does not reach them.
void gatherThreats(double nowSeconds, bool hasPlayer, const Threat& player,
                   std::vector<Threat>& out, bool hears = true);

// Optional habitat tag per scatter group name/id (flower, shrub, canopy, carrion, shore, light).
bool parseAttractorKind(std::string_view name, AttractorKind& out);
const char* attractorKindName(AttractorKind kind);
void setScatterHabitatTag(const std::string& groupKey, AttractorKind kind);
void clearScatterHabitatTag(const std::string& groupKey);
void clearAllScatterHabitatTags();
bool scatterHabitatTag(const std::string& groupKey, AttractorKind& out);
uint64_t scatterHabitatTagRevision();
nlohmann::json scatterHabitatTagsJson(); // {group: kind}
bool loadScatterHabitatTags(const nlohmann::json& tags, std::string& error); // replaces all

} // namespace Fauna
