#include "FaunaAlerts.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_map>

namespace Fauna {
namespace {

constexpr size_t kMaxAlerts = 64;
constexpr double kMaxTtlS = 30.0;  // also drops alerts left over from before a clock restart
constexpr float kSameSpotM = 4.0f; // automatic fire and a walking NPC refresh one alert

std::mutex g_alertMutex;
std::vector<AlertEntry> g_alerts;
std::unordered_map<std::string, AttractorKind> g_habitatTags;
uint64_t g_tagRevision = 1;

void dropStale(double now) {
    std::erase_if(g_alerts, [now](const AlertEntry& e) {
        return e.expiresAt <= now || e.expiresAt > now + kMaxTtlS;
    });
}

} // namespace

void pushAlert(const Vec3& at, float radius, AlertSource source,
               double nowSeconds, double ttlSeconds, const Vec3& velocity) {
    if (!std::isfinite(at.x) || !std::isfinite(at.y) || !std::isfinite(at.z) ||
        !std::isfinite(radius) || !(radius > 0.0f) ||
        !std::isfinite(nowSeconds) || !std::isfinite(ttlSeconds) || !(ttlSeconds > 0.0)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_alertMutex);
    dropStale(nowSeconds);
    const double expiresAt = nowSeconds + (std::min)(ttlSeconds, kMaxTtlS);
    for (auto& e : g_alerts) {
        if (e.source == source && e.radius == radius && (e.at - at).length() < kSameSpotM) {
            e.at = at;
            e.velocity = velocity;
            e.expiresAt = (std::max)(e.expiresAt, expiresAt);
            return;
        }
    }
    if (g_alerts.size() >= kMaxAlerts) {
        g_alerts.erase(g_alerts.begin());
    }
    g_alerts.push_back({at, velocity, radius, source, expiresAt});
}

void clearAlerts() {
    std::lock_guard<std::mutex> lock(g_alertMutex);
    g_alerts.clear();
}

size_t activeAlertCount(double nowSeconds) {
    std::lock_guard<std::mutex> lock(g_alertMutex);
    size_t count = 0;
    for (const auto& e : g_alerts) {
        if (e.expiresAt > nowSeconds) {
            ++count;
        }
    }
    return count;
}

void gatherThreats(double nowSeconds, bool hasPlayer, const Threat& player,
                   std::vector<Threat>& out, bool hears) {
    out.clear();
    if (hasPlayer) {
        out.push_back(player);
    }
    std::lock_guard<std::mutex> lock(g_alertMutex);
    dropStale(nowSeconds);
    for (const auto& e : g_alerts) {
        if (!hears && e.source == AlertSource::Gunshot) {
            continue;
        }
        Threat t;
        t.at = e.at;
        t.velocity = e.velocity;
        t.radius = e.radius;
        t.audible = e.source == AlertSource::Gunshot;
        out.push_back(t);
    }
}

bool parseAttractorKind(std::string_view name, AttractorKind& out) {
    if (name == "flower") {
        out = AttractorKind::Flower;
        return true;
    }
    if (name == "light") {
        out = AttractorKind::Light;
        return true;
    }
    if (name == "shore") {
        out = AttractorKind::Shore;
        return true;
    }
    if (name == "shrub") {
        out = AttractorKind::Shrub;
        return true;
    }
    if (name == "canopy") {
        out = AttractorKind::Canopy;
        return true;
    }
    if (name == "carrion") {
        out = AttractorKind::Carrion;
        return true;
    }
    return false;
}

const char* attractorKindName(AttractorKind kind) {
    switch (kind) {
    case AttractorKind::Flower: return "flower";
    case AttractorKind::Light: return "light";
    case AttractorKind::Shore: return "shore";
    case AttractorKind::Shrub: return "shrub";
    case AttractorKind::Canopy: return "canopy";
    case AttractorKind::Carrion: return "carrion";
    case AttractorKind::Count: break;
    }
    return "";
}

void setScatterHabitatTag(const std::string& groupKey, AttractorKind kind) {
    if (groupKey.empty() || kind >= AttractorKind::Count) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_alertMutex);
    auto it = g_habitatTags.find(groupKey);
    if (it != g_habitatTags.end() && it->second == kind) {
        return;
    }
    g_habitatTags[groupKey] = kind;
    ++g_tagRevision;
}

void clearScatterHabitatTag(const std::string& groupKey) {
    std::lock_guard<std::mutex> lock(g_alertMutex);
    if (g_habitatTags.erase(groupKey) > 0) {
        ++g_tagRevision;
    }
}

void clearAllScatterHabitatTags() {
    std::lock_guard<std::mutex> lock(g_alertMutex);
    if (!g_habitatTags.empty()) {
        g_habitatTags.clear();
        ++g_tagRevision;
    }
}

bool scatterHabitatTag(const std::string& groupKey, AttractorKind& out) {
    if (groupKey.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_alertMutex);
    const auto it = g_habitatTags.find(groupKey);
    if (it == g_habitatTags.end()) {
        return false;
    }
    out = it->second;
    return true;
}

uint64_t scatterHabitatTagRevision() {
    std::lock_guard<std::mutex> lock(g_alertMutex);
    return g_tagRevision;
}

nlohmann::json scatterHabitatTagsJson() {
    std::lock_guard<std::mutex> lock(g_alertMutex);
    nlohmann::json tags = nlohmann::json::object();
    for (const auto& [group, kind] : g_habitatTags) {
        tags[group] = attractorKindName(kind);
    }
    return tags;
}

bool loadScatterHabitatTags(const nlohmann::json& tags, std::string& error) {
    if (!tags.is_object()) {
        error = "fauna.habitat_tags: expected object";
        return false;
    }
    std::unordered_map<std::string, AttractorKind> parsed;
    for (const auto& [group, value] : tags.items()) {
        AttractorKind kind;
        if (group.empty() || !value.is_string() ||
            !parseAttractorKind(value.get_ref<const std::string&>(), kind)) {
            error = "fauna.habitat_tags." + group + ": unknown kind";
            return false;
        }
        parsed[group] = kind;
    }
    std::lock_guard<std::mutex> lock(g_alertMutex);
    g_habitatTags = std::move(parsed);
    ++g_tagRevision;
    return true;
}

} // namespace Fauna
