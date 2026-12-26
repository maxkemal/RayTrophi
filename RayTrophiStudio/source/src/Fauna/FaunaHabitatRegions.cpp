#include "FaunaHabitatRegions.h"

#include <algorithm>
#include <cmath>
#include <mutex>

namespace Fauna {
namespace {

using Json = nlohmann::json;

std::mutex g_habitatMutex;

bool pointInPolygonXZ(const std::vector<std::array<float, 2>>& poly, float x, float z) {
    if (poly.size() < 3) {
        return false;
    }
    bool inside = false;
    const size_t n = poly.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const float xi = poly[i][0], zi = poly[i][1];
        const float xj = poly[j][0], zj = poly[j][1];
        const bool intersect = ((zi > z) != (zj > z)) &&
                               (x < (xj - xi) * (z - zi) / (zj - zi) + xi);
        if (intersect) {
            inside = !inside;
        }
    }
    return inside;
}

bool validateRule(const SpeciesHabitatRule& rule, std::string& error) {
    switch (rule.kind) {
    case HabitatRegionKind::Everywhere:
        return true;
    case HabitatRegionKind::Polygon:
        if (rule.polygonXZ.size() < 3) {
            error = "habitat.polygon: expected at least 3 vertices";
            return false;
        }
        for (const auto& pt : rule.polygonXZ) {
            if (!std::isfinite(pt[0]) || !std::isfinite(pt[1])) {
                error = "habitat.polygon: non-finite vertex";
                return false;
            }
        }
        return true;
    case HabitatRegionKind::ScatterGroup:
        if (rule.scatterGroup.empty() || !std::isfinite(rule.scatterRadiusM) ||
            !(rule.scatterRadiusM > 0.0f)) {
            error = "habitat.scatter_group: expected non-empty group and positive radius";
            return false;
        }
        return true;
    case HabitatRegionKind::TerrainMask:
        if (rule.terrainMask.empty()) {
            error = "habitat.terrain_mask: expected non-empty mask name";
            return false;
        }
        return true;
    }
    error = "habitat.kind: invalid";
    return false;
}

const char* kindName(HabitatRegionKind k) {
    switch (k) {
    case HabitatRegionKind::Everywhere: return "everywhere";
    case HabitatRegionKind::Polygon: return "polygon";
    case HabitatRegionKind::ScatterGroup: return "scatter_group";
    case HabitatRegionKind::TerrainMask: return "terrain_mask";
    }
    return "everywhere";
}

bool parseKind(const std::string& s, HabitatRegionKind& out) {
    if (s == "everywhere") { out = HabitatRegionKind::Everywhere; return true; }
    if (s == "polygon") { out = HabitatRegionKind::Polygon; return true; }
    if (s == "scatter_group") { out = HabitatRegionKind::ScatterGroup; return true; }
    if (s == "terrain_mask") { out = HabitatRegionKind::TerrainMask; return true; }
    return false;
}

struct FilterContext {
    const HabitatRegionRegistry* registry = nullptr;
    TerrainMaskEvaluator maskEval = nullptr;
    void* maskUser = nullptr;
};

bool filterCallback(const char* speciesId, float x, float z, void* user) {
    if (!speciesId || !user) {
        return true;
    }
    const auto* ctx = static_cast<const FilterContext*>(user);
    return ctx->registry->allowsPoint(speciesId, x, z, ctx->maskEval, ctx->maskUser);
}

} // namespace

bool HabitatRegionRegistry::setRule(const std::string& speciesId,
                                    const SpeciesHabitatRule& rule,
                                    std::string& error) {
    if (speciesId.empty()) {
        error = "habitat.species: expected non-empty id";
        return false;
    }
    if (!validateRule(rule, error)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    for (auto& [id, existing] : rules_) {
        if (id == speciesId) {
            existing = rule;
            ++revision_;
            lastError_.clear();
            error.clear();
            return true;
        }
    }
    rules_.emplace_back(speciesId, rule);
    ++revision_;
    lastError_.clear();
    error.clear();
    return true;
}

void HabitatRegionRegistry::clearRule(const std::string& speciesId) {
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    const size_t before = rules_.size();
    rules_.erase(std::remove_if(rules_.begin(), rules_.end(),
                                [&](const auto& kv) { return kv.first == speciesId; }),
                 rules_.end());
    if (rules_.size() != before) {
        ++revision_;
    }
}

void HabitatRegionRegistry::clearAll() {
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    if (!rules_.empty() || !scatterCache_.empty()) {
        rules_.clear();
        scatterCache_.clear();
        lastError_.clear();
        ++revision_;
    }
}

bool HabitatRegionRegistry::usesScatter() const {
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    return std::any_of(rules_.begin(), rules_.end(), [](const auto& entry) {
        return entry.second.kind == HabitatRegionKind::ScatterGroup;
    });
}

void HabitatRegionRegistry::replaceScatterPoints(ScatterPoints points) {
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    if (scatterCache_ != points) {
        scatterCache_.swap(points);
        ++revision_;
    }
}

void HabitatRegionRegistry::setScatterPoints(const std::string& groupKey,
                                             std::vector<std::array<float, 2>> pointsXZ) {
    if (groupKey.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    for (auto& [k, pts] : scatterCache_) {
        if (k == groupKey) {
            pts = std::move(pointsXZ);
            ++revision_;
            return;
        }
    }
    scatterCache_.emplace_back(groupKey, std::move(pointsXZ));
    ++revision_;
}

bool HabitatRegionRegistry::allowsPoint(const std::string& speciesId, float x, float z,
                                        TerrainMaskEvaluator terrainMaskAt,
                                        void* maskUser) const {
    if (!std::isfinite(x) || !std::isfinite(z)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    for (const auto& [id, rule] : rules_) {
        if (id != speciesId) {
            continue;
        }
        switch (rule.kind) {
        case HabitatRegionKind::Everywhere:
            return true;
        case HabitatRegionKind::Polygon:
            return pointInPolygonXZ(rule.polygonXZ, x, z);
        case HabitatRegionKind::ScatterGroup: {
            const float r2 = rule.scatterRadiusM * rule.scatterRadiusM;
            for (const auto& [gk, pts] : scatterCache_) {
                if (gk != rule.scatterGroup) {
                    continue;
                }
                for (const auto& p : pts) {
                    const float dx = x - p[0];
                    const float dz = z - p[1];
                    if (dx * dx + dz * dz <= r2) {
                        return true;
                    }
                }
                return false;
            }
            lastError_ = "habitat.scatter_group: unknown group '" + rule.scatterGroup + "'";
            return false;
        }
        case HabitatRegionKind::TerrainMask: {
            if (!terrainMaskAt) {
                lastError_ = "habitat.terrain_mask: no terrain mask reader for '" +
                             rule.terrainMask + "'";
                return false;
            }
            bool known = false;
            const bool ok = terrainMaskAt(rule.terrainMask, x, z, known, maskUser);
            if (!known) {
                lastError_ = "habitat.terrain_mask: unknown mask '" + rule.terrainMask + "'";
                return false;
            }
            return ok;
        }
        }
    }
    return true;
}

bool HabitatRegionRegistry::hasRule(const std::string& speciesId) const {
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    for (const auto& [id, rule] : rules_) {
        if (id == speciesId) {
            return true;
        }
    }
    return false;
}

bool HabitatRegionRegistry::empty() const {
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    return rules_.empty();
}

uint64_t HabitatRegionRegistry::revision() const {
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    return revision_;
}

std::string HabitatRegionRegistry::lastError() const {
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    return lastError_;
}

SpawnFilter HabitatRegionRegistry::makeSpawnFilter(TerrainMaskEvaluator terrainMaskAt,
                                                   void* maskUser) const {
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    if (rules_.empty()) {
        return {};
    }
    thread_local FilterContext ctx;
    ctx = {this, terrainMaskAt, maskUser};
    return {&filterCallback, &ctx, revision_};
}

Json HabitatRegionRegistry::toJson() const {
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    Json obj = Json::object();
    for (const auto& [id, rule] : rules_) {
        Json row = {{"kind", kindName(rule.kind)}};
        if (rule.kind == HabitatRegionKind::Polygon) {
            Json pts = Json::array();
            for (const auto& p : rule.polygonXZ) {
                pts.push_back(Json::array({p[0], p[1]}));
            }
            row["polygon"] = std::move(pts);
        } else if (rule.kind == HabitatRegionKind::ScatterGroup) {
            row["scatter_group"] = rule.scatterGroup;
            row["scatter_radius_m"] = rule.scatterRadiusM;
        } else if (rule.kind == HabitatRegionKind::TerrainMask) {
            row["terrain_mask"] = rule.terrainMask;
        }
        obj[id] = std::move(row);
    }
    return obj;
}

bool HabitatRegionRegistry::fromJson(const Json& j, std::string& error) {
    if (!j.is_object()) {
        error = "fauna.habitats: expected object";
        return false;
    }
    std::vector<std::pair<std::string, SpeciesHabitatRule>> parsed;
    for (const auto& [id, val] : j.items()) {
        if (!val.is_object()) {
            error = "fauna.habitats." + id + ": expected object";
            return false;
        }
        SpeciesHabitatRule rule;
        if (val.contains("kind")) {
            if (!val["kind"].is_string() || !parseKind(val["kind"].get<std::string>(), rule.kind)) {
                error = "fauna.habitats." + id + ".kind: invalid";
                return false;
            }
        }
        if (val.contains("polygon")) {
            if (!val["polygon"].is_array()) {
                error = "fauna.habitats." + id + ".polygon: expected array";
                return false;
            }
            for (const auto& p : val["polygon"]) {
                if (!p.is_array() || p.size() != 2 || !p[0].is_number() || !p[1].is_number()) {
                    error = "fauna.habitats." + id + ".polygon: expected [x,z]";
                    return false;
                }
                rule.polygonXZ.push_back({p[0].get<float>(), p[1].get<float>()});
            }
        }
        if (val.contains("scatter_group") && val["scatter_group"].is_string()) {
            rule.scatterGroup = val["scatter_group"].get<std::string>();
        }
        if (val.contains("scatter_radius_m") && val["scatter_radius_m"].is_number()) {
            rule.scatterRadiusM = val["scatter_radius_m"].get<float>();
        }
        if (val.contains("terrain_mask") && val["terrain_mask"].is_string()) {
            rule.terrainMask = val["terrain_mask"].get<std::string>();
        }
        if (!validateRule(rule, error)) {
            return false;
        }
        parsed.emplace_back(id, std::move(rule));
    }
    std::lock_guard<std::mutex> lock(g_habitatMutex);
    rules_ = std::move(parsed);
    lastError_.clear();
    ++revision_;
    error.clear();
    return true;
}

HabitatRegionRegistry& habitatRegions() {
    static HabitatRegionRegistry instance;
    return instance;
}

} // namespace Fauna
