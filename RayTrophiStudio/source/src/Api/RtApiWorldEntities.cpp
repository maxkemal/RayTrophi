#include "Api/RtApiWorldEntities.h"

#include "Api/RtApiInternal.h"
#include "InstanceManager.h"
#include "LiveWorld/SceneSpawns.h"
#include "LiveWorld/WorldState.h"
#include "../LiveWorld/Regrowth.h"
#include "scene_data.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

namespace rtapi {
namespace {

using json = nlohmann::json;
using namespace LiveWorld;

Result refuse(json& out, const std::string& field, const std::string& why) {
    out = {{"code", "invalid_parameter"}, {"field", field}};
    return Result::fail(field + ": " + why);
}

// Reads one JSON object. The first problem is kept with its full field name.
struct Reader {
    std::string field, why;

    bool fail(const std::string& f, const std::string& w) {
        if (why.empty()) {
            field = f;
            why = w;
        }
        return false;
    }
    bool object(const json& value, const std::string& at, std::initializer_list<const char*> known) {
        if (!value.is_object()) return fail(at.empty() ? "params" : at, "must be an object");
        for (const auto& item : value.items()) {
            bool found = false;
            for (const char* k : known) found |= item.key() == k;
            if (!found) return fail(name(at, item.key()), "unknown field");
        }
        return true;
    }
    static std::string name(const std::string& at, const std::string& key) {
        return at.empty() ? key : at + "." + key;
    }
    bool vec3(const json& from, const std::string& at, const char* key, bool required, Vec3& out) {
        if (!from.contains(key)) return !required || fail(name(at, key), "is required");
        const json& v = from[key];
        if (!v.is_array() || v.size() != 3 || !v[0].is_number() || !v[1].is_number() || !v[2].is_number())
            return fail(name(at, key), "must be three numbers");
        out = Vec3(v[0].get<float>(), v[1].get<float>(), v[2].get<float>());
        return (std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z)) ||
               fail(name(at, key), "must be finite");
    }
    bool flag(const json& from, const std::string& at, const char* key, bool& out) {
        if (!from.contains(key)) return true;
        if (!from[key].is_boolean()) return fail(name(at, key), "must be true or false");
        out = from[key].get<bool>();
        return true;
    }
    bool source(const json& from, const std::string& at, uint64_t& out) {
        const std::string text = from.contains("source") && from["source"].is_string()
                                     ? from["source"].get<std::string>() : std::string();
        const auto end = text.data() + text.size();
        const auto read = std::from_chars(text.data(), end, out, 16);
        if (text.size() != 16 || read.ec != std::errc() || read.ptr != end || out == 0)
            return fail(name(at, "source"), "must be 16 hexadecimal digits, not all zero");
        return true;
    }
    bool whole(const json& v, const std::string& f, int64_t low, int64_t high, int64_t& out) {
        // An unsigned value above int64 would wrap, so it is compared before the conversion.
        if (!v.is_number_integer() || (v.is_number_unsigned() && v.get<uint64_t>() > static_cast<uint64_t>(high)))
            return fail(f, "must be a whole number in range");
        out = v.get<int64_t>();
        return (out >= low && out <= high) || fail(f, "must be a whole number in range");
    }
    bool key(const json& value, const std::string& at, EntityKey& out) {
        if (!object(value, at, {"source", "cell", "candidate"}) || !source(value, at, out.source)) return false;
        constexpr int64_t lo = std::numeric_limits<int32_t>::min(), hi = std::numeric_limits<int32_t>::max();
        int64_t x = 0, z = 0, candidate = 0;
        if (!value.contains("cell") || !value["cell"].is_array() || value["cell"].size() != 2)
            return fail(at + ".cell", "must be two whole numbers");
        if (!whole(value["cell"][0], at + ".cell", lo, hi, x) || !whole(value["cell"][1], at + ".cell", lo, hi, z))
            return false;
        if (!value.contains("candidate")) return fail(at + ".candidate", "is required");
        if (!whole(value["candidate"], at + ".candidate", 0, std::numeric_limits<uint32_t>::max(), candidate))
            return false;
        out.cell = {static_cast<int32_t>(x), static_cast<int32_t>(z)};
        out.candidate = static_cast<uint32_t>(candidate);
        return true;
    }
};

json keyJson(const EntityKey& key) {
    char text[17] = {};
    for (int i = 15; i >= 0; --i) text[15 - i] = "0123456789abcdef"[(key.source >> (i * 4)) & 15];
    return {{"source", std::string(text, 16)}, {"cell", {key.cell.x, key.cell.z}}, {"candidate", key.candidate}};
}

std::string handleText(SpawnHandle h) {
    return std::to_string(h.slot) + "." + std::to_string(h.generation);
}

bool readHandle(const std::string& text, SpawnHandle& out) {
    const char* end = text.data() + text.size();
    const auto slot = std::from_chars(text.data(), end, out.slot);
    if (slot.ec != std::errc() || slot.ptr == end || *slot.ptr != '.') return false;
    const auto generation = std::from_chars(slot.ptr + 1, end, out.generation);
    return generation.ec == std::errc() && generation.ptr == end && out.valid();
}

Result unbound() { return Result::fail("rtapi is not bound to a UIContext"); }

} // namespace

Result worldSpawn(const json& request, json& out) {
    if (!g_ctx) return unbound();
    Reader r;
    if (!r.object(request, "", {"items"})) return refuse(out, r.field, r.why);
    if (!request.contains("items") || !request["items"].is_array() || request["items"].empty())
        return refuse(out, "items", "must be a list with at least one object");
    std::vector<SpawnRequest> requests;
    requests.reserve(request["items"].size());
    for (const json& item : request["items"]) {
        const std::string at = "items[" + std::to_string(requests.size()) + "]";
        SpawnRequest one;
        if (!r.object(item, at, {"source", "at", "rotation_deg", "scale", "collision", "rigid_body", "key"}))
            return refuse(out, r.field, r.why);
        if (!item.contains("source") || !item["source"].is_string())
            return refuse(out, at + ".source", "must be the name of a scene object");
        one.source = item["source"].get<std::string>();
        if (!r.vec3(item, at, "at", true, one.at) || !r.vec3(item, at, "rotation_deg", false, one.rotation_deg) ||
            !r.vec3(item, at, "scale", false, one.scale) || !r.flag(item, at, "collision", one.collision) ||
            !r.flag(item, at, "rigid_body", one.rigid_body) ||
            (item.contains("key") && !r.key(item["key"], at + ".key", one.key)))
            return refuse(out, r.field, r.why);
        requests.push_back(std::move(one));
    }
    std::vector<SpawnHandle> handles;
    std::string error;
    if (!spawnInScene(g_ctx->scene, requests, handles, error)) {
        out = {{"code", "spawn_refused"}};
        return Result::fail(error);
    }
    json items = json::array();
    for (const SpawnHandle h : handles) {
        const SpawnRecord* record = sceneSpawns().registry().find(h);
        items.push_back({{"handle", handleText(h)}, {"name", record ? record->node : std::string()}});
    }
    out = {{"count", items.size()}, {"items", std::move(items)}};
    return Result::success();
}

Result worldDespawn(const json& request, json& out) {
    if (!g_ctx) return unbound();
    Reader r;
    bool all = false;
    if (!r.object(request, "", {"handles", "all"}) || !r.flag(request, "", "all", all))
        return refuse(out, r.field, r.why);
    if (all == request.contains("handles")) return refuse(out, "handles", "give either handles or all: true");
    std::vector<SpawnHandle> handles;
    if (all) {
        handles = sceneSpawns().registry().since(0);
    } else {
        if (!request["handles"].is_array()) return refuse(out, "handles", "must be a list of handles");
        for (const json& item : request["handles"]) {
            SpawnHandle h;
            if (!item.is_string() || !readHandle(item.get<std::string>(), h))
                return refuse(out, "handles[" + std::to_string(handles.size()) + "]", "is not a handle of world.spawn");
            handles.push_back(h);
        }
    }
    const size_t removed = despawnFromScene(g_ctx->scene, handles);
    out = {{"removed", removed}, {"skipped", handles.size() - removed}};
    return Result::success();
}

Result worldSpawned(json& out) {
    json items = json::array();
    const SpawnRegistry& registry = sceneSpawns().registry();
    for (const SpawnHandle h : registry.since(0)) {
        const SpawnRecord& record = *registry.find(h);
        const Vec3& at = record.request.at;
        items.push_back({{"handle", handleText(h)}, {"name", record.node}, {"source", record.request.source},
                         {"at", {at.x, at.y, at.z}}});
    }
    out = {{"count", items.size()}, {"items", std::move(items)}};
    return Result::success();
}

Result worldPlants(const json& request, json& out) {
    Reader r;
    Vec3 at;
    int64_t limit = 32;
    if (!r.object(request, "", {"at", "radius", "limit", "group"}) || !r.vec3(request, "", "at", true, at) ||
        (request.contains("limit") && !r.whole(request["limit"], "limit", 1, 1000, limit)))
        return refuse(out, r.field, r.why);
    const float radius = request.contains("radius") && request["radius"].is_number() ? request["radius"].get<float>() : 0.0f;
    if (!(radius > 0.0f && radius <= 1000.0f)) return refuse(out, "radius", "must be above 0 and at most 1000 meters");
    if (request.contains("group") && !request["group"].is_string()) return refuse(out, "group", "must be a group name");
    const std::string only = request.value("group", std::string());

    struct Found {
        float distance2;
        const InstanceGroup* group;
        size_t index;
    };
    std::vector<Found> found;
    const InstanceManager& plants = InstanceManager::getInstance();
    for (const InstanceGroup& group : plants.getGroups()) {
        if (!only.empty() && group.name != only) continue;
        const size_t count = std::min(group.instances.size(), group.scatter.keys.size());
        for (size_t i = 0; i < count; ++i) {
            const float x = group.instances[i].position.x - at.x, z = group.instances[i].position.z - at.z;
            const float d = x * x + z * z; // on the ground: a treetop is as near as its trunk
            if (d <= radius * radius && group.scatter.keys[i].valid()) found.push_back({d, &group, i});
        }
    }
    const size_t kept = std::min(found.size(), static_cast<size_t>(limit));
    std::partial_sort(found.begin(), found.begin() + kept, found.end(),
                      [](const Found& a, const Found& b) { return a.distance2 < b.distance2; });
    json items = json::array();
    for (size_t i = 0; i < kept; ++i) {
        const InstanceGroup& group = *found[i].group;
        const auto& plant = group.instances[found[i].index];
        const size_t source = plant.source_index < 0 ? group.sources.size() : static_cast<size_t>(plant.source_index);
        items.push_back({{"key", keyJson(group.scatter.keys[found[i].index])}, {"group", group.name},
                         {"source", source < group.sources.size() ? group.sources[source].name : std::string()},
                         {"at", {plant.position.x, plant.position.y, plant.position.z}},
                         {"distance", std::sqrt(found[i].distance2)},
                         {"shown", plants.isScatterVisible(group, found[i].index)}});
    }
    out = {{"total", found.size()}, {"items", std::move(items)}};
    return Result::success();
}

Result worldTakePlant(const json& request, json& out) {
    Reader r;
    EntityKey key;
    if (!request.contains("key") || !r.key(request.at("key"), "key", key))
        return refuse(out, "key", "invalid plant key");
    auto& world = worldState();
    if (world.ledger.holds(key, ChangeKind::Removed, world.clock.seconds))
        return refuse(out, "key", "already removed");
    const auto& manager = InstanceManager::getInstance();
    for (const auto& group : manager.getGroups()) {
        const size_t n = (std::min)(group.instances.size(), group.scatter.keys.size());
        for (size_t i = 0; i < n; ++i) {
            if (group.scatter.keys[i] == key && manager.isScatterVisible(group, i))
                return worldRecordChange(request, out);
        }
    }
    return refuse(out, "key", "plant unavailable");
}

Result worldRecordChange(const json& request, json& out) {
    Reader r;
    Change change;
    if (!r.object(request, "", {"key", "kind", "restore_seconds"})) return refuse(out, r.field, r.why);
    if (!request.contains("key")) return refuse(out, "key", "is required");
    if (!r.key(request["key"], "key", change.key)) return refuse(out, r.field, r.why);
    const std::string kind = request.contains("kind") && request["kind"].is_string()
                                 ? request["kind"].get<std::string>() : std::string();
    if (kind == "cut") {
        if (request.contains("restore_seconds"))
            return refuse(out, "restore_seconds", "cut uses calendar regrowth");
        auto& world = worldState();
        if (!plantGrowth().record(world.ledger, change.key, PlantKind::Grass,
                                  Harvest::Cut, world.clock))
            return refuse(out, "kind", "enable regrowth and choose an available plant");
        out = {{"revision", world.ledger.revision()}};
        return Result::success();
    }
    if (kind != "removed" && kind != "depleted") return refuse(out, "kind", "must be removed, depleted or cut");
    change.kind = kind == "removed" ? ChangeKind::Removed : ChangeKind::Depleted;
    if (request.contains("restore_seconds")) {
        const json& v = request["restore_seconds"];
        if (!v.is_number() || !std::isfinite(v.get<double>()) || v.get<double>() <= 0.0)
            return refuse(out, "restore_seconds", "must be above 0; leave it out for a permanent change");
        change.restore_seconds = v.get<double>();
    }
    WorldState& world = worldState();
    change.at_seconds = world.clock.seconds;
    world.ledger.record(change);
    out = {{"revision", world.ledger.revision()}};
    return Result::success();
}

Result worldChanges(const json& request, json& out) {
    Reader r;
    uint64_t source = 0;
    if (!r.object(request, "", {"source"}) || (request.contains("source") && !r.source(request, "", source)))
        return refuse(out, r.field, r.why);
    const WorldState& world = worldState();
    json items = json::array();
    for (const Change& c : world.ledger.list(source)) {
        json item = {{"key", keyJson(c.key)}, {"kind", c.kind == ChangeKind::Removed ? "removed" : "depleted"},
                     {"at_seconds", c.at_seconds}, {"holds", c.holds(world.clock.seconds)}};
        item["restore_seconds"] = c.restore_seconds < 0.0 ? json(nullptr) : json(c.restore_seconds);
        items.push_back(std::move(item));
    }
    out = {{"seconds", world.clock.seconds}, {"revision", world.ledger.revision()}, {"items", std::move(items)}};
    return Result::success();
}

} // namespace rtapi
