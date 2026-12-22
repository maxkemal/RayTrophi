// W6d: water.river_edit. Every change of a river's points goes through here:
// the viewport handles, the panel and scripts.
#include "Api/RtApiWater.h"

#include "MeshEdit/SplineSurfaceAuthoring.h"
#include "ProjectManager.h"
#include "RtApiInternal.h"
#include "SceneHistory.h"
#include "Water/WaterRiverCurve.h"
#include "Water/WaterRiverEdit.h"
#include "Water/WaterWorld.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace rtapi {

namespace {

using json = nlohmann::json;
using Water::WaterRiverPoint;

// Undo restores the points only: wind or colour edited since stay.
class RiverPointsCommand final : public SceneCommand {
public:
    RiverPointsCommand(uint64_t id, std::string label, json before, json after)
        : id_(id), label_(std::move(label)), before_(std::move(before)), after_(std::move(after)) {}
    void execute(UIContext&) override { write(after_); }
    void undo(UIContext&) override { write(before_); }
    Type getType() const override { return Type::Generic; }
    std::string getDescription() const override { return label_; }
    bool handlesUiCacheSync() const override { return true; } // no mesh is touched

private:
    void write(const json& points) {
        Water::WaterWorld::global().updateBody(id_, {{"river_points", points}});
        Water::refreshWaterEditState();
    }
    uint64_t id_;
    std::string label_;
    json before_;
    json after_;
};

Result failField(const std::string& field, const std::string& message, json& out) {
    out = {{"code", "invalid_parameter"}, {"field", field}};
    return Result::fail(message);
}

// Wrong types are refused here: json.get on them ends the process.
bool readNumber(const json& p, const char* key, std::optional<float>& out) {
    if (!p.contains(key)) return true;
    if (!p[key].is_number()) return false;
    const float v = p[key].get<float>();
    if (!std::isfinite(v)) return false;
    out = v;
    return true;
}

bool readPosition(const json& p, std::optional<Vec3>& out) {
    if (!p.contains("position")) return true;
    const json& a = p["position"];
    if (!a.is_array() || a.size() != 3u) return false;
    for (const json& c : a) if (!c.is_number() || !std::isfinite(c.get<float>())) return false;
    out = Vec3(a[0].get<float>(), a[1].get<float>(), a[2].get<float>());
    return true;
}

bool groundBelow(const Vec3& at, float& y) {
    if (!g_ctx) return false;
    // From just above first, so a bridge or a tree over the river is not ground.
    for (const float above : {3.0f, 100.0f}) {
        MeshEdit::SurfaceSnapResult hit;
        if (MeshEdit::raycastSurface(g_ctx->scene, Ray(Vec3(at.x, at.y + above, at.z), Vec3(0.0f, -1.0f, 0.0f)),
                                     MeshEdit::SurfaceFilter::MeshAndTerrain, hit) &&
            (hit.kind == MeshEdit::SurfaceHitKind::Mesh || hit.kind == MeshEdit::SurfaceHitKind::Terrain)) {
            y = hit.position.y;
            return true;
        }
    }
    return false;
}

void describe(json& out) {
    Water::refreshWaterEditState();
    const Water::WaterEditState& s = Water::waterEditState();
    const Water::WaterWorld& world = Water::WaterWorld::global();
    out = {
        {"layout_version", world.layoutVersion()},
        {"id", s.bodyId},
        {"point", s.point},
        {"show_rivers", s.showRivers},
        {"draw_points", s.drawPoints},
        {"follow_ground", s.followGround}
    };
    const Water::WaterBody* body = world.findBody(s.bodyId);
    if (!body || body->kind != Water::WaterBodyKind::River) return;
    const Water::RiverCurve curve = Water::buildRiverCurve(*body);
    json points = json::array();
    for (size_t i = 0; i < body->riverPoints.size(); ++i) {
        const WaterRiverPoint& p = body->riverPoints[i];
        points.push_back({
            {"position", {p.position.x, p.position.y, p.position.z}},
            {"width", p.width}, {"depth", p.depth}, {"flow_speed", p.flowSpeed},
            {"along_m", i < curve.pointAlong.size() ? curve.pointAlong[i] : 0.0f}
        });
    }
    out["length_m"] = curve.length;
    out["falls"] = curve.falls.size();
    out["points"] = std::move(points);
}

} // namespace

json waterRiverPointsJson(uint64_t bodyId) {
    const Water::WaterBody* body = Water::WaterWorld::global().findBody(bodyId);
    if (!body || body->kind != Water::WaterBodyKind::River) return json();
    return Water::WaterWorld::bodyToJson(*body)["river_points"];
}

void recordWaterRiverEdit(uint64_t bodyId, const std::string& label, const json& before) {
    const json after = waterRiverPointsJson(bodyId);
    if (before.is_null() || after.is_null() || before == after) return;
    ProjectManager::getInstance().markModified();
    if (g_history) g_history->record(std::make_unique<RiverPointsCommand>(bodyId, label, before, after));
}

Result waterRiverEdit(const json& params, json& out) {
    out = json::object();
    if (!params.is_object()) return failField("params", "expected JSON object", out);
    std::string op = "state";
    if (params.contains("op")) {
        if (!params["op"].is_string()) return failField("op", "expected string", out);
        op = params["op"].get<std::string>();
    }
    Water::WaterWorld& world = Water::WaterWorld::global();
    Water::refreshWaterEditState();
    Water::WaterEditState& edit = Water::waterEditState();
    bool undo = true;
    const std::pair<const char*, bool*> flags[] = {
        {"undo", &undo}, {"show_rivers", &edit.showRivers},
        {"draw_points", &edit.drawPoints}, {"follow_ground", &edit.followGround}};
    for (const auto& [key, target] : flags) {
        if (params.contains(key) && !params[key].is_boolean()) return failField(key, "expected true or false", out);
    }

    // Which body: named, or the selected one.
    const Water::WaterBody* body = world.findBody(edit.bodyId);
    if (params.contains("id")) {
        if (!params["id"].is_number_integer() || params["id"].get<int64_t>() <= 0) {
            return failField("id", "expected a positive integer id", out);
        }
        body = world.findBody(static_cast<uint64_t>(params["id"].get<int64_t>()));
    } else if (params.contains("name")) {
        if (!params["name"].is_string()) return failField("name", "expected string", out);
        body = world.findBodyByName(params["name"].get<std::string>());
    }
    const bool named = params.contains("id") || params.contains("name");
    if (named && !body) {
        out = {{"code", "not_found"}, {"field", "id"}};
        return Result::fail("water body not found");
    }

    if (op == "state") {
        for (const auto& [key, target] : flags) {
            if (params.contains(key)) *target = params[key].get<bool>();
        }
        describe(out);
        return Result::success();
    }
    if (!body || body->kind != Water::WaterBodyKind::River) {
        return failField("id", "no river selected: pass id or name of a river", out);
    }
    const uint64_t id = body->id;
    std::vector<WaterRiverPoint> points = body->riverPoints;
    const int32_t count = static_cast<int32_t>(points.size());

    int32_t index = edit.bodyId == id ? edit.point : -1;
    if (params.contains("point")) {
        if (!params["point"].is_number_integer()) return failField("point", "expected integer", out);
        const int64_t v = params["point"].get<int64_t>();
        if (v < -1 || v >= count) return failField("point", "no such point", out);
        index = static_cast<int32_t>(v);
    }

    if (op == "select") {
        edit.bodyId = id;
        edit.point = params.contains("point") ? index : -1;
        describe(out);
        return Result::success();
    }

    std::optional<Vec3> position;
    std::optional<float> width, depth, speed, foam, along, groundOffset;
    if (!readPosition(params, position)) return failField("position", "expected [x, y, z]", out);
    if (!readNumber(params, "width", width) || (width && *width <= 0.0f)) return failField("width", "expected metres > 0", out);
    if (!readNumber(params, "depth", depth) || (depth && *depth < 0.0f)) return failField("depth", "expected metres >= 0", out);
    if (!readNumber(params, "flow_speed", speed) || (speed && *speed < 0.0f)) return failField("flow_speed", "expected m/s >= 0", out);
    if (!readNumber(params, "foam_potential", foam)) return failField("foam_potential", "expected number", out);
    if (!readNumber(params, "along", along)) return failField("along", "expected metres from the source", out);
    if (!readNumber(params, "ground_offset", groundOffset)) return failField("ground_offset", "expected metres", out);

    std::string label;
    bool onGround = false;
    auto write = [&](WaterRiverPoint& p) {
        if (position) p.position = *position;
        if (width) p.width = *width;
        if (depth) p.depth = *depth;
        if (speed) p.flowSpeed = *speed;
        if (foam) p.foamPotential = *foam;
        float ground = 0.0f;
        if (groundOffset && groundBelow(p.position, ground)) {
            p.position.y = ground + *groundOffset;
            onGround = true;
        }
    };
    if (op == "set") {
        if (index < 0) return failField("point", "no point selected: pass point", out);
        write(points[static_cast<size_t>(index)]);
        label = "Edit river point";
    } else if (op == "insert") {
        if (!along) return failField("along", "insert needs along (metres from the source)", out);
        WaterRiverPoint p;
        size_t at = 0;
        if (!Water::riverPointOnCurve(*body, *along, p, at)) return failField("id", "the river has no curve", out);
        write(p);
        points.insert(points.begin() + static_cast<std::ptrdiff_t>(at), p);
        index = static_cast<int32_t>(at);
        label = "Insert river point";
    } else if (op == "append") {
        if (!position) return failField("position", "append needs position", out);
        bool atSource = false;
        if (params.contains("at_source")) {
            if (!params["at_source"].is_boolean()) return failField("at_source", "expected true or false", out);
            atSource = params["at_source"].get<bool>();
        }
        WaterRiverPoint p = atSource ? points.front() : points.back();
        write(p);
        points.insert(atSource ? points.begin() : points.end(), p);
        index = atSource ? 0 : count;
        label = "Add river point";
    } else if (op == "remove") {
        if (index < 0) return failField("point", "no point selected: pass point", out);
        if (count <= 2) return failField("point", "a river needs at least 2 points", out);
        points.erase(points.begin() + index);
        index = (std::min)(index, count - 2);
        label = "Remove river point";
    } else if (op == "reverse") {
        std::reverse(points.begin(), points.end());
        if (index >= 0) index = count - 1 - index;
        label = "Reverse river";
    } else {
        return failField("op", "expected state, select, set, insert, append, remove or reverse", out);
    }

    const json before = waterRiverPointsJson(id);
    Water::WaterBody scratch;
    scratch.kind = Water::WaterBodyKind::River;
    scratch.riverPoints = std::move(points);
    const Water::WaterError err =
        world.updateBody(id, {{"river_points", Water::WaterWorld::bodyToJson(scratch)["river_points"]}});
    if (!err.ok) {
        out = {{"code", err.code}, {"field", err.field}};
        return Result::fail(err.message);
    }
    edit.bodyId = id;
    edit.point = index;
    if (undo) recordWaterRiverEdit(id, label, before);
    describe(out);
    if (groundOffset) out["on_ground"] = onGround;
    return Result::success();
}

} // namespace rtapi
