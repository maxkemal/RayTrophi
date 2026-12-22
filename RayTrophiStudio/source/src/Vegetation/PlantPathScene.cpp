#include "PlantPath.h"
#include "PlantCatalog.h"
#include "Api/RtApiVegetation.h"
#include "../Api/RtApiInternal.h"
#include "MeshEdit/SplineObject.h"
#include "MeshEdit/SplineEvaluationService.h"
#include "MeshEdit/SplineSurfaceAuthoring.h"
#include "scene_ui.h"
#include "Transform.h"
#include <cmath>

namespace rtapi {
namespace {
// Re-evaluate the support in a moving frame. Short casts from the previous
// contact avoid picking the opposite wall of a thin mesh or narrow corridor.
struct IvySupport {
    std::string name;
    Vec3 outward;
    Vec3 last;
    bool started = false;

    bool advance(Vec3& point, Vec3& normal, const Vec3& tangent, float reach, float stride) {
        using namespace MeshEdit;
        const Vec3 axis = started ? outward : normal;
        Vec3 along = tangent - axis * axis.dot(tangent);
        if (along.length() < .01f) {
            along = axis.cross(std::abs(axis.y) < .9f ? Vec3(0, 1, 0) : Vec3(1, 0, 0));
        }
        along = along.normalize();
        const Vec3 side = axis.cross(along);
        float best = 1.e9f;
        SurfaceSnapResult chosen;
        const float radius = started ? std::min(reach, stride * 1.6f + .01f) : reach;
        const Vec3 center = started ? point + axis * (last - point).dot(axis) : point;
        for (Vec3 ray : {axis, axis + along, axis - along, axis + side, axis - side}) {
            ray = ray.normalize();
            SurfaceSnapResult hit;
            if (!raycastSurface(g_ctx->scene, Ray(center + ray * radius, -ray),
                                SurfaceFilter::MeshAndTerrain, hit) ||
                hit.kind != SurfaceHitKind::Mesh || hit.distance > radius * 2 ||
                hit.object_name.empty() || (!name.empty() && hit.object_name != name)) {
                continue;
            }
            Vec3 n = hit.normal.normalize();
            if (n.dot(ray) < 0) {
                n = -n;
            }
            const float error = (point - hit.position).length();
            if (error > reach || n.dot(axis) < .05f || n.dot(ray) < .2f) {
                continue;
            }
            float score = error;
            if (started) {
                const Vec3 delta = hit.position - last;
                if (delta.length() > stride * 2.25f || delta.dot(tangent) < .001f ||
                    std::abs(delta.dot(axis)) > stride * .85f) {
                    continue;
                }
                score += (delta - tangent * stride).length() + stride * (1 - n.dot(axis));
            }
            if (score < best) {
                chosen = hit;
                chosen.normal = n;
                best = score;
            }
            if (!started && chosen.hit()) {
                break;
            }
        }
        if (!chosen.hit()) {
            return false;
        }
        name = chosen.object_name;
        last = point = chosen.position;
        outward = normal = chosen.normal;
        started = true;
        return true;
    }
};
} // namespace

Result vegetationPath(const nlohmann::json& request, nlohmann::json& out) {
    using Json = nlohmann::json;
    using Eval = MeshEdit::SplineEvaluationService;
    if (!g_ctx) {
        return notBound();
    }
    auto fail = [&](std::string key, std::string why) {
        out = {{"field", key}};
        return Result::fail(key + ": " + why);
    };
    static const Json keys = {"species", "points", "spline", "projection", "normal",
                              "distance", "step", "origin", "target"};
    if (!request.is_object()) {
        return fail("request", "expected an object");
    }
    for (auto it = request.begin(); it != request.end(); ++it) {
        if (std::find(keys.begin(), keys.end(), it.key()) == keys.end()) {
            return fail(it.key(), "unknown option");
        }
    }
    for (auto key : {"species", "projection", "spline", "target"}) {
        if (request.contains(key) && !request[key].is_string()) {
            return fail(key, "expected a string");
        }
    }
    const auto species = request.value("species", "");
    const bool ivy = species == "Climbing Ivy";
    const auto form = Vegetation::nativeForm(species);
    if (!form || std::string_view(form) != "landscape") {
        return fail("species", "choose a Landscape plant");
    }
    const auto mode = request.value("projection", "none");
    const auto target = request.value("target", "");
    const bool follow = mode == "follow";
    if (follow && !ivy) {
        return fail("projection", "follow requires Climbing Ivy");
    }
    if (!follow && mode != "mesh" && mode != "terrain" && mode != "none") {
        return fail("projection", "choose none, mesh, follow or terrain");
    }
    if (!target.empty() && mode != "mesh" && !follow) {
        return fail("target", "requires mesh projection");
    }
    auto vector3 = [](const Json& v, Vec3& result) {
        if (!v.is_array() || v.size() != 3) {
            return false;
        }
        for (const auto& x : v) {
            if (!x.is_number() || !(std::abs(x.get<double>()) <= 1.e6)) {
                return false;
            }
        }
        result = Vec3(v[0].get<float>(), v[1].get<float>(), v[2].get<float>());
        return true;
    };
    Vec3 origin(0.f);
    Vec3 normal = ivy && mode != "terrain" ? Vec3(0, 0, 1) : Vec3(0, 1, 0);
    if (request.contains("origin") && !vector3(request["origin"], origin)) {
        return fail("origin", "expected world XYZ");
    }
    if (request.contains("normal") &&
        (!vector3(request["normal"], normal) || normal.length() < .001f)) {
        return fail("normal", "expected a nonzero outward vector");
    }
    normal = normal.normalize();
    for (auto key : {"step", "distance"}) {
        if (request.contains(key) && !request[key].is_number()) {
            return fail(key, "expected metres");
        }
    }
    const float step = request.value("step", follow ? .08f : .25f);
    const float reach = request.value("distance", .5f);
    if (!(step >= .02f && step <= 10)) {
        return fail("step", "expected 0.02 to 10 m");
    }
    if (!(reach >= .01f && reach <= 20)) {
        return fail("distance", "expected 0.01 to 20 m");
    }
    if (request.contains("spline") == request.contains("points")) {
        return fail("points", "supply either world points or one scene spline");
    }
    std::vector<Vec3> guide;
    if (request.contains("points")) {
        const auto& points = request["points"];
        if (!points.is_array() || points.size() < 2 || points.size() > 256) {
            return fail("points", "expected 2 to 256 points");
        }
        for (const auto& v : points) {
            Vec3 x;
            if (!vector3(v, x)) {
                return fail("points", "expected world XYZ triples");
            }
            guide.push_back(x);
        }
    } else {
        std::shared_ptr<MeshEdit::SplineObject> curve;
        for (const auto& obj : g_ctx->scene.world.objects) {
            auto s = std::dynamic_pointer_cast<MeshEdit::SplineObject>(obj);
            if (s && s->nodeName == request["spline"].get<std::string>()) {
                if (curve) {
                    return fail("spline", "ambiguous name");
                }
                curve = s;
            }
        }
        if (!curve || !Eval::validate(curve->spline)) {
            return fail("spline", "missing or invalid scene spline");
        }
        int count = Eval::segmentCount(curve->spline);
        if (count < 1 || count > 255) {
            return fail("spline", "expected 1 to 255 segments");
        }
        for (int i = 0; i < count; ++i) {
            for (int j = i ? 1 : 0; j <= 24; ++j) {
                auto sample = Eval::evaluateSegment(curve->spline, i, j / 24.f);
                if (!sample.valid) {
                    return fail("spline", "cannot evaluate curve");
                }
                Vec3 x = sample.position;
                if (curve->transform) {
                    x = curve->transform->getFinal().transform_point(x);
                }
                if (j == 24 && guide.size() > 1 &&
                    (x - guide.back()).length() < .001f) {
                    guide.back() = x;
                } else if (guide.empty() || j == 24 || (x - guide.back()).length() >= step) {
                    guide.push_back(x);
                }
            }
        }
    }
    auto p = Vegetation::pathPreset(ivy);
    // A snapshot has no plant density yet. Validate the guide here, and the
    // actual placement budget when resolving the caller's chosen spacing.
    p.spacing = .6f;
    p.path.clear();
    float length = 0;
    Vec3 previous(0.f);
    IvySupport support{target, normal, previous};
    for (size_t i = 1; i < guide.size(); ++i) {
        const Vec3 delta = guide[i] - guide[i - 1];
        const float d = delta.length();
        if (!(d >= .001f && d <= 100)) {
            return fail("path", "check duplicate or distant points");
        }
        const int intervals = int(std::ceil(d / step));
        if (p.path.size() + intervals + (i == 1) > 256) {
            return fail("step", "over 256 samples, increase step or shorten guide");
        }
        for (int j = i == 1 ? 0 : 1; j <= intervals; ++j) {
            Vec3 x = guide[i - 1] + delta * (float(j) / intervals);
            Vec3 n = normal;
            if (follow) {
                if (!support.advance(x, n, delta.normalize(), reach, d / intervals)) {
                    return fail("projection", "lost named mesh near sample " +
                                std::to_string(p.path.size() + 1) +
                                ". Check the guide, outward direction and step.");
                }
            } else if (mode != "none") {
                using namespace MeshEdit;
                SurfaceSnapResult hit;
                auto filter = mode == "mesh" ? SurfaceFilter::MeshAndTerrain
                                             : SurfaceFilter::TerrainOnly;
                auto kind = mode == "mesh" ? SurfaceHitKind::Mesh : SurfaceHitKind::Terrain;
                if (!raycastSurface(g_ctx->scene, Ray(x + n * reach, -n), filter, hit) ||
                    hit.kind != kind || hit.distance > 2 * reach ||
                    (!target.empty() && hit.object_name != target)) {
                    return fail("projection", "no matching surface at sample " +
                                std::to_string(p.path.size() + 1));
                }
                x = hit.position;
                n = hit.normal.dot(normal) < 0 ? -hit.normal : hit.normal;
            }
            if (!p.path.empty()) {
                if (mode != "none" && (x - previous).length() > 3 * step) {
                    return fail("projection", "surface discontinuity at sample " +
                                std::to_string(p.path.size() + 1));
                }
                length += (x - previous).length();
            } else if (!request.contains("origin")) {
                origin = x;
            }
            previous = x;
            Vec3 local = x - origin;
            p.path.push_back({local.x, local.y, local.z, n.x, n.y, n.z});
        }
    }
    const auto error = Vegetation::validatePath(p);
    if (!error.empty()) {
        const auto split = error.find(':');
        return fail(error.substr(0, split), error.substr(split + 2));
    }
    out = {{"species", species}, {"path", p.path}, {"count", p.path.size()},
           {"length", length}, {"position", {origin.x, origin.y, origin.z}}};
    if (follow) {
        out["target"] = support.name;
    }
    return Result::success();
}
} // namespace rtapi
