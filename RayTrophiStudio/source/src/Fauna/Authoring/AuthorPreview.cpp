#include "AuthorPreview.h"
#include "RecipeBake.h"
#include "SourceChecks.h"
#include <mutex>

namespace Fauna::Authoring {
using namespace Kit;
using rtapi::Result;

Result buildDraft(const nlohmann::json &json, std::shared_ptr<const Draft> &out, bool quick) {
    try {
        auto next = std::make_shared<Draft>();
        next->quick = quick;
        std::string error;
        if (!parseRecipe(json, next->recipe, error)) {
            return Result::fail(error);
        }
        static std::mutex lock;
        static std::shared_ptr<const Draft> cached;
        const auto canonical = recipeJson(next->recipe);
        {
            std::lock_guard guard(lock);
            if (cached && cached->quick == quick && recipeJson(cached->recipe) == canonical) {
                out = cached;
                return Result::success();
            }
        }
        for (auto *family : families()) {
            if (family->plan() != next->recipe.plan) {
                continue;
            }
            auto plain = next->recipe;
            if (!resolveMix(*family, plain, error)) {
                return Result::fail(error);
            }
            const bool built = buildRecipeSurface(*family, plain, quick, next->source, error);
            if (!built ||
                !checkSource(next->source, plain.plan, error)) {
                return Result::fail(error);
            }
            std::lock_guard guard(lock);
            cached = next;
            out = std::move(next);
            return Result::success();
        }
        return Result::fail("recipe.plan: unavailable");
    } catch (const std::exception &ex) {
        return Result::fail(ex.what());
    }
}

namespace {
struct Basis {
    Point p{}, x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};
    Point apply(Point v) const {
        return x * v.x + y * v.y + z * v.z;
    }
    Basis child(const float *t, const float *q, const float *scale) const {
        const Point axis{q[0], q[1], q[2]};
        auto rotate = [&](Point v) {
            const Point twice = cross(axis, v) * 2;
            return apply(v + twice * q[3] + cross(axis, twice));
        };
        return {p + apply({t[0], t[1], t[2]}), rotate({scale[0], 0, 0}), rotate({0, scale[1], 0}),
                rotate({0, 0, scale[2]})};
    }
};
} // namespace

Result previewFrame(const Draft &draft, unsigned level, const std::string &name, unsigned frame,
                    float yaw, std::vector<PreviewFace> &faces, float elevation) {
    const auto &s = draft.source;
    const auto it = std::find_if(s.clips.begin(), s.clips.end(), [&](const ClipTrack &track) {
        return name == clipNames[size_t(track.clip)];
    });
    if (it == s.clips.end() || frame >= it->frames || level >= 3 || !std::isfinite(yaw)) {
        return Result::fail("preview: invalid clip, frame, level or yaw");
    }
    const auto &mesh = s.levels[level];
    const Basis identity;
    const float scale[]{1, 1, 1};
    std::vector<Basis> restPose, posed;
    for (size_t i = 0; i < s.joints.size(); ++i) {
        const auto &j = s.joints[i];
        const auto &p = it->poses[frame * s.joints.size() + i];
        restPose.push_back(
            (j.parent < 0 ? identity : restPose[j.parent]).child(j.position, j.rotation, scale));
        posed.push_back(
            (j.parent < 0 ? identity : posed[j.parent]).child(p.position, p.rotation, p.scale));
    }
    const float sn = std::sin(yaw), cs = std::cos(yaw);
    const float se = std::sin(elevation), ce = std::cos(elevation);
    std::vector<Point> vertices;
    vertices.reserve(mesh.vertices.size());
    for (const auto &v : mesh.vertices) {
        Point p{};
        for (unsigned k = 0; k < 4; ++k) {
            if (!v.weight[k]) {
                continue;
            }
            const auto j = v.joint[k];
            const auto &r = restPose[j];
            const auto d = Point{v.position[0], v.position[1], v.position[2]} - r.p;
            p = p + (posed[j].p + posed[j].apply({dot(r.x, d), dot(r.y, d), dot(r.z, d)})) *
                        v.weight[k];
        }
        const float depth = cs * p.z - sn * p.x;
        vertices.push_back(
            {cs * p.x + sn * p.z, ce * p.y - se * depth, se * p.y + ce * depth});
    }
    faces.clear();
    faces.reserve(mesh.indices.size() / 3);
    for (const auto &slice : mesh.slices) {
        const auto &mat = s.materials[slice.material];
        for (unsigned i = slice.first; i < slice.first + slice.count; i += 3) {
            const auto *idx = mesh.indices.data() + i;
            const auto a = vertices[idx[0]], b = vertices[idx[1]], c = vertices[idx[2]];
            const auto normal = unit(cross(b - a, c - a));
            const float light = .53f + .47f * (std::max)(0.f, dot(normal, {-.35f, .8f, .47f}));
            std::array<float, 3> colour{};
            const uint8_t *texel = nullptr;
            if (mat.image >= 0) {
                const auto &image = s.images[mat.image];
                auto coord = [&](unsigned channel, unsigned size) {
                    float v = 0;
                    for (int k = 0; k < 3; ++k) {
                        v += mesh.vertices[idx[k]].uv[channel] / 3;
                    }
                    return (std::min)(size - 1, unsigned(std::clamp(v, 0.f, 1.f) * size));
                };
                texel = image.rgba.data() +
                        4 * (coord(0, image.width) + image.width * coord(1, image.height));
                if (mat.clear && texel[3] < 32) {
                    continue;
                }
            }
            for (int k = 0; k < 3; ++k) {
                colour[k] = std::sqrt(mat.colour[k]) * light * (texel ? texel[k] / 255.f : 1.f);
            }
            const auto& v = mesh.vertices[idx[0]];
            const auto strongest = std::max_element(v.weight, v.weight + 4) - v.weight;
            faces.push_back({a, b, c, colour, v.joint[strongest]});
        }
    }
    std::stable_sort(faces.begin(), faces.end(), [](const auto &a, const auto &b) {
        return a.a.z + a.b.z + a.c.z < b.a.z + b.b.z + b.c.z;
    });
    return Result::success();
}

Result previewOverlay(const Draft &draft, const std::string &name, unsigned frame, float yaw,
                      std::vector<PreviewBone> &bones, PreviewMetrics &metrics, float elevation) {
    const auto &s = draft.source;
    const auto it = std::find_if(s.clips.begin(), s.clips.end(), [&](const ClipTrack &track) {
        return name == clipNames[size_t(track.clip)];
    });
    if (it == s.clips.end() || frame >= it->frames || !std::isfinite(yaw)) {
        return Result::fail("previewOverlay: invalid clip, frame or yaw");
    }
    const Basis identity;
    std::vector<Basis> posed;
    posed.reserve(s.joints.size());
    for (size_t i = 0; i < s.joints.size(); ++i) {
        const auto &j = s.joints[i];
        const auto &p = it->poses[frame * s.joints.size() + i];
        posed.push_back(
            (j.parent < 0 ? identity : posed[j.parent]).child(p.position, p.rotation, p.scale));
    }
    const float sn = std::sin(yaw), cs = std::cos(yaw);
    const float se = std::sin(elevation), ce = std::cos(elevation);
    auto project3 = [&](Point p) -> Point {
        const float depth = cs * p.z - sn * p.x;
        return {cs * p.x + sn * p.z, ce * p.y - se * depth, se * p.y + ce * depth};
    };
    bones.clear();
    bones.reserve(s.joints.size());
    for (size_t i = 0; i < s.joints.size(); ++i) {
        const auto parent = s.joints[i].parent;
        if (parent < 0 || size_t(parent) >= posed.size()) {
            continue;
        }
        bones.push_back({project3(posed[parent].p), project3(posed[i].p), s.joints[i].role});
    }
    metrics = {};
    const auto &verts = s.levels[0].vertices;
    if (!verts.empty()) {
        float lo[3]{verts[0].position[0], verts[0].position[1], verts[0].position[2]};
        float hi[3]{lo[0], lo[1], lo[2]};
        for (const auto &v : verts) {
            for (int k = 0; k < 3; ++k) {
                lo[k] = (std::min)(lo[k], v.position[k]);
                hi[k] = (std::max)(hi[k], v.position[k]);
            }
        }
        metrics.widthM = hi[0] - lo[0];
        metrics.heightM = hi[1] - lo[1];
        metrics.lengthM = hi[2] - lo[2];
    }
    float slipM = 0.f;
    std::string err;
    if (measureSlip(s, slipM, err)) {
        metrics.footSlipMm = slipM * 1000.f;
    } else {
        metrics.footSlipMm = -1.f;
    }
    return Result::success();
}
} // namespace Fauna::Authoring
