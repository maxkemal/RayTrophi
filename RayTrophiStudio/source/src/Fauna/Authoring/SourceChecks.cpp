#include "SourceChecks.h"
#include "AuthoringKit.h"
#include <algorithm>
#include <cmath>
#include <set>

namespace Fauna::Authoring {
namespace {
bool finiteValues(const auto &values) {
    for (float n : values) {
        if (!std::isfinite(n)) {
            return false;
        }
    }
    return true;
}

bool normalized(const auto &values) {
    float sum = 0;
    for (float n : values) {
        sum += n * n;
    }
    return std::abs(sum - 1.f) <= 0.002f;
}

bool inRange(float n) {
    return n >= 0 && n <= 1;
}

bool samePose(const JointPose &a, const JointPose &b) {
    return std::equal(a.position, a.position + 3, b.position) &&
           std::equal(a.rotation, a.rotation + 4, b.rotation) &&
           std::equal(a.scale, a.scale + 3, b.scale);
}

Kit::Point jointOrigin(const CreatureSource& source, const ClipTrack& clip,
                       size_t frame, int joint) {
    Kit::Point point{};
    for (int j = joint; j >= 0; j = source.joints[j].parent) {
        const auto& pose = clip.poses[frame * source.joints.size() + size_t(j)];
        point = {point.x * pose.scale[0], point.y * pose.scale[1], point.z * pose.scale[2]};
        const auto* q = pose.rotation;
        const Kit::Point axis{q[0], q[1], q[2]};
        const auto twice = cross(axis, point) * 2;
        point = point + twice * q[3] + cross(axis, twice);
        point = point + Kit::Point{pose.position[0], pose.position[1], pose.position[2]};
    }
    return point;
}

bool contacts(const CreatureSource& source, const ClipTrack& clip, float& slip, std::string& error) {
    bool any = false;
    for (size_t j = 0; j < source.joints.size(); ++j) {
        const auto& role = source.joints[j].role;
        if (!role.ends_with(".tarsus") && !role.ends_with(".paw") && !role.ends_with(".toe")) {
            continue;
        }
        any = true;
        std::vector<Kit::Point> path;
        size_t start = 0;
        for (size_t frame = 0; frame < clip.frames; ++frame) {
            const auto p = jointOrigin(source, clip, frame, int(j));
            if (!std::isfinite(dot(p, p)) || p.y < -0.005f) {
                error = "clips.ground." + role;
                return false;
            }
            if (p.y > 0.0001f) {
                start = frame;
            }
            path.push_back(p);
        }
        // Start in swing so a planted interval crossing frame zero is tested as one.
        Kit::Point anchor{};
        bool planted = false;
        bool measured = false;
        for (size_t k = 0; k <= path.size(); ++k) {
            auto p = path[(start + k) % path.size()];
            if (p.y > 0.0001f) {
                planted = false;
                continue;
            }
            p.z += clip.strideM * (float(k) / clip.frames);
            if (!planted) {
                anchor = p;
                planted = true;
            } else {
                measured = true;
                const auto d = p - anchor;
                slip = (std::max)(slip, std::sqrt(dot(d,d)));
                if (dot(d, d) > 0.005f * 0.005f) {
                    error = "clips.slip." + role;
                    return false;
                }
            }
        }
        if (!measured) {
            error = "clips.contact." + role;
            return false;
        }
    }
    if (!any) {
        error = "clips.contact: expected paw, toe or tarsus role";
    }
    return any;
}
} // namespace

bool checkStructure(const CreatureSource &s, std::string &error) {
    auto fail = [&](std::string reason) {
        error = std::move(reason);
        return false;
    };
    if (s.joints.empty() || s.joints.size() > 65536) {
        return fail("joints.count");
    }
    std::set<std::string> names;
    for (size_t i = 0; i < s.joints.size(); ++i) {
        const auto &j = s.joints[i];
        if (j.name.empty() || !names.insert(j.name).second || j.parent < (i ? 0 : -1) ||
            j.parent >= int(i) || !finiteValues(j.position) || !normalized(j.rotation)) {
            return fail("joints[" + std::to_string(i) + "]");
        }
    }
    for (const auto &img : s.images) {
        if (!img.width || !img.height || img.width > 2048 || img.height > 2048 ||
            img.rgba.size() != img.width * img.height * 4u) {
            return fail("images.rgba");
        }
    }
    for (const auto &m : s.materials) {
        if (m.image < -1 || (m.image >= 0 && size_t(m.image) >= s.images.size()) ||
            !inRange(m.roughness) || !std::all_of(m.colour, m.colour + 4, inRange)) {
            return fail("materials." + m.name);
        }
    }
    for (const auto &level : s.levels) {
        if (level.vertices.empty() || level.indices.empty() || level.indices.size() > 48000) {
            return fail("levels.geometry");
        }
        size_t first = 0;
        for (const auto &part : level.slices) {
            if (part.first != first || !part.count || part.count % 3 ||
                part.material >= s.materials.size() || part.count > level.indices.size() - first) {
                return fail("levels.slices");
            }
            first += part.count;
        }
        if (first != level.indices.size()) {
            return fail("levels.slices.coverage");
        }
        for (auto index : level.indices) {
            if (index >= level.vertices.size()) {
                return fail("levels.indices");
            }
        }
        for (const auto &v : level.vertices) {
            if (!finiteValues(v.position) || !normalized(v.normal) || !finiteValues(v.uv) ||
                !std::isfinite(v.furMetres) || v.furMetres < 0 || !inRange(v.lightThrough)) {
                return fail("levels.vertices");
            }
            float total = 0;
            for (size_t k = 0; k < 4; ++k) {
                if (!inRange(v.weight[k]) || v.joint[k] >= s.joints.size()) {
                    return fail("levels.vertices.joint/weight");
                }
                total += v.weight[k];
            }
            if (std::abs(total - 1) > 0.0001f) {
                return fail("levels.vertices.weight.sum");
            }
        }
    }
    std::set<Clip> found;
    for (const auto &c : s.clips) {
        if (c.clip >= Clip::Count || !found.insert(c.clip).second || !c.frames ||
            c.frames > 65536 || c.poses.size() != size_t(c.frames) * s.joints.size() ||
            !(c.seconds > 0 && c.seconds <= 3600) || !std::isfinite(c.strideM) || c.strideM < 0) {
            return fail("clips.track");
        }
        if ((c.clip == Clip::Walk || c.clip == Clip::Run) && !(c.strideM > 0)) {
            return fail("clips.strideM");
        }
        for (const auto &p : c.poses) {
            if (!finiteValues(p.position) || !normalized(p.rotation) || !finiteValues(p.scale) ||
                !(p.scale[0] > 0 && p.scale[1] > 0 && p.scale[2] > 0)) {
                return fail("clips.poses");
            }
        }
        if (c.frames > 1 && std::equal(c.poses.begin(), c.poses.begin() + s.joints.size(),
                                       c.poses.end() - s.joints.size(), samePose)) {
            return fail("clips.duplicate_loop_end");
        }
    }
    if (!found.contains(Clip::Idle)) {
        return fail("clips.idle");
    }
    error.clear();
    return true;
}

bool measureSlip(const CreatureSource& s, float& slip, std::string& error) {
    slip = 0;
    for (const auto& clip : s.clips) {
        if ((clip.clip == Clip::Walk || clip.clip == Clip::Run) && !contacts(s, clip, slip, error)) {
            return false;
        }
    }
    return true;
}

bool checkSource(const CreatureSource &s, BodyPlan plan, std::string &error) {
    if (!checkStructure(s, error)) {
        return false;
    }
    if (plan >= BodyPlan::Count) {
        error = "plan";
        return false;
    }
    float slip = 0;
    if (!measureSlip(s, slip, error)) {
        return false;
    }
    constexpr unsigned budgets[][3] = {
        {8500, 700, 80}, {4000, 600, 60}, {16000, 5000, 1500}, {15000, 1100, 60}};
    const auto &limits =
        budgets[plan <= BodyPlan::Bird ? size_t(plan) : size_t(BodyPlan::Quadruped)];
    for (size_t i = 0; i < 3; ++i) {
        if (s.levels[i].indices.size() / 3 > limits[i]) {
            error = "levels[" + std::to_string(i) + "].triangles";
            return false;
        }
    }
    if (plan == BodyPlan::Bird || plan == BodyPlan::Fish) {
        const auto required = plan == BodyPlan::Bird ? Clip::Fly : Clip::Swim;
        if (std::none_of(s.clips.begin(), s.clips.end(),
                         [&](const ClipTrack &c) { return c.clip == required; })) {
            error = std::string("clips.") + clipNames[size_t(required)];
            return false;
        }
    }
    if (plan == BodyPlan::Quadruped || plan == BodyPlan::Bird) {
        const auto &level = s.levels.front();
        float ground = level.vertices[level.indices.front()].position[1];
        for (auto index : level.indices) {
            ground = (std::min)(ground, level.vertices[index].position[1]);
        }
        if (std::abs(ground) > 0.005f) {
            error = "levels[0].ground";
            return false;
        }
    }
    return true;
}

} // namespace Fauna::Authoring
