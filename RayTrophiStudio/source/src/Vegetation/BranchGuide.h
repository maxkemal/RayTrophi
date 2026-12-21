#pragma once

#include "Vegetation/Recipe.h"
#include "Vegetation/PttGrow.h"
#include "MeshEdit/SplineEvaluationService.h"
#include "MeshEdit/SplineObject.h"
#include "json.hpp"

#include <cmath>
#include <set>
#include <map>

namespace Vegetation {
Recipe meshRecipe(const Recipe& source);
}

namespace Vegetation::Guides {
using Json = nlohmann::json;

inline bool bounded(const Json& n, double lo, double hi) {
    return n.is_number() && n.get<double>() >= lo && n.get<double>() <= hi;
}

inline std::string decodeEdits(const Json& data, std::vector<BranchEdit>& edits) {
    if (!data.is_array() || data.size() > 256) {
        return "expected at most 256 branch edits";
    }
    std::map<std::string, double> cuts;
    for (const auto& row : data) {
        if (!row.is_object() || !row.contains("axis") || !row["axis"].is_string()) {
            return "select an axis returned by axes";
        }
        BranchEdit edit;
        edit.axis = row["axis"].get<std::string>();
        if (edit.axis.size() > 96 || edit.axis.rfind("t/", 0) != 0) {
            return "only branches and forks can be edited";
        }
        if (row.contains("prune")) {
            if (row.size() != 2 + row.count("at") || row["prune"] != true ||
                (row.contains("at") && !bounded(row["at"], 0.02, 0.999))) {
                return "use prune=true with optional cut fraction at (0.02-0.999)";
            }
            edit.prune = true;
            edit.at = row.value("at", 0.0); // legacy whole-branch removal
            if (cuts.count(edit.axis) && edit.at >= cuts.at(edit.axis)) {
                return "new cut must be closer to the base than the previous cut";
            }
            cuts[edit.axis] = edit.at;
        } else {
            if (row.size() != 3 || !row.contains("at") || !bounded(row["at"], 0.05, 1) ||
                !row.contains("delta") || !row["delta"].is_array() || row["delta"].size() != 3) {
                return "bend requires at (0.05-1) and XYZ delta in metres";
            }
            edit.at = row["at"].get<double>();
            for (int k = 0; k < 3; ++k) {
                if (!bounded(row["delta"][k], -100, 100)) {
                    return "expected XYZ delta within +/-100 metres";
                }
                edit.delta[k] = row["delta"][k].get<double>();
            }
        }
        edits.push_back(std::move(edit));
    }
    return {};
}

inline std::string decode(const Json& data, std::vector<BranchSpline>& branches) {
    if (!data.is_array() || data.size() > 24) {
        return "expected up to 24 branches";
    }
    std::set<int> ids;
    for (const auto& item : data) {
        if (!item.is_object() ||
            item.size() != 4 + item.count("parent") + item.count("smooth") + item.count("brush") ||
            !item.contains("id") ||
            !item.contains("attach") || !item.contains("radius") || !item.contains("points")) {
            return "each branch requires id, attach, radius and points";
        }
        if (!item["id"].is_number_integer() || !bounded(item["id"], 1, 1000000) ||
            !ids.insert(item["id"].get<int>()).second) {
            return "use unique integer branch IDs from 1 to 1000000";
        }
        if (!bounded(item["attach"], 0.02, 0.98) || !bounded(item["radius"], 0.002, 1.0)) {
            return "attach must be 0.02-0.98 and radius 0.002-1 metre";
        }
        const auto& points = item["points"];
        if (!points.is_array() || points.size() < 2 || points.size() > 32) {
            return "provide 2-32 samples per branch";
        }
        BranchSpline branch;
        if ((item.contains("parent") && !item["parent"].is_string()) ||
            (item.contains("smooth") && !item["smooth"].is_boolean())) {
            return "expected parent axis ID and boolean smooth";
        }
        branch.parent = item.value("parent", "t");
        branch.smooth = item.value("smooth", false);
        if (item.contains("brush")) {
            const auto& b = item["brush"];
            if (!b.is_object() || b.size() != 6 || !b.contains("width") ||
                !b.contains("taper") || !b.contains("shoots") || !b.contains("reach") ||
                !b.contains("foliage") || !b.contains("variation") ||
                !bounded(b["width"], 0.2, 3) || !bounded(b["taper"], 0.01, 0.8) ||
                !bounded(b["shoots"], 0, 16) || !b["shoots"].is_number_integer() ||
                !bounded(b["reach"], 0.2, 2) || !bounded(b["foliage"], 0, 2) ||
                !bounded(b["variation"], 0, 1000000) || !b["variation"].is_number_integer()) {
                return "brush requires width 0.2-3, taper 0.01-0.8, shoots 0-16, "
                       "reach 0.2-2, foliage 0-2 and variation 0-1000000";
            }
            branch.brush = StrokeBrush{b["width"].get<double>(), b["taper"].get<double>(),
                b["shoots"].get<int>(), b["reach"].get<double>(), b["foliage"].get<double>(),
                b["variation"].get<int>()};
        }
        branch.id = item["id"].get<int>();
        branch.attach = item["attach"].get<double>();
        branch.radius = item["radius"].get<double>();
        for (const auto& point : points) {
            if (!point.is_array() || point.size() != 3 || !bounded(point[0], -100, 100) ||
                !bounded(point[1], -100, 100) || !bounded(point[2], -100, 100)) {
                return "use XYZ offsets in metres within +/-100";
            }
            const auto xyz = point.get<std::array<double, 3>>();
            if (branch.points.empty()) {
                if (xyz != std::array<double, 3>{}) {
                    return "the first offset must be [0,0,0]";
                }
            } else {
                const auto& prev = branch.points.back();
                if (std::hypot(xyz[0] - prev[0], xyz[1] - prev[1], xyz[2] - prev[2]) < 1e-5) {
                    return "remove coincident spline points";
                }
            }
            branch.points.push_back(xyz);
        }
        const auto& tip = branch.points.back();
        if (std::hypot(tip[0], tip[1], tip[2]) < 0.01) {
            return "move the branch tip away from its start";
        }
        branches.push_back(std::move(branch));
    }
    return {};
}

// Snapshot on the editor thread. No spline handles cross the worker boundary.
inline std::string sample(const MeshEdit::SplineObject& guide, Json& points,
                          const Matrix4x4& toTree) {
    const auto& curve = guide.spline;
    if (curve.isClosed || curve.points.size() < 2 ||
        !MeshEdit::SplineEvaluationService::validate(curve)) {
        return "choose a valid open spline with at least two points";
    }
    const auto pose = guide.transform ? guide.transform->getFinal() : Matrix4x4::identity();
    Vec3 base(0.0f);
    points = Json::array();
    for (int i = 0; i <= 24; ++i) {
        const auto hit = MeshEdit::SplineEvaluationService::evaluate(curve, i / 24.0f);
        if (!hit.valid) {
            return "spline evaluation failed";
        }
        if (i == 0) {
            base = hit.position;
        }
        const auto delta = toTree.transform_vector(pose.transform_vector(hit.position - base));
        points.push_back({delta.x, delta.y, delta.z});
    }
    return {};
}

// Duplicate a drawn fork around its parent tangent, including strokes attached
// to its procedural side shoots. IDs are allocated before each descendant.
inline std::string fanOut(Json& next, int id, const Recipe& recipe) {
    using namespace Ptt;
    const auto mesh = meshRecipe(recipe);
    GrowthTopology tree;
    if (!growTree(mesh, tree)) {
        return "Unable to resolve the tree";
    }
    const auto root = "t/manual" + std::to_string(id);
    const auto it = std::find_if(tree.limbs.begin(), tree.limbs.end(),
        [&](const GrowthLimb& limb) { return limb.id == root; });
    if (it == tree.limbs.end() || it->parent < 0) {
        return "Choose an unpruned drawn branch";
    }
    const auto line = woodAxis(mesh, tree, tree.limbs[it->parent]);
    const int rows = woodSegments(mesh, tree.limbs[it->parent]);
    const int k = (std::min)(int(it->attach * rows), int(line.size()) - 2);
    const auto axis = Ptt::Vec3(line[k + 1]).sub(line[k]).normalize();
    if (axis.lengthSq() < 0.5) {
        return "Parent has a collapsed segment";
    }
    const Json original = next.at("branchSplines");
    const Json edits = next.value("branchEdits", Json::array());
    std::set<int> ids;
    for (const auto& item : original) {
        ids.insert(item.at("id").get<int>());
    }
    for (const double angle : {-2 * kPi / 3, 2 * kPi / 3}) {
        std::map<std::string, std::string> copies;
        auto mapped = [&](const std::string& name) {
            const auto slash = name.find('/', 2);
            const auto i = copies.find(name.substr(0, slash));
            if (i == copies.end()) {
                return std::string{};
            }
            return i->second + (slash == std::string::npos ? "" : name.substr(slash));
        };
        auto rotate = [&](Json& p) {
            Ptt::Vec3 a{p[0].get<double>(), p[1].get<double>(), p[2].get<double>()};
            a.applyAxisAngle(axis, angle);
            p = {a.x, a.y, a.z};
        };
        for (auto item : original) {
            const auto old = item.at("id").get<int>();
            if (old != id) {
                const auto parent = mapped(item.value("parent", "t"));
                if (parent.empty()) {
                    continue;
                }
                item["parent"] = parent;
            }
            if (ids.size() >= 24) {
                return "Fan out needs space for two complete copies (24 drawn branches max)";
            }
            int fresh = 1;
            while (ids.count(fresh)) {
                ++fresh;
            }
            ids.insert(fresh);
            copies["t/manual" + std::to_string(old)] = "t/manual" + std::to_string(fresh);
            item["id"] = fresh;
            for (auto& point : item["points"]) {
                rotate(point);
            }
            next["branchSplines"].push_back(std::move(item));
        }
        for (auto e : edits) {
            const auto name = mapped(e.at("axis").get<std::string>());
            if (!name.empty()) {
                e["axis"] = name;
                if (e.contains("delta")) {
                    rotate(e["delta"]);
                }
                next["branchEdits"].push_back(std::move(e));
            }
        }
    }
    return {};
}

} // namespace Vegetation::Guides
