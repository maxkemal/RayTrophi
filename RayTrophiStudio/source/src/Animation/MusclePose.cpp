#include "Animation/MusclePose.h"
#include "Animation/BodyCage.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace MusclePose {
namespace {
using V = RigMotion::V3;
using Json = nlohmann::json;

void require(bool ok, const std::string& reason) {
    if (!ok) {
        throw std::invalid_argument(reason);
    }
}

double number(const Json& value) {
    require(value.is_number(), "expected_number");
    const double x = value.get<double>();
    require(std::isfinite(x), "nonfinite_number");
    return x;
}

V endpoint(const Json& value, double sign) {
    require(value.is_array() && value.size() == 3, "expected_xyz");
    return {sign * number(value.at(0)), number(value.at(1)), number(value.at(2))};
}

V difference(V a, V b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

double dot(V a, V b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

V transform(const Matrix& m, V p) {
    return {
        m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
        m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
        m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]
    };
}

std::size_t joint(const RigMotion::Rig& rig, std::string name, const std::string& side) {
    for (auto pos = name.find("{side}"); pos != std::string::npos; pos = name.find("{side}")) {
        name.replace(pos, 6, side);
    }
    const int index = rig.index(name);
    require(index >= 0, "missing_attachment " + name);
    return static_cast<std::size_t>(index);
}

double maskAt(V point, V from, V axis, double squared, double radius, double sign) {
    const V local = difference(point, from);
    const double t = std::clamp(dot(local, axis) / squared, 0.0, 1.0);
    const V radial = difference(local, {t * axis.x, t * axis.y, t * axis.z});
    const double r = std::sqrt(dot(radial, radial)) / radius;
    const double falloff = (std::max)(0.0, 1.0 - r * r);
    const double belly = 4.0 * t * (1.0 - t);
    const double side = std::clamp(sign * point.x / .012, 0.0, 1.0);
    return falloff * falloff * belly * belly * side;
}

void checkSchema(const Json& profile) {
    require(profile.at("schema") == "raytrophi.muscle_pose.v1", "unsupported_schema");
    require(profile.at("rig").is_string() && profile.at("rig") != "", "missing_rig");
    const auto& drivers = profile.at("drivers");
    require(drivers.is_array() && !drivers.empty() && drivers.size() <= 64, "driver_count");
}
} // namespace

bool loadProfile(const std::filesystem::path& path, Json& profile, std::string& error) {
    profile = nullptr;
    error.clear();
    try {
        std::ifstream file(path, std::ios::binary);
        require(file.is_open(), "profile_open_failed");
        auto document = Json::parse(file);
        checkSchema(document);
        profile = std::move(document);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

bool Binding::ensureBound(const RigMotion::Rig& rig, const RigBody::Part& part,
                          const Json& body, const Json& profile, Revision revision,
                          std::string& error) {
    if (matches(revision)) {
        error.clear();
        return true;
    }
    return bind(rig, part, body, profile, revision, error);
}

bool Binding::bind(const RigMotion::Rig& rig, const RigBody::Part& part,
                   const Json& body, const Json& profile, Revision revision, std::string& error) {
    error.clear();
    std::string context = "muscle_pose";
    try {
        checkSchema(profile);
        require(profile.at("rig") == body.at("rig"), "rig_mismatch");
        require(!rig.names.empty() && rig.names.size() == rig.rest.size(), "invalid_rig");
        const std::set<std::string> names(rig.names.begin(), rig.names.end());
        require(names.size() == rig.names.size(), "duplicate_joint");
        require(part.name == "Body" && !part.points.empty()
                && part.points.size() == part.normals.size(), "invalid_body");
        for (std::size_t i = 0; i < part.points.size(); ++i) {
            const V p = part.points[i];
            const V n = part.normals[i];
            if (!std::isfinite(dot(p, p)) || !std::isfinite(dot(n, n))) {
                throw std::invalid_argument("invalid_vertex " + std::to_string(i));
            }
        }
        const auto& forms = body.at("muscles");
        require(forms.is_array() && forms.size() <= 512, "invalid_forms");
        Binding next;
        next.boneCount_ = rig.names.size();
        next.revision_ = revision;
        std::map<std::size_t, std::vector<Influence>> rows;
        std::set<std::string> seen;
        for (const auto& driver : profile.at("drivers")) {
            context = "driver " + std::to_string(seen.size());
            const auto name = driver.at("name").get<std::string>();
            require(!name.empty(), "empty_name");
            context = name;
            require(seen.insert(name).second, "duplicate_driver");
            const Json* form = nullptr;
            for (const auto& candidate : forms) {
                if (candidate.contains("name") && candidate.at("name") == name) {
                    require(!form, "duplicate_form");
                    form = &candidate;
                }
            }
            require(form != nullptr, "missing_form");
            const double peak = number(driver.at("peak_mm"));
            const double radius = number(form->at("radius"));
            require(peak > 0 && peak <= 25, "invalid_peak_mm");
            require(radius > 0, "invalid_radius");
            for (double sign : {1.0, -1.0}) {
                const std::string side = sign > 0 ? "left" : "right";
                context = side + " " + name;
                const auto a = joint(rig, driver.at("origin").get<std::string>(), side);
                const auto b = joint(rig, driver.at("insertion").get<std::string>(), side);
                require(a != b, "identical_attachments");
                const V from = endpoint(form->at("from"), sign);
                const V to = endpoint(form->at("to"), sign);
                const V axis = difference(to, from);
                const double squared = dot(axis, axis);
                require(std::isfinite(squared) && squared >= 1e-12, "invalid_length");
                bool covered = false;
                for (std::size_t i = 0; i < part.points.size(); ++i) {
                    const double w = maskAt(part.points[i], from, axis, squared, radius, sign);
                    if (w > 0) {
                        covered = covered || w > 1e-5;
                        rows[i].push_back({next.drivers_.size(), w * peak * .001});
                    }
                }
                require(covered, "empty_mask");
                next.drivers_.push_back({a, b, from, to, std::sqrt(squared)});
                next.labels_.push_back(context);
            }
        }

        // Sorted sparse rows. Normalise once, before signed pose coefficients are applied.
        for (const auto& [index, row] : rows) {
            double total = 0;
            for (const auto& entry : row) {
                total += entry.metres;
            }
            const double divisor = (std::max)(1.0, total / .025);
            for (const auto& entry : row) {
                next.influences_.push_back({entry.driver, entry.metres / divisor});
            }
            next.indices_.push_back(index);
            next.vertices_.push_back({part.points[index], part.normals[index],
                                      next.influences_.size()});
        }
        *this = std::move(next);
        return true;
    } catch (const std::exception& e) {
        *this = Binding{};
        error = context + ": " + e.what();
        return false;
    }
}

bool Binding::matches(Revision revision) const {
    return !drivers_.empty() && revision.rig == revision_.rig && revision.cage == revision_.cage
        && revision.weights == revision_.weights && revision.profile == revision_.profile;
}

bool Binding::evaluate(const std::vector<Matrix>& matrices, Revision revision,
                       Result& result, std::string& error) const {
    error.clear();
    result.coefficients.clear();
    result.points.clear();
    if (!matches(revision)) {
        error = "stale_binding";
        return false;
    }
    if (matrices.size() != boneCount_) {
        error = "bone_count_mismatch";
        return false;
    }
    for (std::size_t i = 0; i < matrices.size(); ++i) {
        for (double value : matrices[i]) {
            if (!std::isfinite(value)) {
                error = "nonfinite_matrix " + std::to_string(i);
                return false;
            }
        }
    }
    result.coefficients.reserve(drivers_.size());
    for (const auto& d : drivers_) {
        const V a = transform(matrices[d.origin], d.from);
        const V b = transform(matrices[d.insertion], d.to);
        const V axis = difference(b, a);
        const double strain = 1.0 - std::sqrt(dot(axis, axis)) / d.length;
        if (!std::isfinite(strain)) {
            error = labels_[result.coefficients.size()] + ": nonfinite_strain";
            result.coefficients.clear();
            return false;
        }
        result.coefficients.push_back(std::tanh(5.0 * strain) * (strain < 0 ? .35 : 1.0));
    }

    result.points.reserve(vertices_.size());
    std::size_t cursor = 0;
    for (const auto& vertex : vertices_) {
        double offset = 0;
        while (cursor < vertex.end) {
            const auto& entry = influences_[cursor++];
            offset += result.coefficients[entry.driver] * entry.metres;
        }
        const V& p = vertex.rest;
        const V& n = vertex.normal;
        result.points.push_back({p.x + n.x * offset, p.y + n.y * offset, p.z + n.z * offset});
    }
    return true;
}

} // namespace MusclePose
