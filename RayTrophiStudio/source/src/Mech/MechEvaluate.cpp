#include "Mech/MechRig.h"
#include <algorithm>
#include <cmath>
#include <numbers>

namespace Mech {
namespace {
constexpr double tau = 2. * std::numbers::pi;

double read(const Channels &values, const std::string &key, double fallback = 0.) {
    const auto it = values.find(key);
    return it == values.end() ? fallback : it->second;
}

double wrap(double angle) {
    angle = std::fmod(angle, tau);
    return angle < 0. ? angle + tau : angle;
}

Matrix4x4 rotate(Vec3 axis, double angle) {
    axis = axis * (1.f / axis.length());
    const float a[] = {axis.x, axis.y, axis.z};
    const auto c = static_cast<float>(std::cos(angle));
    const auto s = static_cast<float>(std::sin(angle));
    auto result = Matrix4x4::identity();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            result.m[i][j] = (1.f - c) * a[i] * a[j];
            if (i == j) {
                result.m[i][j] += c;
            } else {
                result.m[i][j] += (j == (i + 1) % 3 ? -s : s) * a[3 - i - j];
            }
        }
    }
    return result;
}

const Part &wheelPart(const Definition &rig, const Wheel &wheel) {
    return *std::find_if(rig.parts.begin(), rig.parts.end(),
                         [&](const Part &p) { return p.id == wheel.part; });
}
} // namespace

Json saveState(const State &state) {
    return {{"values", state.values},     {"derived", state.derived}, {"visible", state.visible},
            {"distance", state.distance}, {"pitch", state.pitch},     {"roll", state.roll}};
}

bool loadState(const Json &json, State &out, std::string &error) {
    try {
        State next;
        if (!json.is_object() || json.size() != 6) {
            throw std::invalid_argument("state fields");
        }
        json.at("values").get_to(next.values);
        json.at("derived").get_to(next.derived);
        json.at("visible").get_to(next.visible);
        json.at("distance").get_to(next.distance);
        json.at("pitch").get_to(next.pitch);
        json.at("roll").get_to(next.roll);
        for (const auto *map : {&next.values, &next.derived}) {
            for (const auto &[key, value] : *map) {
                if (!std::isfinite(value)) {
                    throw std::invalid_argument(key);
                }
            }
        }
        if (!std::isfinite(next.distance) || !std::isfinite(next.pitch) ||
            !std::isfinite(next.roll)) {
            throw std::invalid_argument("non-finite state");
        }
        out = std::move(next);
        return true;
    } catch (const std::exception &e) {
        error = std::string("invalid mechanical state: ") + e.what();
        return false;
    }
}

Pose evaluate(const Definition &rig, const Channels &channels, State &state, double dt,
              double signedDistance, const std::vector<double> &compression) {
    Pose result;
    state.distance += signedDistance;
    double front = -1e9, rear = 1e9;
    for (const auto &w : rig.wheels) {
        const double z = wheelPart(rig, w).pivot.z;
        front = std::max(front, z);
        rear = std::min(rear, z);
    }
    const double base = front - rear;
    const double steering = .6 * std::clamp(read(channels, "steer"), -1., 1.);
    double x = 0., z = 0., y = 0., xx = 0., zz = 0., xy = 0., zy = 0., xz = 0.;
    for (size_t i = 0; i < rig.wheels.size(); ++i) {
        const auto &w = rig.wheels[i];
        const auto &part = wheelPart(rig, w);
        const auto &p = part.pivot;
        const auto prefix = "wheel." + std::to_string(i) + ".";
        const double angle = steering * w.steer;
        const double turn = std::tan(angle);
        const double steer = base > .001 ? std::atan2(base * turn, base - p.x * turn) : angle;
        const double travel = i < compression.size()
                                  ? std::clamp(compression[i], -w.travel, w.travel)
                                  : read(state.derived, prefix + "travel");
        auto &spin = state.derived[prefix + "spin"];
        spin = wrap(spin + signedDistance / w.radius);
        state.derived[prefix + "steer"] = steer;
        state.derived[prefix + "travel"] = travel;
        x += p.x;
        z += p.z;
        y += travel;
        xx += p.x * p.x;
        zz += p.z * p.z;
        xz += p.x * p.z;
        xy += p.x * travel;
        zy += p.z * travel;
    }
    const double n = static_cast<double>(rig.wheels.size());
    if (n > 1.) {
        xx -= x * x / n;
        zz -= z * z / n;
        xz -= x * z / n;
        xy -= x * y / n;
        zy -= z * y / n;
        const double determinant = xx * zz - xz * xz;
        state.pitch = -std::atan(determinant > 1e-9 ? (zy * xx - xy * xz) / determinant
                                                    : (zz > 1e-9 ? zy / zz : 0.));
        state.roll = std::atan(determinant > 1e-9 ? (xy * zz - zy * xz) / determinant
                                                  : (xx > 1e-9 ? xy / xx : 0.));
    }
    result.tilt = Matrix4x4::rotationZ(static_cast<float>(state.roll)) *
                  Matrix4x4::rotationX(static_cast<float>(state.pitch));
    for (const auto &part : rig.parts) {
        auto &value = state.values[part.id];
        const auto wheel = std::find_if(rig.wheels.begin(), rig.wheels.end(),
                                        [&](const Wheel &w) { return w.part == part.id; });
        const double input = read(state.derived, part.channel, read(channels, part.channel));
        double target = input * part.scale + part.offset;
        if (part.in_max > part.in_min) {
            const double t = std::clamp((input - part.in_min) / (part.in_max - part.in_min), 0., 1.);
            target = part.min + t * (part.max - part.min);
        }
        auto rotation = Matrix4x4::identity();
        Vec3 translation(0.f);
        double increment = 0.;
        if (wheel != rig.wheels.end()) {
            const auto prefix = "wheel." + std::to_string(wheel - rig.wheels.begin()) + ".";
            value = state.derived.at(prefix + "spin");
            increment = signedDistance / wheel->radius;
            rotation = Matrix4x4::rotationY(static_cast<float>(state.derived.at(prefix + "steer")));
            translation.y = static_cast<float>(state.derived.at(prefix + "travel"));
        } else if (part.joint == "spin") {
            increment = target * dt;
            if (part.channel.ends_with(".rpm")) {
                increment *= tau / 60.;
            }
            value = wrap(value + increment);
        } else if (part.joint != "fixed") {
            const double goal = std::clamp(target, part.min, part.max);
            if (part.smooth > 0. && dt > 0.) {
                const double alpha = 1. - std::exp(-dt / part.smooth);
                value += (goal - value) * alpha;
            } else {
                const double limit = part.rate * dt;
                value += part.rate > 0. ? std::clamp(goal - value, -limit, limit) : goal - value;
            }
        }
        if (part.joint == "slider") {
            translation = part.axis * (static_cast<float>(value) / part.axis.length());
        } else if (part.joint != "fixed") {
            rotation = rotation * rotate(part.axis, value);
        }
        if (!part.blur_part.empty() && (dt > 0. || !state.visible.count(part.id))) {
            const bool blurred = std::abs(increment) > tau * .5;
            state.visible[part.id] = !blurred;
            state.visible[part.blur_part] = blurred;
        }
        result.local[part.id] = Matrix4x4::translation(part.pivot + translation) * rotation *
                                Matrix4x4::translation(part.pivot * -1.f);
    }
    return result;
}
} // namespace Mech
