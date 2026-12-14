#include "Core/AimDof.h"

#include "Camera.h"
#include "../Physics/Jolt/JoltWorld.h"

#include <algorithm>
#include <cmath>

namespace AppRuntime {
namespace {

bool readFloat(const nlohmann::json& obj,
               const char* key,
               float& out,
               float min_val,
               float max_val,
               std::string* error) {
    const auto it = obj.find(key);
    if (it == obj.end()) {
        return true;
    }
    if (!it->is_number()) {
        if (error) {
            *error = std::string("aim.dof.") + key + " must be a number";
        }
        return false;
    }
    const double raw = it->get<double>();
    if (!std::isfinite(raw) || raw < min_val || raw > max_val) {
        if (error) {
            *error = std::string("aim.dof.") + key + " out of range";
        }
        return false;
    }
    out = static_cast<float>(raw);
    return true;
}

float clampFocusDist(float dist, const AimDofConfig& config) {
    const float lo = (std::max)(0.05f, config.min_focus_dist);
    const float hi = (std::max)(lo, config.max_focus_dist);
    return std::clamp(dist, lo, hi);
}

} // namespace

bool parseAimDofConfig(const nlohmann::json& value, AimDofConfig& out, std::string* error) {
    if (value.is_null()) {
        return true;
    }
    if (!value.is_object()) {
        if (error) {
            *error = "aim.dof must be an object";
        }
        return false;
    }
    if (const auto it = value.find("enabled"); it != value.end()) {
        if (!it->is_boolean()) {
            if (error) {
                *error = "aim.dof.enabled must be a boolean";
            }
            return false;
        }
        out.enabled = it->get<bool>();
    }
    if (!readFloat(value, "aperture", out.aperture, 0.0f, 10.0f, error)) {
        return false;
    }
    if (const auto it = value.find("focus_mode"); it != value.end()) {
        if (!it->is_string()) {
            if (error) {
                *error = "aim.dof.focus_mode must be 'raycast' or 'fixed'";
            }
            return false;
        }
        const std::string mode = it->get<std::string>();
        if (mode == "raycast") {
            out.focus_mode = AimDofFocusMode::Raycast;
        } else if (mode == "fixed") {
            out.focus_mode = AimDofFocusMode::Fixed;
        } else {
            if (error) {
                *error = "aim.dof.focus_mode must be 'raycast' or 'fixed'";
            }
            return false;
        }
    }
    if (!readFloat(value, "min_focus_dist", out.min_focus_dist, 0.05f, 1000.0f, error)) {
        return false;
    }
    if (!readFloat(value, "max_focus_dist", out.max_focus_dist,
                   out.min_focus_dist, 5000.0f, error)) {
        return false;
    }
    if (!readFloat(value, "focus_dist", out.focus_dist,
                   out.min_focus_dist, out.max_focus_dist, error)) {
        return false;
    }
    if (!readFloat(value, "focus_smooth_s", out.focus_smooth_s, 0.0f, 5.0f, error)) {
        return false;
    }
    if (!readFloat(value, "near_sharp_m", out.near_sharp_m, 0.0f, 0.5f, error)) {
        return false;
    }
    return true;
}

nlohmann::json aimDofConfigJson(const AimDofConfig& config) {
    return {
        {"enabled", config.enabled},
        {"aperture", config.aperture},
        {"focus_mode", config.focus_mode == AimDofFocusMode::Raycast ? "raycast" : "fixed"},
        {"focus_dist", config.focus_dist},
        {"min_focus_dist", config.min_focus_dist},
        {"max_focus_dist", config.max_focus_dist},
        {"focus_smooth_s", config.focus_smooth_s},
        {"near_sharp_m", config.near_sharp_m}
    };
}

void AimDofState::capture(const Camera& camera) {
    base_dof_ = camera.depth_of_field;
    base_aperture_ = camera.aperture;
    base_focus_dist_ = camera.focus_dist;
    base_near_sharp_m_ = camera.dof_near_sharp_m;
    current_focus_dist_ = base_focus_dist_;
    captured_ = true;
    active_ = false;
}

void AimDofState::reset() {
    captured_ = false;
    active_ = false;
    base_dof_ = false;
    base_aperture_ = 0.0f;
    base_focus_dist_ = 10.0f;
    base_near_sharp_m_ = 0.0f;
    current_focus_dist_ = 10.0f;
}

bool AimDofState::update(const AimDofConfig& config,
                         float aim_blend,
                         float dt,
                         const Vec3& eye,
                         const Vec3& target,
                         const RayTrophiSim::JoltIntegration::JoltWorld* world,
                         Camera& camera) {
    if (!config.enabled || !captured_) {
        return false;
    }

    if (aim_blend <= 1.0e-4f) {
        if (!active_) {
            return false;
        }
        camera.depth_of_field = base_dof_;
        camera.aperture = base_aperture_;
        camera.focus_dist = base_focus_dist_;
        camera.dof_near_sharp_m = base_near_sharp_m_;
        camera.markDirty();
        current_focus_dist_ = base_focus_dist_;
        active_ = false;
        return true;
    }

    const float clamped_blend = std::clamp(aim_blend, 0.0f, 1.0f);
    const float t = clamped_blend * clamped_blend * (3.0f - 2.0f * clamped_blend);

    float desired_focus = clampFocusDist(config.focus_dist, config);
    if (config.focus_mode == AimDofFocusMode::Raycast && world != nullptr) {
        const Vec3 delta = target - eye;
        if (delta.length_squared() > 1.0e-6f) {
            RayTrophiSim::JoltIntegration::RaycastHit hit;
            const Vec3 dir = delta.normalize();
            if (world->raycast(eye, dir, config.max_focus_dist, hit)) {
                desired_focus = clampFocusDist(hit.distance, config);
            } else {
                desired_focus = clampFocusDist(config.max_focus_dist, config);
            }
        }
    }

    if (!active_ || config.focus_smooth_s <= 1.0e-4f || dt <= 0.0f) {
        current_focus_dist_ = desired_focus;
    } else {
        const float alpha = 1.0f - std::exp(-dt / config.focus_smooth_s);
        current_focus_dist_ += (desired_focus - current_focus_dist_) * alpha;
    }

    const float base_ap = base_dof_ ? base_aperture_ : 0.0f;
    const float new_ap = base_ap + (config.aperture - base_ap) * t;
    const bool changed = !camera.depth_of_field ||
                         std::abs(camera.aperture - new_ap) > 1.0e-5f ||
                         camera.dof_near_sharp_m != config.near_sharp_m ||
                         std::abs(camera.focus_dist - current_focus_dist_) > 1.0e-4f;

    camera.depth_of_field = true;
    camera.aperture = new_ap;
    camera.focus_dist = current_focus_dist_;
    camera.dof_near_sharp_m = config.near_sharp_m;
    active_ = true;
    if (changed) {
        camera.markDirty();
    }
    return changed;
}

} // namespace AppRuntime
