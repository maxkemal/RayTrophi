#pragma once

#include "Vec3.h"
#include "json.hpp"

#include <string>

class Camera;

namespace RayTrophiSim::JoltIntegration {
class JoltWorld;
}

namespace AppRuntime {

enum class AimDofFocusMode {
    Raycast,
    Fixed
};

// Depth-of-field parameters engaged smoothly while aiming down sights.
struct AimDofConfig {
    bool enabled = false;
    float aperture = 0.035f;
    AimDofFocusMode focus_mode = AimDofFocusMode::Raycast;
    float focus_dist = 8.0f;
    float min_focus_dist = 0.5f;
    float max_focus_dist = 60.0f;
    float focus_smooth_s = 0.08f;
    float near_sharp_m = 0.0f;
};

// Parses an optional `aim.dof` JSON object into `out`. Returns false and populates `error` on
// invalid types or out-of-range scalars.
bool parseAimDofConfig(const nlohmann::json& value, AimDofConfig& out, std::string* error);

// Serializes `config` to its canonical JSON representation.
nlohmann::json aimDofConfigJson(const AimDofConfig& config);

// Runtime state machine that drives camera DoF during ADS and restores the baseline camera
// settings cleanly when un-aimed.
class AimDofState {
public:
    void capture(const Camera& camera);
    void reset();

    bool update(const AimDofConfig& config,
                float aim_blend,
                float dt,
                const Vec3& eye,
                const Vec3& target,
                const RayTrophiSim::JoltIntegration::JoltWorld* world,
                Camera& camera);

    bool active() const { return active_; }
    float focusDist() const { return current_focus_dist_; }

private:
    bool captured_ = false;
    bool active_ = false;
    bool base_dof_ = false;
    float base_aperture_ = 0.0f;
    float base_focus_dist_ = 10.0f;
    float base_near_sharp_m_ = 0.0f;
    float current_focus_dist_ = 10.0f;
};

} // namespace AppRuntime
