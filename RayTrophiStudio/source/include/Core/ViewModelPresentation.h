#pragma once

#include "Vec3.h"
#include "json.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

class Camera;
struct SceneData;
class Matrix4x4;

namespace AppRuntime {

struct ViewModelShotSocket {
    std::string name;
    Vec3 offset{0.f};
    Vec3 direction{0.f, 0.f, -1.f};
};

struct ViewModelPresentation {
    static constexpr std::size_t maxShotSockets = 8;
    std::optional<Vec3> aim_offset;
    std::vector<ViewModelShotSocket> shot_sockets;
};

struct ViewModelReticle {
    std::string bone;
    float depth_m = 0.6f;
};

// Offsets in units of half the viewport height, positive right and up.
Vec3 viewModelReticleOffset(const SceneData& scene, const std::string& character,
                           const ViewModelReticle& reticle,
                           const Matrix4x4& camera_from_placement, float model_fov_deg);

ViewModelPresentation parseViewModelPresentation(const nlohmann::json& value);
nlohmann::json viewModelPresentationJson(const ViewModelPresentation& presentation);

Vec3 viewModelPresentationOffset(const ViewModelPresentation& presentation,
                                 const Vec3& hip_offset, float aim_blend);
void emitViewModelShotSockets(const ViewModelPresentation& presentation,
                              const Vec3& offset, const Vec3& rotation_deg,
                              const Camera& camera, const std::string& actor);

} // namespace AppRuntime
