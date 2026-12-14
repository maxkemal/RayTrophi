#include "Core/ViewModelPresentation.h"
#include "Core/PlayerCharacterController.h"

#include "Animation/RigView.h"
#include "Camera.h"
#include "Game/GameEvents.h"
#include "Matrix4x4.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace AppRuntime {
namespace {

using json = nlohmann::json;

[[noreturn]] void invalid(const std::string& message) {
    throw std::invalid_argument("character_controller: view_model.presentation." + message);
}

void checkKeys(const json& value, std::initializer_list<std::string_view> keys,
               const char* field) {
    if (!value.is_object()) {
        invalid(std::string(field) + " must be an object");
    }
    for (auto it = value.begin(); it != value.end(); ++it) {
        if (std::find(keys.begin(), keys.end(), it.key()) == keys.end()) {
            invalid("unknown field " + it.key());
        }
    }
}

Vec3 readVector(const json& value, const char* key, float limit) {
    if (!value.is_array() || value.size() != 3) {
        invalid(std::string(key) + " must contain three numbers");
    }
    Vec3 result(0.f);
    for (int axis = 0; axis < 3; ++axis) {
        if (!value[axis].is_number()) {
            invalid(std::string(key) + " must contain three numbers");
        }
        const float component = value[axis].get<float>();
        if (!std::isfinite(component) || std::abs(component) > limit) {
            invalid(std::string(key) + " component outside allowed range");
        }
        result[axis] = component;
    }
    return result;
}

json encodeVector(const Vec3& value) {
    return {value.x, value.y, value.z};
}

bool validName(std::string_view name) {
    return !name.empty() && name.size() <= 32 &&
           std::all_of(name.begin(), name.end(), [](char ch) {
               return (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_';
           });
}

Vec3 orientToCamera(const Camera& camera, const Vec3& local) {
    return camera.u * local.x + camera.v * local.y + camera.w * local.z;
}

} // namespace

Vec3 viewModelReticleOffset(const SceneData& scene, const std::string& character,
                           const ViewModelReticle& reticle,
                           const Matrix4x4& camera_from_placement, float model_fov_deg) {
    const auto rig = std::find_if(scene.importedModelContexts.begin(),
                                  scene.importedModelContexts.end(), [&](const auto& ctx) {
        return ctx.importName == character;
    });
    if (rig == scene.importedModelContexts.end() || model_fov_deg <= 0.f) {
        return Vec3(0.f);
    }
    const auto pose = rig->rigJointGlobals.find(reticle.bone);
    const auto rest = std::find_if(rig->skeletonNodes.begin(), rig->skeletonNodes.end(),
                                   [&](const auto& node) { return node.name == reticle.bone; });
    Matrix4x4 model_placement;
    std::string error;
    if (pose == rig->rigJointGlobals.end() || rest == rig->skeletonNodes.end() ||
        !RigAuthoring::rigScenePlacement(scene, character, model_placement, error)) {
        return Vec3(0.f);
    }
    const Vec3 joint_shift = pose->second.transform_point(Vec3(0.f)) -
                            rest->globalBindTransform.transform_point(Vec3(0.f));
    const Vec3 camera_shift =
        (camera_from_placement * model_placement).transform_vector(joint_shift);
    constexpr float half_radians = 0.00872664626f;
    const float half_height = reticle.depth_m * std::tan(model_fov_deg * half_radians);
    constexpr float limit = 0.04f;
    if (!std::isfinite(camera_shift.x) || !std::isfinite(camera_shift.y) || half_height <= 0.f) {
        return Vec3(0.f);
    }
    return Vec3(std::clamp(camera_shift.x / half_height, -limit, limit),
                std::clamp(camera_shift.y / half_height, -limit, limit), 0.f);
}

void PlayerCharacterController::updateViewModelReticle(const Camera& camera) {
    reticle_offset_ = Vec3(0.f);
    const auto& vm = config_.first_person.view_model;
    if (!scene_ || vm.reticle.bone.empty() || !view_model_anim_.idlePose()) {
        return;
    }
    const auto piece = std::find_if(view_model_pieces_.begin(), view_model_pieces_.end(),
                                    [](const auto& item) { return !item.flash_only; });
    if (piece == view_model_pieces_.end()) {
        return;
    }
    const float model_fov = vm.fov_deg > 0.f ? vm.fov_deg : camera.vfov;
    reticle_offset_ = viewModelReticleOffset(*scene_, vm.character.empty() ? vm.object : vm.character,
                                            vm.reticle, piece->camera_relative, model_fov);
}

ViewModelPresentation parseViewModelPresentation(const json& value) {
    ViewModelPresentation presentation;
    if (value.is_null()) {
        return presentation;
    }
    checkKeys(value, {"aim_offset", "shot_sockets"}, "settings");
    if (value.contains("aim_offset") && !value["aim_offset"].is_null()) {
        presentation.aim_offset = readVector(value["aim_offset"], "aim_offset", 2.f);
    }
    if (!value.contains("shot_sockets")) {
        return presentation;
    }
    const auto& sockets = value["shot_sockets"];
    if (!sockets.is_array() || sockets.size() > ViewModelPresentation::maxShotSockets) {
        invalid("shot_sockets must be an array of at most eight entries");
    }
    for (const auto& entry : sockets) {
        checkKeys(entry, {"name", "offset", "direction"}, "shot socket");
        if (!entry.contains("name") || !entry["name"].is_string() ||
            !validName(entry["name"].get_ref<const std::string&>())) {
            invalid("shot socket name must use 1–32 lowercase letters, numbers or underscores");
        }
        ViewModelShotSocket socket;
        socket.name = entry["name"].get<std::string>();
        if (std::any_of(presentation.shot_sockets.begin(), presentation.shot_sockets.end(),
                        [&](const auto& prior) { return prior.name == socket.name; })) {
            invalid("duplicate shot socket name " + socket.name);
        }
        if (entry.contains("offset")) {
            socket.offset = readVector(entry["offset"], "shot socket offset", 2.f);
        }
        if (entry.contains("direction")) {
            socket.direction = readVector(entry["direction"], "shot socket direction", 1.f);
            if (socket.direction.length_squared() < 1.e-6f) {
                invalid("shot socket direction must be nonzero");
            }
            socket.direction = socket.direction.normalize();
        }
        presentation.shot_sockets.push_back(std::move(socket));
    }
    return presentation;
}

json viewModelPresentationJson(const ViewModelPresentation& presentation) {
    json out = json::object();
    if (presentation.aim_offset) {
        out["aim_offset"] = encodeVector(*presentation.aim_offset);
    }
    if (!presentation.shot_sockets.empty()) {
        out["shot_sockets"] = json::array();
        for (const auto& socket : presentation.shot_sockets) {
            out["shot_sockets"].push_back({{"name", socket.name},
                                           {"offset", encodeVector(socket.offset)},
                                           {"direction", encodeVector(socket.direction)}});
        }
    }
    return out;
}

Vec3 viewModelPresentationOffset(const ViewModelPresentation& presentation,
                                 const Vec3& hip_offset, float aim_blend) {
    if (!presentation.aim_offset) {
        return hip_offset;
    }
    const float t = aim_blend * aim_blend * (3.f - 2.f * aim_blend);
    return hip_offset + (*presentation.aim_offset - hip_offset) * t;
}

void emitViewModelShotSockets(const ViewModelPresentation& presentation,
                              const Vec3& offset, const Vec3& rotation_deg,
                              const Camera& camera, const std::string& actor) {
    if (presentation.shot_sockets.empty()) {
        return;
    }
    constexpr float degrees = 0.01745329252f;
    const Matrix4x4 rotation = Matrix4x4::rotationZ(rotation_deg.z * degrees) *
                               Matrix4x4::rotationY(rotation_deg.y * degrees) *
                               Matrix4x4::rotationX(rotation_deg.x * degrees);
    for (const auto& socket : presentation.shot_sockets) {
        const Vec3 point = camera.lookfrom +
                           orientToCamera(camera, offset + rotation.transform_point(socket.offset));
        const Vec3 direction = orientToCamera(camera, rotation.transform_point(socket.direction));
        Game::Event event;
        event.type = "character.shot_fx";
        event.target = actor;
        event.other = socket.name;
        event.value = 1.f;
        for (int axis = 0; axis < 3; ++axis) {
            event.position[axis] = point[axis];
            event.normal[axis] = direction[axis];
        }
        Game::postEvent(std::move(event));
    }
}

} // namespace AppRuntime
