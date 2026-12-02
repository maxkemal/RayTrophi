#include "Core/PlayerCameraMatch.h"

#include "Core/PlayerBoundedCamera.h"
#include "Camera.h"
#include "UIContext.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>

namespace AppRuntime {
namespace {

struct Snapshot {
    bool active = false;
    std::string project;
    Vec3 lookfrom, lookat, vup;
    float fov = 45.0f, vfov = 45.0f;
    Vec3 home_pos, home_forward;
    float home_focus = 5.0f;
};
Snapshot g_snapshot;

// Same transform as tools/perception_bridge/calibration.py RoomPlacement.
struct Placement {
    double cx = 0, cz = 0, rx = 0, rz = 0, c = 1, s = 0, scale = 1;
    bool mirror = false;
    void turn(double dx, double dz, double &ox, double &oz) const {
        ox = c * dx + s * dz;
        oz = -s * dx + c * dz;
    }
    Vec3 direction(const Vec3 &v) const {
        double x, z;
        turn(mirror ? -v.x : v.x, v.z, x, z);
        return Vec3(static_cast<float>(x), v.y, static_cast<float>(z));
    }
    Vec3 point(const Vec3 &p) const {
        double x, z;
        const double dx = (p.x - rx) * scale, dz = (p.z - rz) * scale;
        turn(mirror ? -dx : dx, dz, x, z);
        return Vec3(static_cast<float>(cx + x), p.y, static_cast<float>(cz + z));
    }
};

} // namespace

CoreCamera::FloorCameraPose cameraPoseFromCalibration(const nlohmann::json &document,
                                                      double vfov_override_degrees,
                                                      double &coverage) {
    coverage = 0.0;
    CoreCamera::FloorCameraPose failed;
    const auto number2 = [](const nlohmann::json &v) {
        return v.is_array() && v.size() == 2 && v[0].is_number() && v[1].is_number();
    };
    if (!document.is_object() || document.value("version", 0) != 2 ||
        !document.contains("points") || !document["points"].is_array() ||
        document["points"].size() != 4 || !document.contains("image_size") ||
        !number2(document["image_size"]) || !document.contains("room_size") ||
        !number2(document["room_size"])) {
        failed.error = "no version 2 floor calibration";
        return failed;
    }
    std::array<CoreCamera::FloorPoint, 4> points{};
    double v_min = 1e9, v_max = -1e9;
    for (size_t i = 0; i < 4; ++i) {
        const auto &p = document["points"][i];
        if (!p.contains("pixel") || !number2(p["pixel"]) || !p.contains("room_xz") ||
            !number2(p["room_xz"])) {
            failed.error = "calibration point is malformed";
            return failed;
        }
        points[i] = {p["room_xz"][0].get<double>(), p["room_xz"][1].get<double>(),
                     p["pixel"][0].get<double>(), p["pixel"][1].get<double>()};
        v_min = std::min(v_min, points[i].v);
        v_max = std::max(v_max, points[i].v);
    }
    const double w = document["image_size"][0].get<double>();
    const double h = document["image_size"][1].get<double>();
    coverage = (v_max - v_min) / std::max(1.0, h);
    return CoreCamera::estimateFloorCameraPose(points, w, h,
                                               document["room_size"][0].get<double>(),
                                               document["room_size"][1].get<double>(),
                                               vfov_override_degrees);
}

bool applyCameraMatch(UIContext &context, const CoreCamera::FloorCameraPose &pose,
                      const nlohmann::json &placement, const nlohmann::json &room_size,
                      std::string &error) {
    auto camera = context.scene.camera;
    auto &bounded = boundedCamera();
    if (!camera || !bounded.home_captured) {
        error = "camera match needs an open game with a scene camera";
        return false;
    }
    if (!pose.valid) {
        error = "camera match: " + (pose.error.empty() ? std::string("no camera pose") : pose.error);
        return false;
    }
    if (!placement.is_object() || !placement.contains("center") ||
        !placement["center"].is_array() || placement["center"].size() != 2 ||
        !room_size.is_array() || room_size.size() != 2) {
        error = "camera match needs a resolved room placement";
        return false;
    }
    if (!g_snapshot.active) {
        g_snapshot.active = true;
        g_snapshot.project = bounded.home_project;
        g_snapshot.lookfrom = camera->lookfrom;
        g_snapshot.lookat = camera->lookat;
        g_snapshot.vup = camera->vup;
        g_snapshot.fov = camera->fov;
        g_snapshot.vfov = camera->vfov;
        g_snapshot.home_pos = bounded.home_pos;
        g_snapshot.home_forward = bounded.home_forward;
        g_snapshot.home_focus = bounded.home_focus;
    }
    Placement map;
    map.cx = placement["center"][0].get<double>();
    map.cz = placement["center"][1].get<double>();
    map.rx = room_size[0].get<double>() * 0.5;
    map.rz = room_size[1].get<double>() * 0.5;
    const double yaw = placement.value("yaw_degrees", 0.0) * 3.14159265358979323846 / 180.0;
    map.c = std::cos(yaw);
    map.s = std::sin(yaw);
    map.mirror = placement.value("mirror", false);
    map.scale = std::clamp(placement.value("step_scale", 1.0), 1.0, 2.0);

    const Vec3 from = map.point(pose.position);
    const Vec3 forward = map.direction(pose.forward).normalize();
    const Vec3 up = map.direction(pose.up).normalize();
    float focus = 5.0f;
    if (forward.y < -1e-3f) {
        focus = std::clamp(-from.y / forward.y, 0.5f, 50.0f); // where the view meets the floor
    }
    camera->lookfrom = from;
    camera->lookat = from + forward * focus;
    camera->vup = up;
    camera->vfov = static_cast<float>(pose.vfov_degrees);
    camera->fov = static_cast<float>(pose.vfov_degrees);
    camera->update_camera_vectors();
    camera->markDirty();
    g_camera_dirty = true;
    bounded.resetHome(bounded.home_project, *camera);
    return true;
}

void restoreCameraMatch(UIContext &context) {
    if (!g_snapshot.active) {
        return;
    }
    auto camera = context.scene.camera;
    auto &bounded = boundedCamera();
    if (camera && bounded.home_project == g_snapshot.project) {
        camera->lookfrom = g_snapshot.lookfrom;
        camera->lookat = g_snapshot.lookat;
        camera->vup = g_snapshot.vup;
        camera->fov = g_snapshot.fov;
        camera->vfov = g_snapshot.vfov;
        camera->update_camera_vectors();
        camera->markDirty();
        g_camera_dirty = true;
        bounded.resetHome(bounded.home_project, *camera);
    }
    g_snapshot = Snapshot{};
}

void forgetCameraMatch() {
    g_snapshot = Snapshot{};
}

bool cameraMatchActive() {
    return g_snapshot.active;
}

bool cameraMatchAuthoredHome(Vec3 &from, Vec3 &forward, float &focus) {
    if (!g_snapshot.active || boundedCamera().home_project != g_snapshot.project) {
        return false;
    }
    from = g_snapshot.home_pos;
    forward = g_snapshot.home_forward;
    focus = g_snapshot.home_focus;
    return true;
}

} // namespace AppRuntime
