#include "Core/FloorCameraPose.h"

#include <algorithm>
#include <cmath>

namespace CoreCamera {
namespace {

constexpr double kPi = 3.14159265358979323846;

using Mat3 = std::array<std::array<double, 3>, 3>;
using Vec3d = std::array<double, 3>;

// Solves A x = b (n x n) by Gaussian elimination with partial pivoting.
bool solve(std::vector<std::vector<double>> a, std::vector<double> b, std::vector<double> &x) {
    const size_t n = b.size();
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = col;
        for (size_t row = col + 1; row < n; ++row) {
            if (std::fabs(a[row][col]) > std::fabs(a[pivot][col])) pivot = row;
        }
        if (std::fabs(a[pivot][col]) < 1e-12) return false;
        std::swap(a[pivot], a[col]);
        std::swap(b[pivot], b[col]);
        for (size_t row = col + 1; row < n; ++row) {
            const double f = a[row][col] / a[col][col];
            for (size_t k = col; k < n; ++k) a[row][k] -= f * a[col][k];
            b[row] -= f * b[col];
        }
    }
    x.assign(n, 0.0);
    for (size_t i = n; i-- > 0;) {
        double sum = b[i];
        for (size_t k = i + 1; k < n; ++k) sum -= a[i][k] * x[k];
        x[i] = sum / a[i][i];
    }
    return true;
}

// Room (x, z) -> centred pixel (u - cx, v - cy).
bool homography(const std::array<FloorPoint, 4> &p, double cx, double cy, Mat3 &h) {
    std::vector<std::vector<double>> a;
    std::vector<double> b;
    for (const auto &q : p) {
        const double u = q.u - cx, v = q.v - cy;
        a.push_back({q.x, q.z, 1, 0, 0, 0, -u * q.x, -u * q.z});
        b.push_back(u);
        a.push_back({0, 0, 0, q.x, q.z, 1, -v * q.x, -v * q.z});
        b.push_back(v);
    }
    std::vector<double> x;
    if (!solve(a, b, x)) return false;
    h = {{{x[0], x[1], x[2]}, {x[3], x[4], x[5]}, {x[6], x[7], 1.0}}};
    return true;
}

double norm(const Vec3d &v) {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

Vec3d cross(const Vec3d &a, const Vec3d &b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

double rowAt(const Mat3 &h, double x, double z) {
    const double w = h[2][0] * x + h[2][1] * z + h[2][2];
    return (h[1][0] * x + h[1][1] * z + h[1][2]) / w;
}

} // namespace

FloorCameraPose estimateFloorCameraPose(const std::array<FloorPoint, 4> &points, double image_w,
                                        double image_h, double room_w, double room_d,
                                        double vfov_override_degrees) {
    FloorCameraPose pose;
    if (!(image_w > 0 && image_h > 0 && room_w > 0 && room_d > 0)) {
        pose.error = "invalid image or room size";
        return pose;
    }
    Mat3 h{};
    if (!homography(points, image_w * 0.5, image_h * 0.5, h)) {
        pose.error = "corners are degenerate (three in a line?)";
        return pose;
    }
    // Depth resolution along the room's centre line.
    const double cxr = room_w * 0.5;
    const double dz = 0.05;
    const double back = std::fabs(rowAt(h, cxr, dz) - rowAt(h, cxr, 0.0));
    const double front = std::fabs(rowAt(h, cxr, room_d) - rowAt(h, cxr, room_d - dz));
    pose.depth_cm_per_px_back = back > 1e-9 ? 100.0 * dz / back : 1e9;
    pose.depth_cm_per_px_front = front > 1e-9 ? 100.0 * dz / front : 1e9;

    const Vec3d h1{h[0][0], h[1][0], h[2][0]}, h2{h[0][1], h[1][1], h[2][1]},
        h3{h[0][2], h[1][2], h[2][2]};
    double focal = 0.0;
    if (vfov_override_degrees > 0.0) {
        focal = image_h * 0.5 / std::tan(vfov_override_degrees * kPi / 360.0);
        pose.focal_source = "manual";
    } else {
        double sum = 0.0, weight = 0.0;
        const double den_a = h1[2] * h2[2];
        if (std::fabs(den_a) > 1e-14) {
            const double f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / den_a;
            if (f2 > 0) { sum += f2 * std::fabs(den_a); weight += std::fabs(den_a); }
        }
        const double den_b = h1[2] * h1[2] - h2[2] * h2[2];
        if (std::fabs(den_b) > 1e-14) {
            const double f2 = -(h1[0] * h1[0] + h1[1] * h1[1] - h2[0] * h2[0] - h2[1] * h2[1]) /
                              den_b;
            if (f2 > 0) { sum += f2 * std::fabs(den_b); weight += std::fabs(den_b); }
        }
        if (weight <= 0.0) {
            pose.error = "focal length cannot be estimated from these corners; enter the field of view";
            return pose;
        }
        focal = std::sqrt(sum / weight);
        pose.focal_source = "estimated";
    }
    pose.focal_px = focal;
    pose.vfov_degrees = 2.0 * std::atan(image_h * 0.5 / focal) * 180.0 / kPi;

    const auto unproject = [focal](const Vec3d &c) { return Vec3d{c[0] / focal, c[1] / focal, c[2]}; };
    const Vec3d a1 = unproject(h1), a2 = unproject(h2), a3 = unproject(h3);
    double lambda = 2.0 / (norm(a1) + norm(a2));
    if (a3[2] * lambda < 0) lambda = -lambda; // the floor is in front of the camera
    Vec3d r1{a1[0] * lambda, a1[1] * lambda, a1[2] * lambda};
    Vec3d r2{a2[0] * lambda, a2[1] * lambda, a2[2] * lambda};
    const Vec3d t{a3[0] * lambda, a3[1] * lambda, a3[2] * lambda};
    const double n1 = norm(r1);
    for (auto &c : r1) c /= n1;
    const double d12 = r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2];
    for (int i = 0; i < 3; ++i) r2[i] -= r1[i] * d12;
    const double n2 = norm(r2);
    for (auto &c : r2) c /= n2;
    const Vec3d r3 = cross(r1, r2);
    // R columns r1 r2 r3; camera centre in plane coordinates (x, z, n = x cross z = -y).
    const Mat3 r = {{{r1[0], r2[0], r3[0]}, {r1[1], r2[1], r3[1]}, {r1[2], r2[2], r3[2]}}};
    Vec3d centre{};
    for (int i = 0; i < 3; ++i) {
        centre[i] = -(r[0][i] * t[0] + r[1][i] * t[1] + r[2][i] * t[2]);
    }
    pose.position = Vec3(static_cast<float>(centre[0]), static_cast<float>(-centre[2]),
                         static_cast<float>(centre[1]));
    pose.forward = Vec3(static_cast<float>(r[2][0]), static_cast<float>(-r[2][2]),
                        static_cast<float>(r[2][1])).normalize();
    pose.up = Vec3(static_cast<float>(-r[1][0]), static_cast<float>(r[1][2]),
                   static_cast<float>(-r[1][1])).normalize();
    pose.height_m = pose.position.y;
    pose.pitch_degrees = std::asin(std::clamp(static_cast<double>(pose.forward.y), -1.0, 1.0)) *
                         180.0 / kPi;
    // Roll: camera up against the world up, in the plane facing the view.
    const Vec3 world_up(0.0f, 1.0f, 0.0f);
    const Vec3 right = Vec3::cross(pose.forward, world_up);
    if (right.length() > 1e-4f) {
        const Vec3 level_up = Vec3::cross(right.normalize(), pose.forward).normalize();
        const float s = Vec3::dot(Vec3::cross(level_up, pose.up), pose.forward);
        const float c = Vec3::dot(level_up, pose.up);
        pose.roll_degrees = std::atan2(s, c) * 180.0 / kPi;
    }
    if (!(pose.height_m > 0.0) || !std::isfinite(pose.height_m)) {
        pose.error = "camera comes out below the floor; check the corner names";
        return pose;
    }
    pose.valid = true;
    return pose;
}

std::vector<std::string> floorCalibrationIssues(const FloorCameraPose &pose, double coverage) {
    std::vector<std::string> issues;
    if (coverage < 0.30) issues.push_back("coverage_low");
    if (pose.depth_cm_per_px_back > 3.0) issues.push_back("depth_coarse");
    if (!pose.valid) {
        issues.push_back("pose_unknown");
        return issues;
    }
    if (pose.height_m < 0.4 || pose.height_m > 3.5) issues.push_back("camera_height_implausible");
    if (pose.focal_source == "estimated" && (pose.vfov_degrees < 25.0 || pose.vfov_degrees > 100.0)) {
        issues.push_back("fov_implausible");
    }
    if (std::fabs(pose.roll_degrees) > 8.0) issues.push_back("camera_tilted_sideways");
    return issues;
}

nlohmann::json floorCameraPoseJson(const FloorCameraPose &pose) {
    const auto vec = [](const Vec3 &v) { return nlohmann::json::array({v.x, v.y, v.z}); };
    return {{"valid", pose.valid}, {"error", pose.error}, {"focal_source", pose.focal_source},
            {"focal_px", pose.focal_px}, {"vfov_degrees", pose.vfov_degrees},
            {"position_room", vec(pose.position)}, {"forward_room", vec(pose.forward)},
            {"up_room", vec(pose.up)}, {"height_m", pose.height_m},
            {"pitch_degrees", pose.pitch_degrees}, {"roll_degrees", pose.roll_degrees},
            {"depth_cm_per_px", {{"back", pose.depth_cm_per_px_back},
                                 {"front", pose.depth_cm_per_px_front}}}};
}

} // namespace CoreCamera
