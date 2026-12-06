#include "PlayerOperatorWidgets.h"
#include "Core/PlayerOperator.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>

namespace PlayerConsole {
namespace {
// Calibration v2 (docs/dev/PLAYER_BODY_ROOM_MAPPING.md). The operator marks corners in the order
// they SEE them in the preview; with the mirror on, the preview's left is the camera's right,
// so the stored (camera-space) name swaps left/right. ui.corners holds camera pixels.
constexpr std::array<const char *, 4> kShownOrder = {"front_left", "front_right", "back_right",
                                                     "back_left"};
constexpr ImU32 kWarn = IM_COL32(255, 173, 128, 255);

// The camera picture turned upright by the rotation setting: what corners are marked on.
ImVec2 uprightSize(const json &settings) {
    const float w = settings.value("width", 640.0f), h = settings.value("height", 480.0f);
    const int rotation = settings.value("rotation", 0);
    return rotation == 90 || rotation == 270 ? ImVec2(h, w) : ImVec2(w, h);
}
// Where the upright picture sits inside the 640 x 360 preview: aspect kept, centred. Must
// match operator_camera.py preview_rect (the worker letterboxes the same way).
void previewRect(ImVec2 size, float &x, float &y, float &w, float &h) {
    const float scale = std::min(640.0f / size.x, 360.0f / size.y);
    w = std::max(1.0f, std::round(size.x * scale));
    h = std::max(1.0f, std::round(size.y * scale));
    x = std::floor((640.0f - w) * 0.5f);
    y = std::floor((360.0f - h) * 0.5f);
}

const char *cornerTitle(const std::string &shown) {
    if (shown == "front_left") return tr("player.corner_front_left", "Front left");
    if (shown == "front_right") return tr("player.corner_front_right", "Front right");
    if (shown == "back_right") return tr("player.corner_back_right", "Back right");
    return tr("player.corner_back_left", "Back left");
}
std::string swapSide(const std::string &name) {
    const auto at = name.find("left");
    if (at != std::string::npos) {
        return name.substr(0, at) + "right";
    }
    return name.substr(0, name.find("right")) + "left";
}
// Camera-space name of the i-th corner the operator marks.
std::string cameraName(size_t i, bool mirror) {
    const std::string shown = kShownOrder[i];
    return mirror ? swapSide(shown) : shown;
}

// Homography room (x, z) -> camera pixel from the four named corners (8x8 Gaussian solve).
// Used only to draw the floor grid over the preview, so a wrong corner is visible at once.
bool roomToPixel(const std::vector<ImVec2> &corners, bool mirror, float width, float depth,
                 std::array<double, 9> &h) {
    if (corners.size() != 4 || width <= 0 || depth <= 0) {
        return false;
    }
    double m[8][9] = {};
    for (size_t i = 0; i < 4; ++i) {
        const auto name = cameraName(i, mirror);
        const double x = name.find("right") != std::string::npos ? width : 0.0;
        const double z = name.rfind("front", 0) == 0 ? depth : 0.0;
        const double u = corners[i].x, v = corners[i].y;
        double *a = m[2 * i], *b = m[2 * i + 1];
        a[0] = x; a[1] = z; a[2] = 1; a[6] = -u * x; a[7] = -u * z; a[8] = u;
        b[3] = x; b[4] = z; b[5] = 1; b[6] = -v * x; b[7] = -v * z; b[8] = v;
    }
    for (int col = 0; col < 8; ++col) {
        int pivot = col;
        for (int r = col + 1; r < 8; ++r) {
            if (std::abs(m[r][col]) > std::abs(m[pivot][col])) pivot = r;
        }
        if (std::abs(m[pivot][col]) < 1e-9) return false;
        for (int k = 0; k < 9; ++k) std::swap(m[col][k], m[pivot][k]);
        for (int r = 0; r < 8; ++r) {
            if (r == col) continue;
            const double f = m[r][col] / m[col][col];
            for (int k = col; k < 9; ++k) m[r][k] -= f * m[col][k];
        }
    }
    for (int i = 0; i < 8; ++i) h[i] = m[i][8] / m[i][i];
    h[8] = 1.0;
    return true;
}

// Problems with the marked corners, checked live in the same terms the save refuses them.
const char *cornerProblem(const std::vector<ImVec2> &corners, bool mirror) {
    if (corners.size() != 4) {
        return nullptr;
    }
    std::map<std::string, ImVec2> at;
    for (size_t i = 0; i < 4; ++i) at[cameraName(i, mirror)] = corners[i];
    if ((at["front_left"].y + at["front_right"].y) * 0.5f <=
        (at["back_left"].y + at["back_right"].y) * 0.5f + 2.0f) {
        return tr("player.corner_front_must_be_lower",
                  "Front corners must be lower in the picture than back corners. Front = the "
                  "floor edge nearest the camera.");
    }
    if (!(at["front_left"].x < at["front_right"].x && at["back_left"].x < at["back_right"].x)) {
        return tr("player.corner_left_right_swapped",
                  "Left and right are swapped. Drag the corners or mark them again.");
    }
    return nullptr;
}

// Copy the saved calibration into the edit fields whenever what is saved changes (a new save,
// another camera, a project switch), never while the operator is marking corners.
void syncSavedCalibration(const json &settings) {
    const auto summary = ui.status.value("calibration_summary", json());
    const auto key = settings.value("calibration", "") + "|" + summary.dump();
    if (ui.calibrating || key == ui.calibration_synced) {
        return;
    }
    ui.calibration_synced = key;
    if (!summary.is_object()) {
        return;
    }
    const auto size = summary.value("room_size", json::array());
    if (size.is_array() && size.size() == 2 && size[0].is_number() && size[1].is_number() &&
        size[0].get<double>() > 0 && size[1].get<double>() > 0) {
        ui.room[0] = size[0].get<float>();
        ui.room[1] = size[1].get<float>();
    }
    ui.angles[1] = summary.value("camera_pitch_degrees", 0.0f);
    ui.angles[2] = summary.value("camera_roll_degrees", 0.0f);
}

// Load the saved corners back for dragging (shown order, camera pixels).
void editSavedCorners(bool mirror) {
    const auto corners = ui.status.value("calibration_summary", json())
                             .value("corners", json::object());
    ui.corners.clear();
    for (size_t i = 0; i < 4; ++i) {
        const auto name = cameraName(i, mirror);
        if (!corners.contains(name) || !corners[name].is_array() || corners[name].size() != 2) {
            ui.corners.clear();
            return;
        }
        ui.corners.emplace_back(corners[name][0].get<float>(), corners[name][1].get<float>());
    }
}

void hoverHint(const char *text);

// What the saved calibration says about the real camera, and what to fix. The verdicts come
// from the core (player.operator status camera_match), the panel only words them.
const char *issueText(const std::string &code) {
    if (code == "coverage_low")
        return tr("player.issue_coverage_low",
                  "The rectangle is too small in the picture: aim the camera lower or mark a "
                  "deeper rectangle.");
    if (code == "depth_coarse")
        return tr("player.issue_depth_coarse",
                  "One pixel of foot error moves a player more than 3 cm at the back edge: "
                  "players will jitter in depth. Bring the back edge up into the picture.");
    if (code == "pose_unknown")
        return tr("player.issue_pose_unknown",
                  "The camera position cannot be worked out from these corners: check the corner "
                  "names, or enter the lens's field of view below.");
    if (code == "camera_height_implausible")
        return tr("player.issue_camera_height",
                  "The estimated camera height is not realistic: the entered floor size does not "
                  "match the marked corners. Measure the rectangle again and re-mark the corners.");
    if (code == "fov_implausible")
        return tr("player.issue_fov",
                  "The estimated field of view is unusual: enter the lens's vertical field of "
                  "view below (phone main cameras are about 45-55 degrees).");
    if (code == "camera_tilted_sideways")
        return tr("player.issue_roll",
                  "The camera is tilted sideways: level it, then calibrate again.");
    return code.c_str();
}

void calibrationCheck(bool active) {
    const auto match = ui.status.value("camera_match", json());
    if (!match.is_object() || !ui.status.value("calibration_summary", json()).is_object()) {
        return;
    }
    ImGui::Spacing();
    label(tr("player.calibration_check", "CALIBRATION CHECK"), mint);
    const auto estimate = match.value("estimate", json::object());
    if (estimate.value("valid", false)) {
        ImGui::Text(tr("player.camera_estimate",
                       "Camera: %.2f m high, looking %.0f deg down, field of view %.0f deg (%s)"),
                    estimate.value("height_m", 0.0), -estimate.value("pitch_degrees", 0.0),
                    estimate.value("vfov_degrees", 0.0),
                    estimate.value("focal_source", std::string()) == "manual"
                        ? tr("player.fov_manual", "entered")
                        : tr("player.fov_estimated", "estimated"));
    }
    const auto depth = estimate.value("depth_cm_per_px", json::object());
    ImGui::Text(tr("player.depth_resolution",
                   "Depth precision: %.1f cm per pixel at the back, %.1f at the front"),
                depth.value("back", 0.0), depth.value("front", 0.0));
    const auto issues = match.value("issues", json::array());
    if (issues.empty()) {
        label(tr("player.calibration_good", "Calibration looks consistent."), mint);
    }
    for (const auto &issue : issues) {
        if (issue.is_string()) {
            ImGui::PushStyleColor(ImGuiCol_Text, color(kWarn));
            ImGui::TextWrapped("- %s", issueText(issue.get_ref<const std::string &>()));
            ImGui::PopStyleColor();
        }
    }
    bool enabled = match.value("enabled", false);
    if (ImGui::Checkbox(trId("player.camera_match", "Scene camera = real camera"), &enabled)) {
        call("calibration.camera_match", {{"enabled", enabled}});
    }
    hoverHint(tr("player.camera_match_help",
                 "While tracking runs, the game camera takes the real camera's position, tilt and "
                 "field of view, so the camera cutout has exactly the perspective it was filmed "
                 "with and stands on the floor. The game's own camera comes back when tracking "
                 "stops. Needs a calibration without warnings."));
    float vfov = static_cast<float>(match.value("vfov_degrees", 0.0));
    ImGui::SetNextItemWidth(200);
    if (ImGui::SliderFloat(trId("player.camera_match_vfov", "Lens field of view (vertical)"),
                           &vfov, 0.0f, 110.0f, vfov <= 0.0f ? tr("player.fov_auto", "estimate")
                                                             : "%.0f deg")) {
        // 0 = estimate; values 1..19 snap to the 20 degree minimum.
        if (vfov > 0.0f && vfov < 20.0f) vfov = 20.0f;
        call("calibration.camera_match", {{"vfov_degrees", vfov}});
    }
    hoverHint(tr("player.camera_match_vfov_help",
                 "Leave at estimate when the calibration check shows no warnings. Otherwise enter "
                 "the lens's vertical field of view (phone main cameras about 45-55 degrees, "
                 "webcams 40-50)."));
    const auto error = match.value("error", std::string());
    if (!error.empty()) {
        label(error.c_str(), kWarn);
    }
    if (enabled && active && !match.value("active", false)) {
        label(tr("player.camera_match_not_applied",
                 "Camera match is on but not applied: see the warnings above."),
              kWarn);
    }
    float light = ui.status.value("card_light", 0.6f);
    ImGui::SetNextItemWidth(200);
    if (ImGui::SliderFloat(trId("player.card_light", "Scene light on the camera card"), &light,
                           0.0f, 1.0f, "%.2f")) {
        call("appearance.card_light", {{"value", light}});
    }
    hoverHint(tr("player.card_light_help",
                 "How much the camera cutout takes the scene's light where the player stands: "
                 "its colour and how bright or dark that spot is. 0 = the raw camera picture."));
}

void hoverHint(const char *text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        tooltipText(text);
    }
}

void placement(bool active) {
    const auto saved = ui.status.value("room_placement", json::object());
    const auto key = ui.status.value("project", "") + "|" + saved.dump();
    if (key != ui.placement_synced) {
        ui.placement_synced = key;
        // player_operator.json is hand-editable: a wrong type must not reach get<> (aborts).
        const auto center = saved.value("center", json::array({0.0, 0.0}));
        const bool valid = center.is_array() && center.size() == 2 && center[0].is_number() &&
                           center[1].is_number();
        ui.placement[0] = valid ? center[0].get<float>() : 0.0f;
        ui.placement[1] = valid ? center[1].get<float>() : 0.0f;
        ui.placement[2] = saved.contains("yaw_degrees") && saved["yaw_degrees"].is_number()
                              ? saved["yaw_degrees"].get<float>()
                              : 0.0f;
        ui.step_scale = saved.contains("step_scale") && saved["step_scale"].is_number()
                            ? saved["step_scale"].get<float>()
                            : 1.0f;
        ui.placement_manual = saved.value("mode", json("auto")) == "manual";
    }
    ImGui::Spacing();
    label(tr("player.room_placement", "ROOM IN THE GAME SCENE"), mint);
    wrapped(tr("player.room_placement_help",
               "Where the measured floor sits in this game. Players reach only what lies inside "
               "it; games with body controls keep their targets there."));
    ImGui::BeginDisabled(active || ui.status.value("project", "").empty());
    if (ImGui::RadioButton(trId("player.placement_auto", "Follow the game camera"),
                           !ui.placement_manual)) {
        call("calibration.placement", {{"mode", "auto"}});
    }
    hoverHint(tr("player.placement_auto_help",
                 "The game camera stands where the webcam stands: the floor's front edge faces "
                 "it and the floor centre goes where it looks. Recomputed whenever tracking "
                 "starts."));
    ImGui::SameLine();
    if (ImGui::RadioButton(trId("player.placement_manual", "Place by hand"), ui.placement_manual)) {
        ui.placement_manual = true;
    }
    if (ui.placement_manual) {
        ImGui::SetNextItemWidth(200);
        ImGui::InputFloat2(trId("player.room_center_xz", "Floor centre in scene X / Z (m)"),
                           ui.placement, "%.2f");
        ImGui::SetNextItemWidth(120);
        ImGui::InputFloat(trId("player.room_yaw", "Floor rotation (degrees)"), &ui.placement[2],
                          0, 0, "%.1f");
        hoverHint(tr("player.room_yaw_help",
                     "Turns the floor about the scene's vertical axis, like rotating the scene's "
                     "Y. Use it when walking toward the camera moves the player sideways."));
    } else {
        ImGui::Text(tr("player.placement_auto_values",
                       "Centre %.2f / %.2f m, rotation %.1f degrees"),
                    ui.placement[0], ui.placement[1], ui.placement[2]);
        if (saved.value("auto_source", "") == "no_scene_camera") {
            label(tr("player.placement_no_camera", "No game camera yet: open a game first."),
                  kWarn);
        }
    }
    ImGui::SetNextItemWidth(180);
    ImGui::SliderFloat(trId("player.step_scale", "Step scale"), &ui.step_scale, 1.0f, 2.0f,
                       "%.2fx");
    hoverHint(tr("player.step_scale_help",
                 "For a room smaller than the game area: one real step moves this many steps in "
                 "the game. Arms keep their real length, so reaching still feels right."));
    if (action(trId("player.apply_placement", "Apply placement"), ImVec2(150, 32))) {
        json config = {{"step_scale", ui.step_scale}};
        if (ui.placement_manual) {
            config["center"] = {ui.placement[0], ui.placement[1]};
            config["yaw_degrees"] = ui.placement[2];
        } else {
            config["mode"] = "auto";
        }
        call("calibration.placement", config);
    }
    ImGui::SameLine();
    if (action(trId("player.placement_reset", "Reset placement"), ImVec2(150, 32))) {
        call("calibration.placement", {{"reset", true}});
    }
    ImGui::EndDisabled();
    const auto area = ui.status.value("play_area", json());
    if (area.is_object()) {
        ImGui::Text(tr("player.play_area_live", "Play area now: %.1f x %.1f m"),
                    area["size"][0].get<float>(), area["size"][1].get<float>());
    }
}

// Live answer to "does the game see me?" right where tracking is started.
void trackingCheck(const json &camera) {
    if (camera.value("state", "") != "tracking") {
        return;
    }
    const int accepted = camera.value("people", 0);
    const int rejected = camera.value("rejected", 0);
    const int outside = camera.value("outside", 0);
    ImGui::Text(tr("player.tracking_counts", "Players seen: %d   /   not placed on the floor: %d"),
                accepted, rejected);
    if (outside > 0) {
        label(tr("player.tracking_outside",
                 "Someone stands outside the calibrated floor: step back inside the marked "
                 "rectangle (or calibrate a bigger one)."),
              kWarn);
    } else if (accepted == 0 && rejected > 0) {
        label(tr("player.tracking_needs_legs",
                 "A person is visible but not placed: ankles, knees or hips must be in the "
                 "picture. Step back or aim the camera lower."),
              kWarn);
    }
    // Tracking can run while the game ignores body input; say so here, not only in its page.
    const auto values = ui.status["game_settings"].value("values", json::object());
    if (values.contains("body_controls") && values["body_controls"] == false) {
        label(tr("player.game_ignores_body_input",
                 "This game ignores body input: turn on Body controls in Game settings."),
              kWarn);
    }
}

void calibration(const json &settings, bool active) {
    if (!ImGui::CollapsingHeader(
            trId("player.floor_calibration_tracking", "Floor calibration & tracking"))) {
        return;
    }
    syncSavedCalibration(settings);
    const bool mirror = settings.value("mirror", false);
    wrapped(tr("player.calibration_steps",
               "1. Measure a rectangle on the floor that covers the play area and enter its size. "
               "2. Test camera. 3. Mark its corners as named below; FRONT is the edge nearest the "
               "camera. 4. Drag any corner until the grid lies on the floor. 5. Save."));
    if (ImGui::TreeNode(tr("player.setup_guide", "Camera setup guide"))) {
        wrapped(tr("player.setup_guide_text",
                   "- Camera 1.2-2.0 m high, tilted down so the whole play area and the players' "
                   "FEET stay in the picture everywhere, including at the front edge.\n"
                   "- The marked rectangle should fill at least a third of the picture height: "
                   "every pixel of foot error then moves a player only 1-2 cm. A rectangle squeezed "
                   "at the bottom of the picture makes players jump back and forth.\n"
                   "- Measure the rectangle with a tape and mark its corners with tape: the size "
                   "you enter must be the real size, or every position is wrong.\n"
                   "- Keep the camera level (no sideways tilt) and fixed: if it moves, calibrate "
                   "again.\n"
                   "- After saving, read Calibration check below: it estimates where the camera "
                   "stands. A camera height that is not the real one means the size or the corners "
                   "are wrong."));
        ImGui::TreePop();
    }
    ImGui::SetNextItemWidth(200);
    ImGui::InputFloat2(trId("player.floor_width_depth_m", "Floor width / depth (m)"), ui.room,
                       "%.2f");
    hoverHint(tr("player.room_size_help",
                 "Width = left to right as the camera sees it, depth = front (nearest the camera) "
                 "to back. A rectangle that fills more of the picture gives steadier positions."));
    const bool previewing = ui.status["camera"].value("state", "") == "preview";
    ImGui::BeginDisabled(!previewing);
    if (action(ui.calibrating ? tr("player.clear_four_corners", "Clear corners")
                              : tr("player.mark_floor_corners", "Mark floor corners"),
               ImVec2(160, 32))) {
        ui.calibrating = true;
        ui.corners.clear();
        ui.dragging = -1;
    }
    ImGui::SameLine();
    const bool has_saved = ui.status.value("calibration_summary", json()).is_object();
    ImGui::BeginDisabled(!has_saved);
    if (action(trId("player.edit_saved_corners", "Edit saved corners"), ImVec2(170, 32))) {
        editSavedCorners(mirror);
        ui.calibrating = !ui.corners.empty();
        ui.dragging = -1;
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    if (!previewing) {
        label(tr("player.calibration_needs_preview", "Start Test camera to mark or move corners."),
              muted);
    }
    if (ui.calibrating) {
        if (ui.corners.size() < 4) {
            ImGui::Text(tr("player.next_corner", "Click corner %d of 4: %s"),
                        static_cast<int>(ui.corners.size()) + 1,
                        cornerTitle(kShownOrder[ui.corners.size()]));
        } else {
            label(tr("player.drag_corners", "Drag a corner to move it. The grid shows 0.5 m."),
                  muted);
        }
    }
    const char *problem = cornerProblem(ui.corners, mirror);
    if (problem) {
        label(problem, kWarn);
    }
    if (ui.corners.size() == 4) {
        float v_min = 1e9f, v_max = -1e9f;
        for (const auto &c : ui.corners) {
            v_min = std::min(v_min, c.y);
            v_max = std::max(v_max, c.y);
        }
        const float coverage = (v_max - v_min) / std::max(1.0f, uprightSize(settings).y);
        if (coverage < 0.30f) {
            ImGui::PushStyleColor(ImGuiCol_Text, color(kWarn));
            ImGui::TextWrapped(tr("player.coverage_low",
                                  "The rectangle spans only %.0f%% of the picture height. Below "
                                  "30%% depth gets shaky: mark a deeper rectangle or aim the "
                                  "camera lower."),
                               coverage * 100.0f);
            ImGui::PopStyleColor();
        }
    }
    ImGui::BeginDisabled(ui.corners.size() != 4 || problem != nullptr || ui.room[0] < 0.2f ||
                         ui.room[1] < 0.2f);
    if (action(trId("player.save_calibration", "Save calibration"), ImVec2(155, 32), true)) {
        json corners = json::object();
        for (size_t i = 0; i < 4; ++i) {
            corners[cameraName(i, mirror)] = {ui.corners[i].x, ui.corners[i].y};
        }
        if (call("calibration.save", {{"corners", corners},
                                      {"room_size", {ui.room[0], ui.room[1]}},
                                      {"camera_pitch_degrees", ui.angles[1]},
                                      {"camera_roll_degrees", ui.angles[2]}})) {
            ui.calibrating = false;
            ui.dragging = -1;
        }
    }
    ImGui::EndDisabled();
    ImGui::TextWrapped(tr("player.saved_calibration_s", "Saved calibration: %s"),
                       ui.status.value("calibration_ready", false)
                           ? tr("player.ready_for_this_camera_and_resolution",
                                "Ready for this camera and resolution")
                           : tr("player.not_ready", "Not ready"));
    calibrationCheck(active);
    if (ImGui::TreeNode(tr("player.calibration_advanced", "Advanced: camera tilt"))) {
        ImGui::SetNextItemWidth(200);
        ImGui::InputFloat2(trId("player.camera_pitch_roll", "Camera pitch / roll (degrees)"),
                           &ui.angles[1], "%.1f");
        hoverHint(tr("player.camera_angles_help",
                     "Only straightens the body; where the player stands and which way they face "
                     "come from the corners. Pitch = camera tilted down, roll = tipped sideways. "
                     "Leave 0 if unsure, then save the calibration again."));
        ImGui::TreePop();
    }
    ImGui::BeginDisabled(active);
    bool mirror_value = mirror;
    if (ImGui::Checkbox(trId("player.mirror_mode", "Mirror mode"), &mirror_value)) {
        call("camera.configure", {{"mirror", mirror_value}});
        ui.corners.clear();
        ui.calibrating = false;
    }
    hoverHint(tr("player.mirror_mode_help",
                 "One switch for the preview, player positions and the camera cutout: stepping "
                 "to your right moves you right on the screen, like a mirror. The saved "
                 "calibration stays valid."));
    int people = settings.value("people", 4);
    ImGui::SetNextItemWidth(180);
    if (ImGui::SliderInt(trId("player.maximum_players", "Maximum players"), &people, 1, 10)) {
        call("camera.configure", {{"people", people}});
    }
    float confidence = settings.value("confidence", .5f);
    ImGui::SetNextItemWidth(180);
    if (ImGui::SliderFloat(trId("player.tracking_confidence", "Tracking confidence"), &confidence,
                           .1f, 1, "%.2f")) {
        call("camera.configure", {{"confidence", confidence}});
    }
    ImGui::EndDisabled();
    placement(active);
}

void preview(SDL_Renderer *renderer, const json &settings, const json &camera) {
    const float available = ImGui::GetContentRegionAvail().x;
    const float height = std::min(270.0f, available * 360.0f / 640.0f);
    const float width = height * 640.0f / 360.0f;
    const auto start = ImGui::GetCursorScreenPos();
    auto *texture = AppRuntime::playerOperatorPreview(renderer);
    if (texture) {
#if defined(RT_PLAYER) && defined(_WIN32)
        ImGui::Image(texture->GetTexRef(), ImVec2(width, height));
#else
        ImGui::Image(static_cast<ImTextureID>(reinterpret_cast<intptr_t>(texture)),
                     ImVec2(width, height));
#endif
    } else {
        ImGui::InvisibleButton("preview", ImVec2(width, height));
        auto *draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(start, add(start, width, height), IM_COL32(15, 22, 35, 255), 12);
        icon(draw, add(start, width * .5f, height * .43f), "camera", muted, 22);
        draw->PushClipRect(start, add(start, width, height), true);
        draw->AddText(add(start, 20, height - 36), muted,
                      tr("player.live_preview_appears_here_frames_stay_in_memory",
                         "Live preview appears here. Frames stay in memory."));
        draw->PopClipRect();
    }
    if (!texture || !ui.calibrating || camera.value("state", "") != "preview") {
        ui.dragging = -1;
        return;
    }
    const bool mirror = settings.value("mirror", false);
    const ImVec2 image = uprightSize(settings);
    const float image_w = image.x, image_h = image.y;
    float rect_x, rect_y, rect_w, rect_h; // in 640 x 360 preview pixels
    previewRect(image, rect_x, rect_y, rect_w, rect_h);
    const float to_display = width / 640.0f;
    // Upright camera pixel <-> preview point. The worker flips the whole letterboxed preview
    // for the mirror; the picture is centred, so that is a flip inside its own rectangle.
    const auto toScreen = [&](float px, float py) {
        float u = px / image_w;
        if (mirror) u = 1 - u;
        return add(start, (rect_x + u * rect_w) * to_display,
                   (rect_y + py / image_h * rect_h) * to_display);
    };
    const auto toPixel = [&](ImVec2 mouse) {
        float u = ((mouse.x - start.x) / to_display - rect_x) / rect_w;
        if (mirror) u = 1 - u;
        const float v = ((mouse.y - start.y) / to_display - rect_y) / rect_h;
        return ImVec2(std::clamp(u * image_w, 0.0f, image_w - 1),
                      std::clamp(v * image_h, 0.0f, image_h - 1));
    };
    const auto mouse = ImGui::GetIO().MousePos;
    if (ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        int nearest = -1;
        float best = 14.0f * 14.0f; // grab radius in preview pixels
        for (size_t i = 0; i < ui.corners.size(); ++i) {
            const auto p = toScreen(ui.corners[i].x, ui.corners[i].y);
            const float d = (p.x - mouse.x) * (p.x - mouse.x) + (p.y - mouse.y) * (p.y - mouse.y);
            if (d < best) {
                best = d;
                nearest = static_cast<int>(i);
            }
        }
        if (nearest >= 0) {
            ui.dragging = nearest;
        } else if (ui.corners.size() < 4) {
            ui.corners.push_back(toPixel(mouse));
        }
    }
    if (ui.dragging >= 0 && ui.dragging < static_cast<int>(ui.corners.size())) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            ui.corners[ui.dragging] = toPixel(mouse);
        } else {
            ui.dragging = -1;
        }
    }
    auto *draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(start, add(start, width, height), true);
    std::array<double, 9> h{};
    if (roomToPixel(ui.corners, mirror, ui.room[0], ui.room[1], h)) {
        const auto project = [&](double x, double z) {
            const double w = h[6] * x + h[7] * z + h[8];
            return toScreen(static_cast<float>((h[0] * x + h[1] * z + h[2]) / w),
                            static_cast<float>((h[3] * x + h[4] * z + h[5]) / w));
        };
        const ImU32 grid = IM_COL32(91, 226, 189, 110);
        for (double x = 0.0; x <= ui.room[0] + 1e-3; x += 0.5) {
            draw->AddLine(project(x, 0), project(x, ui.room[1]), grid, 1.0f);
        }
        for (double z = 0.0; z <= ui.room[1] + 1e-3; z += 0.5) {
            draw->AddLine(project(0, z), project(ui.room[0], z), grid, 1.0f);
        }
        // The front edge (nearest the camera) is drawn thick: it is the one people get wrong.
        draw->AddLine(project(0, ui.room[1]), project(ui.room[0], ui.room[1]), mint, 3.0f);
    }
    for (size_t i = 0; i < ui.corners.size(); ++i) {
        const auto p = toScreen(ui.corners[i].x, ui.corners[i].y);
        const bool held = static_cast<int>(i) == ui.dragging;
        draw->AddCircleFilled(p, held ? 9.0f : 7.0f, held ? IM_COL32(255, 255, 255, 255) : mint);
        draw->AddText(add(p, 10, -8), IM_COL32(255, 255, 255, 255), cornerTitle(kShownOrder[i]));
    }
    draw->PopClipRect();
}
} // namespace

void camera(SDL_Renderer *renderer) {
    heading(tr("player.camera_room", "Camera & room"),
            tr("player.choose_the_right_lens_check_the_picture_then_prepare_body_tracking",
               "Choose the right lens, check the picture, then prepare body tracking."));
    const float avail_width = ImGui::GetContentRegionAvail().x;
    const bool wide_tabs = avail_width >= S(460.0f);
    const float tab_width = wide_tabs ? S(220.0f) : avail_width;
    if (action(trId("player.camera_source_single", "Local Single Camera"),
               ImVec2(tab_width, 34.0f), ui.camera_source_mode == 0)) {
        ui.camera_source_mode = 0;
    }
    if (wide_tabs) {
        ImGui::SameLine(0.0f, S(8.0f));
    }
    if (action(trId("player.camera_source_multisensor", "Multi-Camera / Perception Server"),
               ImVec2(tab_width, 34.0f), ui.camera_source_mode == 1)) {
        ui.camera_source_mode = 1;
    }
    ImGui::Spacing();
    if (ui.camera_source_mode == 1) {
        drawMultisensorCameraPanel();
        return;
    }
    const auto camera = ui.status["camera"];
    const auto settings = ui.status["preferences"]["camera"];
    const bool active = camera.value("active", false);
    if (!ui.camera_enumeration_requested) {
        ui.camera_enumeration_requested = true;
        if (!active && !camera.value("scanning", false) && camera["catalog"]["devices"].empty()) {
            call("camera.refresh");
        }
    }
    ImGui::BeginDisabled(active || camera.value("scanning", false));
    ImGui::SetNextItemWidth(-140);
    const auto selected_id = settings.value("device_id", "");
    std::string selected_name =
        selected_id.empty() ? tr("player.select_a_camera", "Select a camera")
                            : tr("player.saved_camera_not_detected", "Saved camera (not detected)");
    const auto devices = camera["catalog"]["devices"];
    for (const auto &device : devices) {
        if (device["id"] == selected_id) {
            selected_name = device.value("name", tr("player.camera", "Camera"));
        }
    }
    if (ImGui::BeginCombo("##camera", selected_name.c_str())) {
        for (const auto &device : devices) {
            const auto name = device.value("name", tr("player.camera", "Camera")) + "  #" +
                              std::to_string(device.value("index", 0) + 1);
            if (ImGui::Selectable(name.c_str(), device["id"] == selected_id)) {
                if (call("camera.configure", {{"device_id", device["id"]}})) {
                    call("camera.refresh");
                    ui.corners.clear();
                }
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", device["id"].get<std::string>().c_str());
            }
        }
        ImGui::EndCombo();
    }
    ImGui::SameLine();
    if (action(trId("player.find_cameras", "Find cameras"), ImVec2(128, 32))) {
        call("camera.refresh");
    }
    const auto mode_name = std::to_string(settings.value("width", 1280)) + " x " +
                           std::to_string(settings.value("height", 720)) + " / " +
                           std::to_string(static_cast<int>(settings.value("fps", 30.0))) + " fps";
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo(trId("player.capture_mode", "Capture mode"), mode_name.c_str())) {
        for (const auto &device : devices) {
            if (device["id"] != selected_id) {
                continue;
            }
            for (const auto &mode : device["modes"]) {
                const auto title = std::to_string(mode["width"].get<int>()) + " x " +
                                   std::to_string(mode["height"].get<int>()) + " / " +
                                   std::to_string(mode["fps"].get<double>()) + " fps";
                if (ImGui::Selectable(title.c_str())) {
                    call("camera.configure", {{"width", mode["width"]},
                                              {"height", mode["height"]},
                                              {"fps", mode["fps"]}});
                    ui.corners.clear();
                }
            }
        }
        ImGui::EndCombo();
    }
    int rotation = settings.value("rotation", 0);
    const char *rotations[] = {"0", "90", "180", "270"};
    int rotation_index = rotation / 90;
    ImGui::SetNextItemWidth(120);
    if (ImGui::Combo(trId("player.camera_rotation", "Camera rotation (degrees)"), &rotation_index,
                     rotations, 4)) {
        call("camera.configure", {{"rotation", rotation_index * 90}});
        ui.corners.clear();
        ui.calibrating = false;
    }
    hoverHint(tr("player.camera_rotation_help",
                 "For a camera mounted on its side: turn the picture clockwise until people "
                 "stand upright in the preview. Changing it needs a new floor calibration."));
    ImGui::EndDisabled();
    if (devices.empty()) {
        label(camera.value("scanning", false)
                  ? tr("player.looking_for_cameras", "Looking for cameras...")
                  : tr("player.no_camera_detected_connect_one_and_choose_find_cameras",
                       "No camera detected. Connect one and choose Find cameras."),
              muted);
    }
    const auto error = camera.value("error", camera["catalog"].value("error", ""));
    if (!error.empty()) {
        ImGui::TextWrapped("%s", translatedMessage(error).c_str());
    }
    for (const auto &device : devices) {
        if (device["id"] == selected_id && device.contains("error")) {
            ImGui::TextWrapped("%s", translatedMessage(device["error"].get<std::string>()).c_str());
        }
    }
    ImGui::Spacing();
    preview(renderer, settings, camera);
    ImGui::Spacing();
    ImGui::BeginDisabled(active || camera.value("scanning", false));
    if (action(trId("player.test_camera", "Test camera"), ImVec2(130, 38))) {
        call("camera.preview");
    }
    ImGui::SameLine();
    const bool calibrated = ui.status.value("calibration_ready", false);
    ImGui::BeginDisabled(!calibrated);
    if (action(trId("player.start_tracking", "Start tracking"), ImVec2(145, 38), true)) {
        call("camera.start");
    }
    ImGui::EndDisabled();
    if (!calibrated) {
        hoverHint(tr("player.start_tracking_needs_calibration",
                     "Save a floor calibration (named corners) for this camera and mode first."));
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!active);
    // Named apart from the game's Stop/Reset in the bottom bar: this one only stops the camera.
    if (action(trId("player.stop_camera", "Stop camera"), ImVec2(120, 38))) {
        call("camera.stop");
    }
    ImGui::EndDisabled();
    label((std::string(tr("player.camera_f27869", "Camera: ")) +
           stateLabel(camera.value("state", "stopped")))
              .c_str(),
          mint);
    if (camera.contains("processed_fps")) {
        ImGui::Text(tr("player.processed_1f_fps_requested_1f_fps",
                       "Processed %.1f fps / requested %.1f fps"),
                    camera["processed_fps"].get<double>(), camera.value("requested_fps", 0.0));
    }
    trackingCheck(camera);
    calibration(settings, active);
}
} // namespace PlayerConsole
