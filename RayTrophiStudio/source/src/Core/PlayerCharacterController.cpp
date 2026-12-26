#include "Core/PlayerCharacterController.h"

#include "Api/RtApiAnimation.h"
#include "Api/RtApiScene.h"
#include "Api/RtApiRayVisibility.h"
#include "AnimationController.h"
#include "Camera.h"
#include "Core/FireCadence.h"
#include "Animation/PhysicalAnimation.h"
#include "Core/FireMode.h"
#include "PosedNpcContact.h"
#include "Game/CameraShake.h"
#include "Game/GameComponents.h"
#include "LiveWorld/SceneSpawns.h"
#include "../LiveWorld/AnimalBodiesHost.h"
#include "../Fauna/AnimalSceneFeed.h"
#include "Game/GameEvents.h"
#include "Game/InputMap.h"
#include "Game/InputRecorder.h"
#include "RigidBodySystem.h"
#include "TerrainManager.h"
#include "Water/WaterDynamicWaves.h"
#include "InstanceManager.h"
#include <unordered_map>
#include "Transform.h"
#include "TriangleMesh.h"
#include "scene_data.h"
#include "../Physics/Jolt/JoltWorld.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace AppRuntime {
namespace {
using namespace RayTrophiSim::JoltIntegration;
using json = nlohmann::json;
constexpr float kStep = 1.0f / 60.0f;
constexpr float kDegrees = 0.01745329252f;
constexpr float kSkin = 0.025f;
constexpr float kSmall = 1.0e-7f;

Vec3 tangent(const Vec3& value, const Vec3& up) {
    Vec3 projected = value - up * Vec3::dot(value, up);
    if (projected.length_squared() < kSmall) {
        const Vec3 fallback = std::abs(up.z) < 0.8f ? Vec3(0, 0, -1) : Vec3(1, 0, 0);
        projected = fallback - up * Vec3::dot(fallback, up);
    }
    return projected.normalize();
}

Vec3 turn(const Vec3& direction, const Vec3& up, float angle) {
    return direction * std::cos(angle) + Vec3::cross(direction, up) * std::sin(angle);
}

Matrix4x4 frame(const Vec3& position, const Vec3& up, const Vec3& forward) {
    const Vec3 right = Vec3::cross(forward, up);
    auto result = Matrix4x4::identity();
    for (int axis = 0; axis < 3; ++axis) {
        result.m[axis][0] = right[axis];
        result.m[axis][1] = up[axis];
        result.m[axis][2] = -forward[axis];
        result.m[axis][3] = position[axis];
    }
    return result;
}

bool same(const Matrix4x4& a, const Matrix4x4& b) {
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            if (std::abs(a.m[row][col] - b.m[row][col]) > 1.e-5f) {
                return false;
            }
        }
    }
    return true;
}

nlohmann::json viewModelAnimationsJson(const ViewModelAnimConfig& config) {
    nlohmann::json out = nlohmann::json::object();
    for (size_t i = 0; i < config.clips.size(); ++i) {
        if (i == static_cast<size_t>(ViewModelAnimState::AimIdle)) {
            continue;
        }
        if (!config.clips[i].clip.empty()) {
            out[viewModelAnimStateNames[i]] = {{"clip", config.clips[i].clip},
                                               {"speed", config.clips[i].speed},
                                               {"blend_s", config.clips[i].blend_s}};
        }
    }
    return out;
}

[[noreturn]] void invalid(const std::string& message) {
    throw std::invalid_argument("character_controller: " + message);
}

// Every reader checks the JSON type first: a json type_error aborts this build.
Vec3 vector(const json& value, const char* key) {
    if (!value.is_array() || value.size() != 3 || !value[0].is_number() ||
        !value[1].is_number() || !value[2].is_number()) {
        invalid(std::string(key) + " requires three numbers");
    }
    Vec3 result(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
    if (!std::isfinite(result.length_squared())) {
        invalid(std::string(key) + " must be finite");
    }
    return result;
}

float scalar(const json& object, const char* key, float fallback, float low, float high) {
    if (!object.contains(key)) {
        return fallback;
    }
    const auto& raw = object.at(key);
    if (!raw.is_number()) {
        invalid(std::string(key) + " must be a number");
    }
    const float v = raw.get<float>();
    if (!std::isfinite(v) || v < low || v > high) {
        invalid(std::string(key) + " out of range [" + std::to_string(low) + ", " +
                std::to_string(high) + "]");
    }
    return v;
}

bool flag(const json& object, const char* key, bool fallback) {
    if (!object.contains(key)) {
        return fallback;
    }
    if (!object.at(key).is_boolean()) {
        invalid(std::string(key) + " must be a boolean");
    }
    return object.at(key).get<bool>();
}

std::string text(const json& object, const char* key) {
    if (!object.contains(key)) {
        return {};
    }
    if (!object.at(key).is_string()) {
        invalid(std::string(key) + " must be a string");
    }
    return object.at(key).get<std::string>();
}

std::vector<std::string> names(const json& object, const char* key) {
    std::vector<std::string> result;
    if (!object.contains(key)) {
        return result;
    }
    const auto& list = object.at(key);
    if (!list.is_array()) {
        invalid(std::string(key) + " must be an array of names");
    }
    for (const auto& entry : list) {
        if (!entry.is_string()) {
            invalid(std::string(key) + " must contain only strings");
        }
        result.push_back(entry.get<std::string>());
    }
    return result;
}

ThirdPersonViewConfig parseThirdPersonView(const json& value) {
    ThirdPersonViewConfig v;
    if (value.is_null()) {
        return v;
    }
    if (!value.is_object()) {
        invalid("third_person must be an object");
    }
    v.distance = scalar(value, "distance", v.distance, .5f, 30.f);
    v.height = scalar(value, "height", v.height, 0.f, 10.f);
    v.shoulder = scalar(value, "shoulder", v.shoulder, -5.f, 5.f);
    v.smoothing = scalar(value, "smoothing", v.smoothing, 0.f, 40.f);
    return v;
}

const json& section(const json& value, const char* key) {
    static const json none;
    if (!value.contains(key) || value.at(key).is_null()) {
        return none;
    }
    if (!value.at(key).is_object()) {
        invalid(std::string(key) + " must be an object");
    }
    return value.at(key);
}

FirstPersonViewConfig parseFirstPersonView(const json& value, float capsule_height) {
    FirstPersonViewConfig v;
    if (value.is_null()) {
        return v;
    }
    v.eye_height = scalar(value, "eye_height", v.eye_height, .1f, capsule_height + .5f);
    v.crouch_eye_height = scalar(value, "crouch_eye_height", v.crouch_eye_height, .1f,
                                 v.eye_height);
    v.fov_deg = scalar(value, "fov_deg", v.fov_deg, 0.f, 150.f);
    if (v.fov_deg > 0.f && v.fov_deg < 10.f) {
        invalid("first_person.fov_deg must be 0 (keep the camera FOV) or 10..150");
    }
    v.pitch_min_deg = scalar(value, "pitch_min_deg", v.pitch_min_deg, -89.f, 0.f);
    v.pitch_max_deg = scalar(value, "pitch_max_deg", v.pitch_max_deg, 0.f, 89.f);
    if (value.contains("body")) {
        const std::string body = text(value, "body");
        const auto it = std::find(firstPersonBodyNames.begin(), firstPersonBodyNames.end(), body);
        if (it == firstPersonBodyNames.end()) {
            invalid("first_person.body must be hidden, visible or shadow_only");
        }
        v.body = static_cast<FirstPersonBody>(it - firstPersonBodyNames.begin());
    }
    if (const json& bob = section(value, "head_bob"); !bob.is_null()) {
        v.head_bob.amplitude = scalar(bob, "amplitude", v.head_bob.amplitude, 0.f, .3f);
        v.head_bob.sway = scalar(bob, "sway", v.head_bob.sway, 0.f, .3f);
        v.head_bob.cycle_length = scalar(bob, "cycle_length", v.head_bob.cycle_length, .2f, 10.f);
    }
    if (const json& dip = section(value, "land_dip"); !dip.is_null()) {
        v.land_dip.per_speed = scalar(dip, "per_speed", v.land_dip.per_speed, 0.f, .2f);
        v.land_dip.max = scalar(dip, "max", v.land_dip.max, 0.f, 1.f);
        v.land_dip.recover_s = scalar(dip, "recover_s", v.land_dip.recover_s, .05f, 3.f);
    }
    if (const json& lean = section(value, "lean"); !lean.is_null()) {
        v.lean.distance_m = scalar(lean, "distance_m", v.lean.distance_m, 0.f, 1.f);
        v.lean.transition_s = scalar(lean, "transition_s", v.lean.transition_s, 0.f, 1.f);
        v.lean.roll_deg = scalar(lean, "roll_deg", v.lean.roll_deg, 0.f, 25.f);
        v.lean.clearance_m = scalar(lean, "clearance_m", v.lean.clearance_m, .03f, .3f);
    }
    if (const json& vm = section(value, "view_model"); !vm.is_null()) {
        ViewModelConfig& m = v.view_model;
        m.object = text(vm, "object");
        if (vm.contains("offset")) {
            m.offset = vector(vm.at("offset"), "view_model.offset");
            if (std::abs(m.offset.x) > 2.f || std::abs(m.offset.y) > 2.f ||
                std::abs(m.offset.z) > 2.f) {
                invalid("view_model.offset must stay within 2 m of the eye");
            }
        }
        if (vm.contains("rotation_deg")) {
            m.rotation_deg = vector(vm.at("rotation_deg"), "view_model.rotation_deg");
            if (std::abs(m.rotation_deg.x) > 360.f || std::abs(m.rotation_deg.y) > 360.f ||
                std::abs(m.rotation_deg.z) > 360.f) {
                invalid("view_model.rotation_deg must be within -360..360");
            }
        }
        m.fov_deg = scalar(vm, "fov_deg", m.fov_deg, 0.f, 150.f);
        if (m.fov_deg > 0.f && m.fov_deg < 10.f) {
            invalid("view_model.fov_deg must be 0 (camera FOV) or 10..150");
        }
        m.depth_scale = scalar(vm, "depth_scale", m.depth_scale, .01f, 1.f);
        m.flash_object = text(vm, "flash_object");
        m.flash_duration_s = scalar(vm, "flash_duration_s", m.flash_duration_s, 0.f, .3f);
        m.character = text(vm, "character");
        m.presentation = parseViewModelPresentation(section(vm, "presentation"));
        if (const json& reticle = section(vm, "reticle"); !reticle.is_null()) {
            m.reticle.bone = text(reticle, "bone");
            m.reticle.depth_m = scalar(reticle, "depth_m", m.reticle.depth_m, .1f, 2.f);
        }
        if (vm.contains("animations") && !vm.at("animations").is_null()) {
            const json& anims = vm.at("animations");
            if (!anims.is_object()) {
                invalid("view_model.animations must be an object keyed by state");
            }
            for (const auto& [state_name, entry] : anims.items()) {
                size_t slot = viewModelAnimStateNames.size();
                for (size_t i = 0; i < viewModelAnimStateNames.size(); ++i) {
                    if (state_name == viewModelAnimStateNames[i]) {
                        slot = i;
                    }
                }
                if (slot == viewModelAnimStateNames.size()) {
                    invalid("unknown view_model.animations state: " + state_name +
                            " (idle, walk, draw, fire, reload, aim_in, aim_out, aim_idle)");
                }
                if (!entry.is_object()) {
                    invalid("view_model.animations." + state_name + " must be an object");
                }
                ViewModelAnimClip& clip = m.animations.clips[slot];
                clip.clip = text(entry, "clip");
                clip.speed = scalar(entry, "speed", 1.f, .05f, 4.f);
                clip.blend_s = scalar(entry, "blend_s", .1f, 0.f, 2.f);
            }
        }
        if (const json& aim_idle = section(vm, "aim_idle"); !aim_idle.is_null()) {
            auto& clip = m.animations.clips[static_cast<size_t>(ViewModelAnimState::AimIdle)];
            clip.clip = text(aim_idle, "clip");
            clip.speed = scalar(aim_idle, "speed", 1.f, .05f, 4.f);
            clip.blend_s = scalar(aim_idle, "blend_s", .1f, 0.f, 2.f);
        }
        m.animations.character = m.character;
        if (const json& cl = section(vm, "clearance"); !cl.is_null()) {
            auto& c = m.clearance;
            c.length_m = scalar(cl, "length_m", c.length_m, 0.f, 2.f);
            c.radius_m = scalar(cl, "radius_m", c.radius_m, .005f, .3f);
            c.raise_deg = scalar(cl, "raise_deg", c.raise_deg, 0.f, 80.f);
            c.retract_m = scalar(cl, "retract_m", c.retract_m, 0.f, 2.f);
            c.response_s = scalar(cl, "response_s", c.response_s, 0.f, 1.f);
            c.fire_block = scalar(cl, "fire_block", c.fire_block, 0.f, 1.01f);
        }
        if (!m.flash_object.empty() &&
            (m.object.empty() || m.flash_object.rfind(m.object + "_", 0) != 0 ||
             m.flash_object.size() == m.object.size() + 1)) {
            invalid("view_model.flash_object must name a part prefixed by view_model.object + '_'");
        }
    }
    return v;
}

GamepadLookConfig parseGamepad(const json& value) {
    GamepadLookConfig g;
    if (value.is_null()) {
        return g;
    }
    g.enabled = flag(value, "enabled", g.enabled);
    g.deadzone = scalar(value, "deadzone", g.deadzone, 0.f, .9f);
    g.look_speed_deg = scalar(value, "look_speed_deg", g.look_speed_deg, 10.f, 1080.f);
    g.response_exponent = scalar(value, "response_exponent", g.response_exponent, 1.f, 4.f);
    g.invert_y = flag(value, "invert_y", g.invert_y);
    return g;
}

Vec3 moveTowards(const Vec3& from, const Vec3& to, float max_delta) {
    const Vec3 delta = to - from;
    const float length = delta.length();
    return length <= max_delta || length < kSmall ? to : from + delta * (max_delta / length);
}

float stickAxis(float raw, const GamepadLookConfig& pad) {
    const float magnitude = std::abs(raw);
    if (magnitude <= pad.deadzone) {
        return 0.f;
    }
    const float scaled = (magnitude - pad.deadzone) / (1.f - pad.deadzone);
    return std::copysign(std::pow(std::min(scaled, 1.f), pad.response_exponent), raw);
}
} // namespace

} // namespace AppRuntime
#include "ScatterContact.inl"
namespace AppRuntime {

CharacterControllerConfig parseCharacterControllerConfig(const json& value) {
    if (!value.is_object()) {
        invalid("configuration must be an object");
    }
    if (value.contains("movement")) {
        invalid("movement was removed (2026-11-30): the controller always uses the Jolt "
                "character; delete this key");
    }
    for (const char* moved : {"camera_distance", "camera_height", "camera_shoulder",
                              "camera_smoothing"}) {
        if (value.contains(moved)) {
            invalid(std::string(moved) + " moved to third_person.{distance,height,shoulder,"
                    "smoothing} (2026-12-08); run scripts/dev/migrate_character_controller.py");
        }
    }
    CharacterControllerConfig c;
    c.enabled = flag(value, "enabled", false);
    if (value.contains("view")) {
        const std::string view = text(value, "view");
        const auto found = std::find(characterViewNames.begin(), characterViewNames.end(), view);
        if (found == characterViewNames.end()) {
            invalid("view must be third_person or first_person");
        }
        c.view = static_cast<CharacterView>(found - characterViewNames.begin());
    }
    c.character = text(value, "character");
    if (value.contains("input_bindings")) {
        c.input_bindings = parsePlayerInputBindings(value.at("input_bindings"));
    }
    if (value.contains("animation_clips")) {
        const auto& clips = value.at("animation_clips");
        if (!clips.is_object()) {
            invalid("animation_clips must be an object");
        }
        for (auto entry = clips.begin(); entry != clips.end(); ++entry) {
            const auto slot = std::find(characterClipSlots.begin(), characterClipSlots.end(),
                                        entry.key());
            if (slot == characterClipSlots.end() || !entry->is_string()) {
                invalid("invalid animation clip slot: " + entry.key());
            }
            c.animation_clips[slot - characterClipSlots.begin()] = entry->get<std::string>();
        }
    }
    c.move_speed = scalar(value, "move_speed", c.move_speed, 0.f, 50.f);
    c.run_speed = scalar(value, "run_speed", c.run_speed, c.move_speed, 50.f);
    c.third_person = parseThirdPersonView(value.contains("third_person")
                                              ? value.at("third_person") : json());
    c.mouse_look_without_button = flag(value, "mouse_look_without_button", false);
    c.camera_relative_movement = flag(value, "camera_relative_movement", true);
    c.invert_mouse_y = flag(value, "invert_mouse_y", false);
    c.mouse_sensitivity = scalar(value, "mouse_sensitivity", c.mouse_sensitivity, .0005f, .025f);
    c.reach_distance = scalar(value, "reach_distance", c.reach_distance, 0.f, 10.f);
    c.reach_jump_height = scalar(value, "reach_jump_height", c.reach_jump_height, 0.f, 1.f);
    c.reach_duration = scalar(value, "reach_duration", c.reach_duration, .1f, 2.f);
    c.reach_contact_fraction = scalar(value, "reach_contact_fraction",
                                      c.reach_contact_fraction, .05f, .95f);
    c.spawn_yaw = scalar(value, "spawn_yaw", c.spawn_yaw, -360.f, 360.f);
    c.capsule_radius = scalar(value, "capsule_radius", c.capsule_radius, .1f, 1.f);
    c.capsule_height = scalar(value, "capsule_height", c.capsule_height, 2.f * c.capsule_radius, 4.f);
    c.ground_snap = scalar(value, "ground_snap", c.ground_snap, .05f, 10.f);
    c.jump_speed = scalar(value, "jump_speed", c.jump_speed, 0.f, 20.f);
    c.gravity = scalar(value, "gravity", c.gravity, 0.f, 100.f);
    c.max_slope_deg = scalar(value, "max_slope_deg", c.max_slope_deg, 1.f, 89.f);
    c.step_height = scalar(value, "step_height", c.step_height, 0.f, 2.f);
    c.mass_kg = scalar(value, "mass_kg", c.mass_kg, 1.f, 1000.f);
    c.push_strength_n = scalar(value, "push_strength_n", c.push_strength_n, 0.f, 20000.f);
    c.first_person = parseFirstPersonView(section(value, "first_person"), c.capsule_height);
    c.gamepad = parseGamepad(section(value, "gamepad"));
    c.ground_accel = scalar(value, "ground_accel", c.ground_accel, 0.f, 500.f);
    c.ground_decel = scalar(value, "ground_decel", c.ground_decel, 0.f, 500.f);
    c.air_control = scalar(value, "air_control", c.air_control, 0.f, 1.f);
    c.coyote_time_s = scalar(value, "coyote_time_s", c.coyote_time_s, 0.f, .5f);
    c.jump_buffer_s = scalar(value, "jump_buffer_s", c.jump_buffer_s, 0.f, .5f);
    c.crouch_height = scalar(value, "crouch_height", c.crouch_height, 0.f, c.capsule_height);
    if (c.crouch_height > 0.f && c.crouch_height < 2.f * c.capsule_radius) {
        invalid("crouch_height must be 0 (no crouch) or at least 2 * capsule_radius");
    }
    c.crouch_speed = scalar(value, "crouch_speed", c.crouch_speed, 0.f, 50.f);
    c.crouch_toggle = flag(value, "crouch_toggle", c.crouch_toggle);
    c.crouch_transition_s = scalar(value, "crouch_transition_s", c.crouch_transition_s, 0.f, 2.f);
    c.footstep_stride = scalar(value, "footstep_stride", c.footstep_stride, 0.f, 10.f);
    if (const json& fire = section(value, "fire"); !fire.is_null()) {
        c.fire.range = scalar(fire, "range", c.fire.range, 0.f, 1000.f);
        c.fire.cooldown_s = scalar(fire, "cooldown_s", c.fire.cooldown_s, 0.f, 10.f);
        c.fire.automatic = flag(fire, "automatic", c.fire.automatic);
        c.fire.mode_var = text(fire, "mode_var");
        if (!FireMode::validVariable(c.fire.mode_var)) {
            invalid("fire.mode_var must be a valid scene variable name");
        }
        if (fire.contains("ammunition")) {
            invalid("fire.ammunition was removed: author resources under components.<entity>."
                    "resources and spend them with fire.cost {entity, resource, amount}");
        }
        if (const json& cost = section(fire, "cost"); !cost.is_null()) {
            c.fire.cost.entity = text(cost, "entity");
            c.fire.cost.resource = text(cost, "resource");
            c.fire.cost.amount = scalar(cost, "amount", c.fire.cost.amount, 0.f, 1.0e6f);
        }
    }
    if (const json& aim = section(value, "aim"); !aim.is_null()) {
        c.aim.fov_deg = scalar(aim, "fov_deg", c.aim.fov_deg, 0.f, 150.f);
        if (c.aim.fov_deg > 0.f && c.aim.fov_deg < 5.f) {
            invalid("aim.fov_deg must be 0 (no zoom) or 5..150");
        }
        c.aim.transition_s = scalar(aim, "transition_s", c.aim.transition_s, 0.f, 2.f);
        c.aim.look_scale = scalar(aim, "look_scale", c.aim.look_scale, .05f, 2.f);
        if (const auto dof_it = aim.find("dof"); dof_it != aim.end()) {
            std::string dof_err;
            if (!parseAimDofConfig(*dof_it, c.aim.dof, &dof_err)) {
                invalid(dof_err);
            }
        }
    }
    if (value.contains("colliders") && value.at("colliders").is_object()) {
        const json& set = value.at("colliders");
        for (auto entry = set.begin(); entry != set.end(); ++entry) {
            if (entry.key() != "mode" && entry.key() != "include" && entry.key() != "exclude" && entry.key() != "scatter") {
                invalid("unknown colliders key: " + entry.key() + " (mode, include, exclude, scatter)");
            }
        }
        if (set.contains("mode")) {
            const std::string mode = text(set, "mode");
            const auto found = std::find(colliderModeNames.begin(), colliderModeNames.end(), mode);
            if (found == colliderModeNames.end()) {
                invalid("colliders.mode must be list or all_static");
            }
            c.collider_mode = static_cast<ColliderMode>(found - colliderModeNames.begin());
        }
        c.scatter_contacts = parseScatterContacts(set);
        c.colliders = names(set, "include");
        c.collider_exclude = names(set, "exclude");
        c.colliders_object_form = true;
    } else {
        c.colliders = names(value, "colliders");
    }
    if (value.contains("spawn") && !value.at("spawn").is_null()) {
        c.spawn = vector(value.at("spawn"), "spawn");
        c.has_spawn = true;
    }
    if (value.contains("world_center") && !value.at("world_center").is_null()) {
        c.world_center = vector(value.at("world_center"), "world_center");
        c.radial = true;
    }
    if (c.enabled && (!c.has_spawn ||
                      (c.colliders.empty() && c.collider_mode == ColliderMode::List))) {
        invalid("enabled controller requires spawn and colliders (or colliders.mode all_static)");
    }
    if (c.enabled && c.character.empty() && c.view != CharacterView::FirstPerson) {
        invalid("third_person view requires a character (first_person may run without one)");
    }
    if (c.radial && (c.spawn - c.world_center).length_squared() < kSmall) {
        invalid("spawn cannot equal world_center");
    }
    const std::string& held = c.first_person.view_model.object;
    if (!held.empty()) {
        const std::string prefix = held + "_";
        for (const auto& collider : c.colliders) {
            if (collider == held || collider.rfind(prefix, 0) == 0) {
                invalid("a view-model part cannot also be a collider (it moves with the eye)");
            }
        }
        if (!c.character.empty() && held.compare(0, c.character.size() + 1, c.character + "_") == 0) {
            invalid("view_model.object cannot be part of the character");
        }
    }
    return c;
}

json characterControllerConfigJson(const CharacterControllerConfig& c) {
    const auto& aim_idle = c.first_person.view_model.animations.clips[
        static_cast<size_t>(ViewModelAnimState::AimIdle)];
    json clips = json::object();
    for (size_t i = 0; i < characterClipSlots.size(); ++i) {
        if (!c.animation_clips[i].empty()) {
            clips[characterClipSlots[i]] = c.animation_clips[i];
        }
    }
    return {{"enabled", c.enabled},
            {"view", characterViewNames[static_cast<size_t>(c.view)]},
            {"character", c.character}, {"animation_clips", clips},
            {"input_bindings", playerInputBindingsJson(c.input_bindings)},
            {"move_speed", c.move_speed},
            {"run_speed", c.run_speed},
            {"third_person", {{"distance", c.third_person.distance},
                              {"height", c.third_person.height},
                              {"shoulder", c.third_person.shoulder},
                              {"smoothing", c.third_person.smoothing}}},
            {"first_person", {{"eye_height", c.first_person.eye_height},
                              {"crouch_eye_height", c.first_person.crouch_eye_height},
                              {"fov_deg", c.first_person.fov_deg},
                              {"pitch_min_deg", c.first_person.pitch_min_deg},
                              {"pitch_max_deg", c.first_person.pitch_max_deg},
                              {"body", firstPersonBodyNames[static_cast<size_t>(c.first_person.body)]},
                              {"head_bob", {{"amplitude", c.first_person.head_bob.amplitude},
                                            {"sway", c.first_person.head_bob.sway},
                                            {"cycle_length", c.first_person.head_bob.cycle_length}}},
                              {"land_dip", {{"per_speed", c.first_person.land_dip.per_speed},
                                            {"max", c.first_person.land_dip.max},
                                            {"recover_s", c.first_person.land_dip.recover_s}}},
                              {"lean", {{"distance_m", c.first_person.lean.distance_m},
                                        {"transition_s", c.first_person.lean.transition_s},
                                        {"roll_deg", c.first_person.lean.roll_deg},
                                        {"clearance_m", c.first_person.lean.clearance_m}}},
                              {"view_model", {
                                  {"object", c.first_person.view_model.object},
                                  {"offset", {c.first_person.view_model.offset.x,
                                              c.first_person.view_model.offset.y,
                                              c.first_person.view_model.offset.z}},
                                  {"rotation_deg", {c.first_person.view_model.rotation_deg.x,
                                                    c.first_person.view_model.rotation_deg.y,
                                                    c.first_person.view_model.rotation_deg.z}},
                                  {"fov_deg", c.first_person.view_model.fov_deg},
                                  {"flash_object", c.first_person.view_model.flash_object},
                                  {"flash_duration_s", c.first_person.view_model.flash_duration_s},
                                  {"depth_scale", c.first_person.view_model.depth_scale},
                                  {"character", c.first_person.view_model.character},
                                  {"animations", viewModelAnimationsJson(
                                      c.first_person.view_model.animations)},
                                  {"aim_idle", aim_idle.clip.empty() ? json() : json{
                                      {"clip", aim_idle.clip}, {"speed", aim_idle.speed},
                                      {"blend_s", aim_idle.blend_s}}},
                                  {"reticle", {{"bone", c.first_person.view_model.reticle.bone},
                                               {"depth_m", c.first_person.view_model.reticle.depth_m}}},
                                  {"presentation", viewModelPresentationJson(
                                      c.first_person.view_model.presentation)},
                                  {"clearance", {
                                      {"length_m", c.first_person.view_model.clearance.length_m},
                                      {"radius_m", c.first_person.view_model.clearance.radius_m},
                                      {"raise_deg", c.first_person.view_model.clearance.raise_deg},
                                      {"retract_m", c.first_person.view_model.clearance.retract_m},
                                      {"response_s", c.first_person.view_model.clearance.response_s},
                                      {"fire_block", c.first_person.view_model.clearance.fire_block}}}}}}},
            {"gamepad", {{"enabled", c.gamepad.enabled}, {"deadzone", c.gamepad.deadzone},
                         {"look_speed_deg", c.gamepad.look_speed_deg},
                         {"response_exponent", c.gamepad.response_exponent},
                         {"invert_y", c.gamepad.invert_y}}},
            {"ground_accel", c.ground_accel}, {"ground_decel", c.ground_decel},
            {"air_control", c.air_control}, {"coyote_time_s", c.coyote_time_s},
            {"jump_buffer_s", c.jump_buffer_s}, {"crouch_height", c.crouch_height},
            {"crouch_speed", c.crouch_speed}, {"crouch_toggle", c.crouch_toggle},
            {"crouch_transition_s", c.crouch_transition_s},
            {"footstep_stride", c.footstep_stride},
            {"fire", {{"range", c.fire.range}, {"cooldown_s", c.fire.cooldown_s},
                      {"automatic", c.fire.automatic}, {"mode_var", c.fire.mode_var},
                      {"cost", {{"entity", c.fire.cost.entity},
                                {"resource", c.fire.cost.resource},
                                {"amount", c.fire.cost.amount}}}}},
            {"aim", {{"fov_deg", c.aim.fov_deg}, {"transition_s", c.aim.transition_s},
                     {"look_scale", c.aim.look_scale},
                     {"dof", aimDofConfigJson(c.aim.dof)}}},
            {"spawn_yaw", c.spawn_yaw},
            {"mouse_look_without_button", c.mouse_look_without_button},
            {"camera_relative_movement", c.camera_relative_movement},
            {"invert_mouse_y", c.invert_mouse_y}, {"mouse_sensitivity", c.mouse_sensitivity},
            {"reach_distance", c.reach_distance}, {"reach_jump_height", c.reach_jump_height},
            {"reach_duration", c.reach_duration},
            {"reach_contact_fraction", c.reach_contact_fraction},
            {"capsule_radius", c.capsule_radius}, {"capsule_height", c.capsule_height},
            {"ground_snap", c.ground_snap},
            {"jump_speed", c.jump_speed}, {"gravity", c.gravity},
            {"max_slope_deg", c.max_slope_deg}, {"step_height", c.step_height},
            {"mass_kg", c.mass_kg}, {"push_strength_n", c.push_strength_n},
            {"colliders", colliderSettings(c)},
            {"spawn", c.has_spawn ? json{c.spawn.x, c.spawn.y, c.spawn.z} : json(nullptr)},
            {"world_center", c.radial ? json{c.world_center.x, c.world_center.y, c.world_center.z}
                                     : json(nullptr)}};
}

PlayerCharacterController::~PlayerCharacterController() = default;

void PlayerCharacterController::configure(const CharacterControllerConfig& config) {
    reset();
    config_ = config;
}

void PlayerCharacterController::clearInput() {
    keys_down_.fill(false);
    look_dragging_ = move_touch_ = look_touch_ = false;
    interact_pending_ = false;
    crouch_toggled_ = false;
    fire_pending_ = fire_mouse_down_ = aim_mouse_down_ = false;
    pad_ = {};
    touch_x_ = touch_y_ = 0.f;
    virtual_lean_ = 0.f;
}

void PlayerCharacterController::setSuspended(bool suspended) {
    if (suspended && !suspended_) {
        clearInput();
        interaction_target_ = {};
        view_model_flash_remaining_ = 0.f;
        updateViewModelFlash();
    }
    suspended_ = suspended;
}

JoltWorld* PlayerCharacterController::activeCollisionWorld() const {
    if (fallback_world_) {
        return fallback_world_.get();
    }
    if (const auto rbs = shared_physics_system_.lock()) {
        return rbs->sharedWorld();
    }
    return nullptr;
}

void PlayerCharacterController::reset() {
    for (size_t i = 0; i < transforms_.size(); ++i) {
        transforms_[i]->setCurrent(initial_transforms_[i]);
    }
    for (const auto& name : hidden_meshes_) {
        (void)rtapi::setObjectVisible(name, true);   // gone after a project swap: harmless
    }
    hidden_meshes_.clear();
    for (const auto& saved : shadow_only_meshes_) {
        (void)rtapi::setObjectRayVisibility(saved.name, saved.camera, saved.shadow);
    }
    shadow_only_meshes_.clear();
    view_model_anim_.reset();
    for (const auto& piece : view_model_pieces_) {
        piece.transform->setCurrent(piece.initial_current);
    }
    view_model_pieces_.clear();
    for (const auto& saved : view_model_rays_) {
        (void)rtapi::setRuntimeObjectRayVisibility(saved.name, saved.camera, saved.shadow);
    }
    view_model_rays_.clear();
    view_model_flash_ready_ = view_model_flash_active_ = false;
    view_model_flash_remaining_ = 0.f;
    view_model_flash_pulses_ = 0;
    view_model_near_ = 0.f;
    view_model_fov_ratio_ = 1.f;
    reticle_offset_ = Vec3(0.f);
    clearance_obstruction_ = clearance_target_ = 0.f;
    clearance_hit_distance_ = -1.f;
    clearance_fire_refused_ = 0;
    transforms_.clear();
    initial_transforms_.clear();
    LiveWorld::clearAnimalBodies(); // while the collision world still exists
    if (JoltWorld* world = activeCollisionWorld(); world && world->isInitialized()) {
        releaseCharacter();
        for (const uint32_t handle : owned_collider_bodies_) {
            world->removeBody(handle);
        }
    }
    if (scatter_contacts_) { // straighten the plants the animals bent
        scatter_contacts_->updateAnimals(feet_, {}, {}, InstanceManager::getInstance().getGroups());
    }
    scatter_contacts_.reset();
    owned_collider_bodies_.clear();
    owned_collider_names_.clear();
    ghost_mesh_count_ = 0;
    ghost_mesh_sample_.clear();
    character_handle_ = kInvalidCharacter;
    character_on_ground_ = character_on_steep_ = jump_pending_ = false;
    jump_timer_ = time_since_ground_ = last_landing_speed_ = stride_accum_ = 0.f;
    jumped_since_ground_ = crouched_ = crouch_blocked_ = false;
    eye_height_ = 0.f;
    lean_requested_ = lean_offset_m_ = 0.f;
    lean_blocked_ = false;
    bob_phase_ = previous_bob_phase_ = bob_weight_ = land_dip_depth_ = 0.f;
    land_dip_time_ = -1.f;
    camera_effects_active_ = false;
    effect_offset_ = Vec3(0.0f);
    Game::CameraShake::clear();
    fire_cooldown_ = aim_blend_ = base_fov_ = current_fov_ = 0.f;
    aim_dof_.reset();
    fire_blocked_ = 0;
    shots_ = 0;
    last_fire_ = {};
    aiming_ = virtual_fire_ = virtual_aim_ = false;
    character_velocity_ = horizontal_velocity_ = Vec3(0.0f);
    ground_normal_ = Vec3(0, 1, 0);
    shared_physics_system_.reset();
    fallback_world_.reset();
    clearInput();
    clearVirtualInput();
    prepared_ = suspended_ = false;
    third_person_rig_ = {};
    character_.clear();
    clips_ = {};
    clip_ = -1;
    reaching_ = false;
    reach_lift_ = 0.f;
    scene_ = nullptr;
    interaction_target_ = {};
    pending_target_ = {};
    yaw_ = accumulator_ = 0.f;
    pitch_ = .08f;
}

void PlayerCharacterController::releaseCharacter() {
    if (character_handle_ == kInvalidCharacter) {
        return;
    }
    if (JoltWorld* world = activeCollisionWorld()) {
        world->removeCharacter(character_handle_);
    }
    character_handle_ = kInvalidCharacter;
}

Vec3 PlayerCharacterController::upAt(const Vec3& position) const {
    return config_.radial ? (position - config_.world_center).normalize() : Vec3(0, 1, 0);
}

bool PlayerCharacterController::prepare(SceneData& scene, Camera& camera) {
    if (!config_.enabled) {
        return true;
    }
    // first_person may run as a bare capsule + eye camera; third_person needs a body.
    if (!config_.character.empty()) {
        const auto actor = std::find_if(scene.importedModelContexts.begin(),
            scene.importedModelContexts.end(),
            [this](const auto& model) { return model.importName == config_.character; });
        if (actor == scene.importedModelContexts.end() || !actor->animator) {
            return false;
        }
        character_ = actor->importName;
        for (const auto& clip : actor->animator->getAllClips()) {
            for (size_t i = 0; i < characterClipSlots.size(); ++i) {
                const auto* name = characterClipSlots[i];
                const auto& explicit_clip = config_.animation_clips[i];
                if (explicit_clip.empty()
                        ? (clip.name == name || clip.name == character_ + "_" + name)
                        : clip.name == explicit_clip) {
                    clips_[i] = clip.name;
                }
            }
        }
        if (clips_[0].empty() || clips_[1].empty() || clips_[2].empty()) {
            return false;
        }
    } else if (!firstPerson()) {
        return false;
    }

    // Acquire the single shared JoltWorld from SceneData::rigid_body_system
    // (fallback to a private world only if shared init fails).
    scene.ensureRigidBodySystem();
    JoltWorld* active_world = nullptr;
    if (scene.rigid_body_system && scene.rigid_body_system->ensureSharedWorld()) {
        shared_physics_system_ = scene.rigid_body_system;
        active_world = scene.rigid_body_system->sharedWorld();
    } else {
        fallback_world_ = std::make_unique<JoltWorld>();
        JoltWorld::Config world_config;
        world_config.max_bodies = 64;
        world_config.max_body_pairs = 128;
        world_config.max_contact_constraints = 128;
        world_config.num_threads = 1;
        if (!fallback_world_->init(world_config)) {
            return false;
        }
        active_world = fallback_world_.get();
    }

    // Which scene meshes become static colliders (list = include only; all_static = every
    // visible mesh without a rigid body and outside the view-model; exclude always wins).
    std::unordered_set<std::string> rigid_sources;
    for (const auto& body : scene.rigid_bodies) {
        if (body.enabled && !body.source_name.empty()) {
            rigid_sources.insert(body.source_name);
        }
    }
    const bool all_static = config_.collider_mode == ColliderMode::AllStatic;
    const ViewModelConfig& held = config_.first_person.view_model;
    const std::string held_prefix = held.object + "_";
    const auto listed = [](const std::vector<std::string>& list, const std::string& name) {
        return std::find(list.begin(), list.end(), name) != list.end();
    };
    const auto in_view_model = [&](const std::string& name) {
        return !held.object.empty() &&
               (name == held.object || name.compare(0, held_prefix.size(), held_prefix) == 0 ||
                (!held.flash_object.empty() && name == held.flash_object));
    };
    const auto collides = [&](const std::string& name, bool visible) {
        if (listed(config_.collider_exclude, name)) {
            return false;
        }
        if (listed(config_.colliders, name)) {
            return true;
        }
        // An object made while running asks for its own body, or for none.
        return all_static && visible && !in_view_model(name) && rigid_sources.count(name) == 0 &&
               !LiveWorld::sceneSpawns().owns(name);
    };
    ghost_mesh_count_ = 0;
    ghost_mesh_sample_.clear();
    std::unordered_set<std::string> ghost_seen;

    // Bind any authored terrain collider via Jolt HeightFieldShape directly
    // from TerrainObject::heightmap (zero triangle-soup duplication).
    std::unordered_set<std::string> terrain_heightfield_names;
    for (const auto& t : TerrainManager::getInstance().getTerrains()) {
        if (t.heightmap.data.empty() || t.heightmap.scale_xz <= 0.0f ||
            t.heightmap.width < 2 || t.heightmap.height < 2) {
            continue;
        }
        if (!collides(t.name, true)) {
            continue;
        }
        const int src_w = t.heightmap.width;
        const int src_h = t.heightmap.height;
        // Keep every authored sample: a coarser collider puts the player above or
        // below the ground they see (256 samples over 2.4 km lost a 1.8 m trail).
        // Jolt wants a square grid; a multiple of 4 gives its 4x4 blocks.
        const uint32_t n = (static_cast<uint32_t>((std::max)(src_w, src_h)) + 3u) / 4u * 4u;
        JoltBodyDesc hf_desc;
        hf_desc.shape = JoltShapeType::HeightField;
        hf_desc.motion_type = JoltMotionType::Static;
        hf_desc.dynamic = false;
        hf_desc.heightfield_sample_count = n;
        hf_desc.heightfield_samples.resize(static_cast<size_t>(n) * static_cast<size_t>(n));
        if (static_cast<int>(n) == src_w && static_cast<int>(n) == src_h) {
            hf_desc.heightfield_samples = t.heightmap.data;
        } else {
            for (uint32_t z = 0; z < n; ++z) {
                const float v = static_cast<float>(z) / static_cast<float>(n - 1);
                const float fz = v * static_cast<float>(src_h - 1);
                const int z0 = std::clamp(static_cast<int>(fz), 0, src_h - 1);
                const int z1 = (std::min)(z0 + 1, src_h - 1);
                const float tz = fz - static_cast<float>(z0);
                for (uint32_t x = 0; x < n; ++x) {
                    const float u = static_cast<float>(x) / static_cast<float>(n - 1);
                    const float fx = u * static_cast<float>(src_w - 1);
                    const int x0 = std::clamp(static_cast<int>(fx), 0, src_w - 1);
                    const int x1 = (std::min)(x0 + 1, src_w - 1);
                    const float tx = fx - static_cast<float>(x0);
                    const float h00 = t.heightmap.data[static_cast<size_t>(z0) * src_w + x0];
                    const float h10 = t.heightmap.data[static_cast<size_t>(z0) * src_w + x1];
                    const float h01 = t.heightmap.data[static_cast<size_t>(z1) * src_w + x0];
                    const float h11 = t.heightmap.data[static_cast<size_t>(z1) * src_w + x1];
                    const float h0 = h00 + (h10 - h00) * tx;
                    const float h1 = h01 + (h11 - h01) * tx;
                    hf_desc.heightfield_samples[static_cast<size_t>(z) * n + x] =
                        h0 + (h1 - h0) * tz;
                }
            }
        }
        float sx = 1.0f;
        float sy = 1.0f;
        float sz = 1.0f;
        if (t.transform) {
            const Matrix4x4 m = t.transform->getFinal();
            hf_desc.transform = m;
            sx = Vec3(m.m[0][0], m.m[1][0], m.m[2][0]).length();
            sy = Vec3(m.m[0][1], m.m[1][1], m.m[2][1]).length();
            sz = Vec3(m.m[0][2], m.m[1][2], m.m[2][2]).length();
            if (sx <= 1e-5f) sx = 1.0f;
            if (sy <= 1e-5f) sy = 1.0f;
            if (sz <= 1e-5f) sz = 1.0f;
        }
        const float step_xz = t.heightmap.scale_xz / static_cast<float>(n - 1);
        hf_desc.heightfield_scale = Vec3(step_xz * sx, t.heightmap.scale_y * sy, step_xz * sz);
        const JoltBodyHandle hf_handle = active_world->createBody(hf_desc);
        if (hf_handle != kInvalidBody) {
            owned_collider_bodies_.push_back(hf_handle);
            owned_collider_names_.emplace_back(hf_handle, t.name);
            terrain_heightfield_names.insert(t.name);
        }
    }

    // One static mesh body per collider object (F5): a ray hit then names the object.
    std::vector<std::pair<std::string, JoltBodyDesc>> collider_descs;
    const std::string prefix = character_ + "_";
    std::vector<std::string> body_meshes;
    for (const auto& object : scene.world.objects) {
        const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (!mesh || !mesh->geometry || !mesh->transform) {
            continue;
        }
        if (!character_.empty() && mesh->nodeName.compare(0, prefix.size(), prefix) == 0) {
            if (std::find(transforms_.begin(), transforms_.end(), mesh->transform) ==
                transforms_.end()) {
                transforms_.push_back(mesh->transform);
                initial_transforms_.push_back(mesh->transform->current);
            }
            if (mesh->visible && std::find(body_meshes.begin(), body_meshes.end(),
                                           mesh->nodeName) == body_meshes.end()) {
                body_meshes.push_back(mesh->nodeName);
            }
            continue;
        }
        if (terrain_heightfield_names.count(mesh->nodeName) != 0) {
            continue;
        }
        const auto* points = mesh->geometry->get_positions_orig();
        const auto count = mesh->geometry->get_positions_orig_count();
        if (!collides(mesh->nodeName, mesh->visible)) {
            // A visible, physical-looking mesh nothing collides with: a ghost.
            if (mesh->visible && points && count > 0 && !in_view_model(mesh->nodeName) &&
                rigid_sources.count(mesh->nodeName) == 0 &&
                ghost_seen.insert(mesh->nodeName).second) {
                ++ghost_mesh_count_;
                if (ghost_mesh_sample_.size() < 8) {
                    ghost_mesh_sample_.push_back(mesh->nodeName);
                }
            }
            continue;
        }
        if (!points || count == 0) {
            continue;
        }
        auto slot = std::find_if(collider_descs.begin(), collider_descs.end(),
                                 [&](const auto& entry) { return entry.first == mesh->nodeName; });
        if (slot == collider_descs.end()) {
            JoltBodyDesc fresh;
            fresh.shape = JoltShapeType::Mesh;
            fresh.motion_type = JoltMotionType::Static;
            fresh.dynamic = false;
            collider_descs.emplace_back(mesh->nodeName, std::move(fresh));
            slot = collider_descs.end() - 1;
        }
        JoltBodyDesc& desc = slot->second;
        const auto base = static_cast<uint32_t>(desc.mesh_vertices.size());
        const auto& world = mesh->transform->getFinal();
        for (size_t i = 0; i < count; ++i) {
            desc.mesh_vertices.push_back(world.transform_point(points[i]));
        }
        const auto& indices = mesh->geometry->indices;
        for (size_t i = 0; i + 2 < indices.size(); i += 3) {
            if (indices[i] < count && indices[i + 1] < count && indices[i + 2] < count) {
                for (size_t j = 0; j < 3; ++j) {
                    desc.mesh_indices.push_back(base + indices[i + j]);
                }
            }
        }
    }
    for (auto& [name, desc] : collider_descs) {
        if (desc.mesh_indices.empty()) {
            continue;
        }
        const JoltBodyHandle mesh_handle = active_world->createBody(desc);
        if (mesh_handle == kInvalidBody) {
            reset();
            return false;
        }
        owned_collider_bodies_.push_back(mesh_handle);
        owned_collider_names_.emplace_back(mesh_handle, name);
    }
    if (!config_.scatter_contacts.empty()) {
        scatter_contacts_ = std::make_unique<ScatterContacts>();
        if (!scatter_contacts_->prepare(config_,*active_world,owned_collider_bodies_,owned_collider_names_)) {
            reset();
            return false;
        }
    }
    if ((!character_.empty() && transforms_.empty()) || owned_collider_bodies_.empty()) {
        reset();
        return false;
    }
    active_world->optimizeBroadPhase();
    spawn_ = feet_ = previous_feet_ = config_.spawn;
    const auto up = upAt(feet_);
    JoltCharacterDesc character;
    character.radius = config_.capsule_radius;
    character.height = config_.capsule_height;
    character.max_slope_deg = config_.max_slope_deg;
    character.mass = config_.mass_kg;
    character.max_strength = config_.push_strength_n;
    character.feet = feet_;
    character.up = up;
    character_handle_ = active_world->createCharacter(character);
    if (character_handle_ == kInvalidCharacter) {
        reset();
        return false;
    }
    active_world->setCharacterFeet(character_handle_, feet_);
    spawn_forward_ = turn(tangent(camera.lookat - camera.lookfrom, up), up,
                          config_.spawn_yaw * kDegrees);
    reference_forward_ = facing_ = spawn_forward_;
    spawn_inverse_ = frame(spawn_, up, spawn_forward_).inverse();
    scene_ = &scene;
    prepared_ = true;
    if (!character_.empty()) {
        play(0);
        if (clip_ != 0) {
            reset();
            return false;
        }
    }
    if (firstPerson()) {
        pitch_ = 0.f;
        eye_height_ = config_.first_person.eye_height;
        if (config_.first_person.fov_deg > 0.f) {
            camera.vfov = camera.fov = config_.first_person.fov_deg;   // hosts restore it
        }
        if (config_.first_person.body == FirstPersonBody::Hidden) {
            for (const auto& name : body_meshes) {   // hidden from every ray, shadows too
                if (rtapi::setObjectVisible(name, false).ok) {
                    hidden_meshes_.push_back(name);
                }
            }
        } else if (config_.first_person.body == FirstPersonBody::ShadowOnly) {
            for (const auto& name : body_meshes) {   // camera blind to it, shadow kept
                rtapi::ObjectRayVisibility previous;
                if (!rtapi::getObjectRayVisibility(name, previous).ok) {
                    continue;
                }
                if (rtapi::setObjectRayVisibility(name, false, true).ok) {
                    shadow_only_meshes_.push_back({name, previous.camera, previous.shadow});
                }
            }
        }
        if (prepareViewModel(scene)) {   // a missing object is reported in status, not fatal
            const auto& held = config_.first_person.view_model;
            view_model_anim_.prepare(scene, held.animations, held.object);
        }
    }
    {
        const std::string rig_char = firstPerson()
            ? (!config_.first_person.view_model.character.empty()
                   ? config_.first_person.view_model.character
                   : config_.first_person.view_model.object)
            : config_.character;
        if (!rig_char.empty()) {
            nlohmann::json phys_out;
            std::string phys_err;
            (void)PhysicalAnimation::command(
                scene, "configure",
                {{"character", rig_char},
                 {"target", playerName()},
                 {"max_deg", 16.0f},
                 {"frequency_hz", 4.2f},
                 {"propagation", 0.45f},
                 {"event_strength", 0.70f}},
                phys_out, phys_err);
        }
    }
    base_fov_ = current_fov_ = camera.vfov;
    aim_dof_.capture(camera);
    updateCamera(camera, 0.f);
    // The view-model is NOT placed here: Studio Playtest captures its Stop snapshot
    // right after prepare(), and a held pose in that snapshot is what Stop would
    // "restore" (the item then stays shrunk at the eye, and the next prepare reads it
    // as authored). The first tick places it, before the first frame is drawn.
    return true;
}

// View-model (F6). Collects the object's meshes (exact node name, or "<object>_..." parts),
// keeps their layout about the first part's origin, and precomputes the camera-relative
// matrix so a frame costs one multiply per part. Ray visibility goes camera-only (no shadow).
bool PlayerCharacterController::prepareViewModel(const SceneData& scene) {
    const ViewModelConfig& vm = config_.first_person.view_model;
    if (vm.object.empty()) {
        return false;
    }
    const std::string prefix = vm.object + "_";
    std::vector<std::shared_ptr<TriangleMesh>> meshes;
    for (const auto& object : scene.world.objects) {
        const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (mesh && mesh->transform &&
            (mesh->nodeName == vm.object || mesh->nodeName.compare(0, prefix.size(), prefix) == 0)) {
            meshes.push_back(mesh);
        }
    }
    auto anchor = std::find_if(meshes.begin(), meshes.end(), [&](const auto& mesh) {
        return mesh->nodeName == vm.object;
    });
    if (anchor == meshes.end()) {
        anchor = std::find_if(meshes.begin(), meshes.end(), [&](const auto& mesh) {
            return mesh->nodeName != vm.flash_object;
        });
    }
    if (anchor == meshes.end()) {
        return false;
    }
    const Matrix4x4 first = (*anchor)->transform->getFinal();
    const Vec3 pivot(first.m[0][3], first.m[1][3], first.m[2][3]);
    const Matrix4x4 placement = Matrix4x4::translation(vm.offset) *
        Matrix4x4::rotationZ(vm.rotation_deg.z * kDegrees) *
        Matrix4x4::rotationY(vm.rotation_deg.y * kDegrees) *
        Matrix4x4::rotationX(vm.rotation_deg.x * kDegrees);
    float nearest_z = -std::numeric_limits<float>::max();   // camera space, -z is ahead
    std::vector<std::string> nodes;
    for (const auto& mesh : meshes) {
        const auto& handle = mesh->transform;
        const Matrix4x4 local = Matrix4x4::translation(Vec3(0.f) - pivot) * handle->getFinal();
        if (mesh->geometry) {
            const auto* points = mesh->geometry->get_positions_orig();
            const auto count = mesh->geometry->get_positions_orig_count();
            const Matrix4x4 to_camera = placement * local;
            for (size_t i = 0; points && i < count; ++i) {
                nearest_z = (std::max)(nearest_z, to_camera.transform_point(points[i]).z);
            }
        }
        if (std::find(nodes.begin(), nodes.end(), mesh->nodeName) == nodes.end()) {
            nodes.push_back(mesh->nodeName);
        }
        const auto piece = std::find_if(view_model_pieces_.begin(), view_model_pieces_.end(),
                                        [&](const ViewModelPiece& p) {
                                            return p.transform == handle;
                                        });
        const bool flash = mesh->nodeName == vm.flash_object;
        if (piece == view_model_pieces_.end()) {
            // final = current * base, so current = wanted_final * base^-1.
            view_model_pieces_.push_back(
                {handle, handle->current, placement * local * handle->base.inverse(),
                 flash});
        } else {
            piece->flash_only &= flash;
        }
    }
    view_model_near_ = nearest_z > -std::numeric_limits<float>::max()
        ? -nearest_z * vm.depth_scale : 0.f;
    for (const auto& name : nodes) {   // held item: seen by the camera, casts no shadow
        rtapi::ObjectRayVisibility previous;
        if (!rtapi::getObjectRayVisibility(name, previous).ok) {
            continue;
        }
        const bool flash = name == vm.flash_object;
        if (rtapi::setRuntimeObjectRayVisibility(name, !flash, false).ok) {
            view_model_rays_.push_back({name, previous.camera, previous.shadow});
            view_model_flash_ready_ |= flash && previous.visible;
        }
    }
    return true;
}

// Places the view-model for the camera pose just written (with bob/shake: it is held).
// Camera space -> world: C = [u v w eye]; K scales x/y by tan(cam/2)/tan(vm/2) (its own FOV)
// and everything by depth_scale toward the eye (same image, nearer than any wall).
bool PlayerCharacterController::updateViewModel(const Camera& camera) {
    if (view_model_pieces_.empty()) {
        return false;
    }
    const ViewModelConfig& vm = config_.first_person.view_model;
    float ratio = 1.f;
    if (vm.fov_deg > 0.f && camera.vfov > 0.f) {
        ratio = std::tan(.5f * camera.vfov * kDegrees) / std::tan(.5f * vm.fov_deg * kDegrees);
    }
    view_model_fov_ratio_ = ratio;
    auto to_world = Matrix4x4::identity();
    for (int axis = 0; axis < 3; ++axis) {
        to_world.m[axis][0] = camera.u[axis];
        to_world.m[axis][1] = camera.v[axis];
        to_world.m[axis][2] = camera.w[axis];
        to_world.m[axis][3] = camera.lookfrom[axis];
    }
    const float s = vm.depth_scale;
    const Matrix4x4 eye_space = to_world * Matrix4x4::scaling(s * ratio, s * ratio, s);
    const Vec3 aim_offset = viewModelPresentationOffset(vm.presentation, vm.offset, aim_blend_);
    // Clearance (P2): pull back and tilt the muzzle up about the grip pivot (vm.offset), in true-
    // scale camera space before K. Camera -z is forward, +y up, +z toward the eye, and
    // rotationX(+a) sends (0,0,-L) to (0, L sin a, ...), so a positive angle raises the muzzle.
    const auto& cl = vm.clearance;
    Matrix4x4 clearance_map = Matrix4x4::identity();
    const bool clearing = cl.length_m > 0.f && clearance_obstruction_ > 1e-4f;
    if (clearing) {
        const float retract = cl.retract_m > 0.f ? cl.retract_m : cl.length_m * .6f;
        clearance_map =
            Matrix4x4::translation(aim_offset + Vec3(0.f, 0.f, retract * clearance_obstruction_)) *
            Matrix4x4::rotationX(cl.raise_deg * kDegrees * clearance_obstruction_) *
            Matrix4x4::translation(Vec3(0.f) - aim_offset);
    }
    const Matrix4x4 placement =
        eye_space * clearance_map * Matrix4x4::translation(aim_offset - vm.offset);
    bool moved = false;
    for (const auto& piece : view_model_pieces_) {
        if (piece.flash_only && view_model_flash_remaining_ <= 0.f) {
            continue;
        }
        const Matrix4x4 current = placement * piece.camera_relative;
        if (!same(piece.transform->current, current)) {
            piece.transform->setCurrent(current);
            moved = true;
        }
    }
    return moved;
}

// Probes the view for a wall from the steady eye (the same pose the fire ray uses) and smooths
// the 0..1 obstruction that updateViewModel() and updateFire() consume. First person only.
void PlayerCharacterController::updateClearance(float dt) {
    const auto& cl = config_.first_person.view_model.clearance;
    float target = 0.f;
    float hit_distance = -1.f;
    if (cl.length_m > 0.f && firstPerson() && !view_model_pieces_.empty()) {
        Vec3 direction = steady_target_ - steady_eye_;
        JoltWorld* world = activeCollisionWorld();
        if (world && direction.length_squared() > kSmall) {
            RaycastHit hit;
            if (world->sphereCast(steady_eye_, cl.radius_m, direction.normalize(), cl.length_m, hit)) {
                hit_distance = hit.distance;
                target = std::clamp((cl.length_m - hit.distance) / cl.length_m, 0.f, 1.f);
            }
        }
    }
    clearance_hit_distance_ = hit_distance;
    if (std::abs(target - clearance_target_) >= .02f || target == 0.f || target == 1.f) {
        clearance_target_ = target;   // hysteresis: ignore sub-2% jitter, but always reach the ends
    }
    if (cl.response_s > 0.f && dt > 0.f) {
        clearance_obstruction_ +=
            (clearance_target_ - clearance_obstruction_) * (1.f - std::exp(-dt / cl.response_s));
    } else {
        clearance_obstruction_ = clearance_target_;
    }
}

bool PlayerCharacterController::updateViewModelFlash() {
    const bool show = view_model_flash_ready_ && view_model_flash_remaining_ > 0.f;
    if (show == view_model_flash_active_) {
        return false;
    }
    const auto& name = config_.first_person.view_model.flash_object;
    if (!rtapi::setRuntimeObjectRayVisibility(name, show, false).ok) {
        return false;
    }
    view_model_flash_active_ = show;
    return true;
}

void PlayerCharacterController::look(float dx, float dy) {
    Game::inputRecorderNoteLook(dx, dy);
    const float scale = 1.f + (config_.aim.look_scale - 1.f) * aim_blend_;
    dx *= scale;
    dy *= scale;
    yaw_ = std::remainder(yaw_ + dx, 6.2831853f);
    const float pitch_delta = config_.invert_mouse_y ? dy : -dy;
    if (firstPerson()) {
        pitch_ = std::clamp(pitch_ + pitch_delta, config_.first_person.pitch_min_deg * kDegrees,
                            config_.first_person.pitch_max_deg * kDegrees);
    } else {
        pitch_ = std::clamp(pitch_ + pitch_delta, -.5f, .65f);   // orbit range
    }
}

bool PlayerCharacterController::requestInteraction() {
    if (!prepared_ || suspended_ || config_.reach_distance <= 0.f || reaching_) {
        return false;
    }
    interact_pending_ = true;
    Game::inputRecorderNotePress(static_cast<int>(PlayerInputAction::Interact));
    return true;
}

bool PlayerCharacterController::requestFire() {
    if (!prepared_ || suspended_ || config_.fire.range <= 0.f) {
        return false;
    }
    fire_pending_ = true;
    Game::inputRecorderNotePress(static_cast<int>(PlayerInputAction::Fire));
    return true;
}

bool PlayerCharacterController::requestReload() {
    if (!prepared_ || suspended_) {
        return false;
    }
    post("character.reload", 1.f);
    view_model_anim_.trigger(ViewModelAnimState::Reload);
    Game::inputRecorderNotePress(static_cast<int>(PlayerInputAction::Reload));
    return true;
}

bool PlayerCharacterController::requestJump() {
    if (!prepared_ || suspended_ || config_.jump_speed <= 0.f || reaching_) {
        return false;
    }
    jump_pending_ = true;
    jump_timer_ = config_.jump_buffer_s;
    Game::inputRecorderNotePress(static_cast<int>(PlayerInputAction::Jump));
    return true;
}

bool PlayerCharacterController::injectVirtualInput(
    const VirtualInputCommand& command, bool replace) {
    if (!prepared_) {
        return false;
    }
    return virtual_input_.push(command, replace);
}

void PlayerCharacterController::clearVirtualInput() {
    virtual_input_.clear();
    virtual_sprint_ = virtual_crouch_ = false;
    virtual_lean_ = 0.f;
}

nlohmann::json PlayerCharacterController::virtualInputStatus() const {
    const bool using_shared = !fallback_world_ && (activeCollisionWorld() != nullptr);
    return {
        {"active", virtual_input_.active()},
        {"queued", virtual_input_.queuedCount()},
        {"remaining_seconds", virtual_input_.remainingSeconds()},
        {"ready", prepared_},
        {"suspended", suspended_},
        {"shared_physics_world", using_shared},
        {"owned_colliders", owned_collider_bodies_.size()},
        {"scatter_unresolved", scatter_contacts_ ? scatter_contacts_->unresolved : 0u},
        {"scatter_solids", scatter_contacts_ ? scatter_contacts_->solids : 0u},
        {"scatter_touch_zones", scatter_contacts_ ? scatter_contacts_->touchCount : 0u},
        {"colliders", {{"mode", colliderModeNames[static_cast<size_t>(config_.collider_mode)]},
                       {"count", owned_collider_names_.size()},
                       {"visible_without_collider", ghost_mesh_count_},
                       {"sample", ghost_mesh_sample_}}},
        {"position", {feet_.x, feet_.y, feet_.z}},
        {"ticks", ticks_},
        {"virtual_looks_applied", virtual_looks_applied_},
        {"virtual_look_total_dx", virtual_look_total_dx_},
        {"yaw", yaw_},
        {"pitch", pitch_},
        {"yaw_deg", yaw_ / kDegrees},
        {"pitch_deg", pitch_ / kDegrees},
        {"on_ground", character_on_ground_},
        {"on_steep", character_on_steep_},
        {"ground_normal", {ground_normal_.x, ground_normal_.y, ground_normal_.z}},
        {"velocity", {character_velocity_.x, character_velocity_.y, character_velocity_.z}},
        {"view", characterViewNames[static_cast<size_t>(config_.view)]},
        {"has_character", !character_.empty()},
        {"body_hidden_meshes", hidden_meshes_.size()},
        {"body_shadow_only_meshes", shadow_only_meshes_.size()},
        {"eye_height", firstPerson() ? eye_height_ : 0.f},
        {"eye", firstPerson() ? json{feet_.x + upAt(feet_).x * eye_height_,
                                     feet_.y + upAt(feet_).y * eye_height_,
                                     feet_.z + upAt(feet_).z * eye_height_}
                              : json(nullptr)},
        {"crouched", crouched_},
        {"crouch_blocked", crouch_blocked_},
        {"capsule_height", crouched_ ? config_.crouch_height : config_.capsule_height},
        {"lean", {{"requested", lean_requested_}, {"offset_m", lean_offset_m_},
                  {"blocked", lean_blocked_}}},
        {"last_landing_speed", last_landing_speed_},
        {"camera_effects", {{"active", camera_effects_active_},
                            {"offset", {effect_offset_.x, effect_offset_.y, effect_offset_.z}},
                            {"steady_eye", {steady_eye_.x, steady_eye_.y, steady_eye_.z}},
                            {"bob_weight", bob_weight_},
                            {"land_dip_running", land_dip_time_ >= 0.f},
                            {"shake", Game::CameraShake::status()}}},
        {"jump_pending", jump_pending_},
        {"fire", {{"enabled", config_.fire.range > 0.f},
                  {"held", fireHeld()},
                  {"mode", FireMode::automatic(config_.fire.automatic, config_.fire.mode_var)
                      ? "automatic" : "single"},
                  {"pending", fire_pending_},
                  {"cooldown_remaining", fire_cooldown_},
                  {"cost", config_.fire.cost.resource.empty() ? json(nullptr) : json{
                      {"entity", fireCostEntity()},
                      {"resource", config_.fire.cost.resource},
                      {"amount", config_.fire.cost.amount}}},
                  {"blocked", fire_blocked_},
                  {"shots", shots_},
                  {"last", shots_ == 0 ? json(nullptr) : json{
                      {"hit", last_fire_.hit},
                      {"object", last_fire_.object},
                      {"origin", {last_fire_.origin.x, last_fire_.origin.y, last_fire_.origin.z}},
                      {"direction", {last_fire_.direction.x, last_fire_.direction.y,
                                     last_fire_.direction.z}},
                      {"point", {last_fire_.point.x, last_fire_.point.y, last_fire_.point.z}},
                      {"normal", {last_fire_.normal.x, last_fire_.normal.y, last_fire_.normal.z}},
                      {"distance", last_fire_.distance}}}}},
        {"aim", {{"held", aiming_}, {"blend", aim_blend_}, {"fov_deg", current_fov_},
                 {"base_fov_deg", base_fov_}, {"dof_active", aim_dof_.active()},
                 {"focus_dist", aim_dof_.focusDist()}}},
        {"view_model", {{"object", config_.first_person.view_model.object},
                        {"active", !view_model_pieces_.empty()},
                        {"pieces", view_model_pieces_.size()},
                        {"camera_only", view_model_rays_.size() -
                            static_cast<size_t>(view_model_flash_ready_ && !view_model_flash_active_)},
                        {"near_m", view_model_near_},
                        {"fov_ratio", view_model_fov_ratio_},
                        {"reticle_offset", {reticle_offset_.x, reticle_offset_.y}},
                        {"flash", {{"object", config_.first_person.view_model.flash_object},
                                   {"ready", view_model_flash_ready_},
                                   {"active", view_model_flash_active_},
                                   {"remaining_s", view_model_flash_remaining_},
                                   {"pulses", view_model_flash_pulses_}}},
                        {"depth_scale", config_.first_person.view_model.depth_scale},
                        {"animation", view_model_anim_.status()},
                        {"clearance", {{"obstruction", clearance_obstruction_},
                                       {"target", clearance_target_},
                                       {"hit_distance_m", clearance_hit_distance_},
                                       {"fire_refused", clearance_fire_refused_}}}}},
        {"gamepad_connected", pad_.connected},
        {"relative_mouse", SDL_GetRelativeMouseMode() == SDL_TRUE}
    };
}

bool PlayerCharacterController::actionDown(PlayerInputAction action) const {
    if (action == PlayerInputAction::Sprint && virtual_sprint_) {
        return true;
    }
    const auto index = static_cast<size_t>(action);
    const auto& bindings = config_.input_bindings.keys[index];
    return std::any_of(bindings.begin(), bindings.end(), [this](SDL_Scancode key) {
        return keys_down_[static_cast<size_t>(key)];
    });
}

bool PlayerCharacterController::handleEvent(const SDL_Event& event, bool ui_captures_input) {
    if (!config_.enabled || !prepared_) {
        return false;
    }
    if (Game::inputReplayActive()) {
        return false;   // a replay owns the input
    }
    if (event.type == SDL_WINDOWEVENT && event.window.event == SDL_WINDOWEVENT_FOCUS_LOST) {
        clearInput();
        return false;
    }
    if (ui_captures_input) {
        clearInput();
        return false;
    }
    if (event.type == SDL_KEYDOWN || event.type == SDL_KEYUP) {
        const bool down = event.type == SDL_KEYDOWN;
        if (event.key.keysym.mod & (KMOD_CTRL | KMOD_ALT | KMOD_GUI)) {
            clearInput();
            return false;
        }
        const auto key = event.key.keysym.scancode;
        const auto& actions = config_.input_bindings.keys;
        for (size_t i = 0; i < actions.size(); ++i) {
            const auto& bindings = actions[i];
            if (std::find(bindings.begin(), bindings.end(), key) == bindings.end()) {
                continue;
            }
            if (i == static_cast<size_t>(PlayerInputAction::Interact)) {
                if (config_.reach_distance <= 0.f) {
                    return false;
                }
                if (down && !event.key.repeat) {
                    requestInteraction();
                }
            } else if (i == static_cast<size_t>(PlayerInputAction::Jump)) {
                if (config_.jump_speed <= 0.f) {
                    return false;
                }
                if (down && !event.key.repeat) {
                    requestJump();
                }
            } else if (i == static_cast<size_t>(PlayerInputAction::Fire)) {
                if (config_.fire.range <= 0.f) {
                    return false;
                }
                keys_down_[static_cast<size_t>(key)] = down;   // held, for automatic fire
                if (down && !event.key.repeat) {
                    requestFire();
                }
            } else if (i == static_cast<size_t>(PlayerInputAction::Reload)) {
                if (down && !event.key.repeat) {
                    requestReload();
                }
            } else if (i == static_cast<size_t>(PlayerInputAction::Crouch)) {
                if (config_.crouch_height <= 0.f) {
                    return false;
                }
                if (config_.crouch_toggle) {
                    if (down && !event.key.repeat) {
                        crouch_toggled_ = !crouch_toggled_;
                    }
                } else {
                    keys_down_[static_cast<size_t>(key)] = down;
                }
            } else {
                keys_down_[static_cast<size_t>(key)] = down;
            }
            return true;
        }
    }
    if ((event.type == SDL_MOUSEBUTTONDOWN || event.type == SDL_MOUSEBUTTONUP) &&
        event.button.which != SDL_TOUCH_MOUSEID) {
        const auto& bindings = config_.input_bindings;
        const bool down = event.type == SDL_MOUSEBUTTONDOWN;
        // First person looks with the locked cursor; the look button stays free for the game.
        if (!firstPerson() && event.button.button == bindings.look_mouse_button) {
            look_dragging_ = down;
            return true;
        }
        if (event.button.button == bindings.interact_mouse_button && config_.reach_distance > 0.f) {
            if (down) {
                requestInteraction();
            }
            return true;
        }
        if (bindings.fire_mouse_button != 0 && event.button.button == bindings.fire_mouse_button &&
            config_.fire.range > 0.f) {
            fire_mouse_down_ = down;
            if (down) {
                requestFire();
            }
            return true;
        }
        if (bindings.aim_mouse_button != 0 && event.button.button == bindings.aim_mouse_button) {
            aim_mouse_down_ = down;
            return true;
        }
    }
    if (event.type == SDL_MOUSEMOTION && event.motion.which != SDL_TOUCH_MOUSEID &&
        (look_dragging_ || (wantsRelativeMouse() && SDL_GetRelativeMouseMode()))) {
        look(event.motion.xrel * config_.mouse_sensitivity,
             event.motion.yrel * config_.mouse_sensitivity);
        return true;
    }
    if (event.type == SDL_FINGERDOWN && event.tfinger.y >= .60f) {
        if (!move_touch_ && event.tfinger.x <= .32f) {
            move_touch_ = true;
            move_finger_ = event.tfinger.fingerId;
            touch_start_x_ = event.tfinger.x;
            touch_start_y_ = event.tfinger.y;
            return true;
        }
        if (!look_touch_ && event.tfinger.x >= .68f) {
            look_touch_ = true;
            look_finger_ = event.tfinger.fingerId;
            return true;
        }
    }
    if (event.type == SDL_FINGERMOTION || event.type == SDL_FINGERUP) {
        if (move_touch_ && event.tfinger.fingerId == move_finger_) {
            move_touch_ = event.type == SDL_FINGERMOTION;
            touch_x_ = move_touch_ ? (event.tfinger.x - touch_start_x_) * 14.f : 0.f;
            touch_y_ = move_touch_ ? (touch_start_y_ - event.tfinger.y) * 14.f : 0.f;
            return true;
        }
        if (look_touch_ && event.tfinger.fingerId == look_finger_) {
            look_touch_ = event.type == SDL_FINGERMOTION;
            if (look_touch_) {
                look(event.tfinger.dx * 4.f, event.tfinger.dy * 4.f);
            }
            return true;
        }
    }
    if (event.type == SDL_FINGERDOWN && config_.reach_distance > 0.f) {
        requestInteraction();
        return true;
    }
    return false;
}

Vec3 PlayerCharacterController::viewHeading(const Vec3& up) const {
    return turn(tangent(reference_forward_, up), up, yaw_);
}

bool PlayerCharacterController::sprinting() const {
    return !crouched_ && (actionDown(PlayerInputAction::Sprint) || pad_.sprint_down);
}

bool PlayerCharacterController::crouchWanted() const {
    if (config_.crouch_height <= 0.f) {
        return false;
    }
    return crouch_toggled_ || virtual_crouch_ || pad_.crouch_down ||
           (!config_.crouch_toggle && actionDown(PlayerInputAction::Crouch));
}

void PlayerCharacterController::post(const char* type, float value) const {
    Game::Event event;
    event.type = type;
    event.target = character_.empty() ? std::string("player") : character_;
    event.position[0] = feet_.x;
    event.position[1] = feet_.y;
    event.position[2] = feet_.z;
    event.normal[0] = ground_normal_.x;
    event.normal[1] = ground_normal_.y;
    event.normal[2] = ground_normal_.z;
    event.value = value;
    Game::postEvent(std::move(event));
}

std::string PlayerCharacterController::playerName() const {
    return character_.empty() ? std::string("player") : character_;
}

std::string PlayerCharacterController::fireCostEntity() const {
    return config_.fire.cost.entity.empty() ? playerName() : config_.fire.cost.entity;
}

void PlayerCharacterController::postAt(const char* type, const std::string& target,
                                       const std::string& other, const Vec3& position,
                                       const Vec3& normal, float value) const {
    Game::Event event;
    event.type = type;
    event.target = target;
    event.other = other;
    event.position[0] = position.x;
    event.position[1] = position.y;
    event.position[2] = position.z;
    event.normal[0] = normal.x;
    event.normal[1] = normal.y;
    event.normal[2] = normal.z;
    event.value = value;
    Game::postEvent(std::move(event));
}

// Controller colliders first (one body per object), then scene rigid bodies.
std::string PlayerCharacterController::bodyName(uint32_t body) const {
    for (const auto& [handle, name] : owned_collider_names_) {
        if (handle == body) {
            return name;
        }
    }
    if (!fallback_world_) {
        if (const auto rbs = shared_physics_system_.lock()) {
            return rbs->sourceNameForHandle(body);
        }
    }
    return {};
}

bool PlayerCharacterController::fireHeld() const {
    return virtual_fire_ || fire_mouse_down_ || pad_.fire_down ||
           actionDown(PlayerInputAction::Fire);
}

bool PlayerCharacterController::aimHeld() const {
    return virtual_aim_ || aim_mouse_down_ || pad_.aim_down || actionDown(PlayerInputAction::Aim);
}

void PlayerCharacterController::updateAim(float dt) {
    const bool held = aimHeld();
    if (held != aiming_) {
        aiming_ = held;
        post("character.aim", held ? 1.f : 0.f);
        view_model_anim_.trigger(held ? ViewModelAnimState::AimIn : ViewModelAnimState::AimOut);
    }
    const float wanted = held ? 1.f : 0.f;
    const float rate = config_.aim.transition_s > 0.f ? dt / config_.aim.transition_s : 1.f;
    aim_blend_ += std::clamp(wanted - aim_blend_, -rate, rate);
}

// Blends the camera FOV toward aim.fov_deg. With aim.fov_deg 0 the FOV is never touched.
bool PlayerCharacterController::applyAimFov(Camera& camera) {
    if (config_.aim.fov_deg <= 0.f || base_fov_ <= 0.f) {
        return false;
    }
    const float t = aim_blend_ * aim_blend_ * (3.f - 2.f * aim_blend_);
    const float fov = base_fov_ + (config_.aim.fov_deg - base_fov_) * t;
    if (std::abs(fov - current_fov_) < 1e-4f && std::abs(camera.vfov - fov) < 1e-4f) {
        return false;
    }
    camera.vfov = camera.fov = current_fov_ = fov;
    camera.update_camera_vectors();
    camera.markDirty();
    return true;
}

void PlayerCharacterController::updateFire(float dt, const Camera& camera) {
    const float overrun = FireCadence::advance(fire_cooldown_, dt);
    if (config_.fire.range <= 0.f) {
        fire_pending_ = false;
        return;
    }
    const bool pressed = fire_pending_;
    const bool automatic = fireHeld() && FireMode::automatic(config_.fire.automatic,
                                                            config_.fire.mode_var);
    if ((!pressed && !automatic) || FireCadence::coolingDown(fire_cooldown_)) {
        return;
    }
    fire_pending_ = false;
    // Tool jammed into a wall: refuse before cost, cooldown or ray. The event reuses
    // character.fire_blocked with other = "clearance" (cost refusals carry the resource name).
    if (config_.first_person.view_model.clearance.length_m > 0.f &&
        clearance_obstruction_ >= config_.first_person.view_model.clearance.fire_block) {
        ++clearance_fire_refused_;
        if (pressed) {
            postAt("character.fire_blocked", playerName(), "clearance", steady_eye_,
                   Vec3(0.f, 1.f, 0.f), clearance_obstruction_);
        }
        return;
    }
    fire_cooldown_ = FireCadence::next(config_.fire.cooldown_s, overrun, automatic && !pressed);
    if (!config_.fire.cost.resource.empty()) {
        std::vector<Game::Event> emitted;
        std::string error;
        const bool paid = Game::components().resourceConsume(
            fireCostEntity(), config_.fire.cost.resource, config_.fire.cost.amount, emitted,
            error);
        for (auto& event : emitted) {
            Game::postEvent(std::move(event));
        }
        if (!paid) {
            ++fire_blocked_;
            // One event per press; a held automatic trigger does not repeat it.
            if (pressed) {
                postAt("character.fire_blocked", playerName(), config_.fire.cost.resource,
                       steady_eye_, Vec3(0.f, 1.f, 0.f), 0.f);
            }
            return;
        }
    }
    fireShot(camera);
}

// The ray uses the steady pose of the camera just written: bob, dip and shake never aim it.
void PlayerCharacterController::fireShot(const Camera& camera) {
    Vec3 direction = steady_target_ - steady_eye_;
    if (direction.length_squared() < kSmall) {
        return;
    }
    direction = direction.normalize();
    const float camera_half_height = std::tan(.5f * camera.vfov * kDegrees);
    direction = (direction + camera_half_height *
                 (camera.u * reticle_offset_.x + camera.v * reticle_offset_.y)).normalize();
    FireRecord record;
    record.origin = steady_eye_;
    record.direction = direction;
    record.point = steady_eye_ + direction * config_.fire.range;
    record.distance = config_.fire.range;
    if (JoltWorld* world = activeCollisionWorld()) {
        resolvePosedContact(scene_, *world, record, [this](uint32_t body) {
            return bodyName(body);
        });
    }
    last_fire_ = record;
    ++shots_;
    view_model_anim_.trigger(ViewModelAnimState::Fire);
    if (view_model_flash_ready_ && config_.first_person.view_model.flash_duration_s > 0.f) {
        view_model_flash_remaining_ = config_.first_person.view_model.flash_duration_s;
        ++view_model_flash_pulses_;
    }
    const std::string player = playerName();
    // Launch sounds originate at the shooter. character.hit keeps the impact position.
    postAt("character.fire", player, record.object, record.origin, record.normal,
           record.hit ? 1.f : 0.f);
    if (!view_model_pieces_.empty()) {
        const auto& vm = config_.first_person.view_model;
        emitViewModelShotSockets(vm.presentation,
            viewModelPresentationOffset(vm.presentation, vm.offset, aim_blend_),
            vm.rotation_deg, camera, player);
    }
    if (record.hit) {
        // character.hit: target = the object hit (rule: entity.damage {entity:"$target"}).
        postAt("character.hit", record.object, player, record.point, record.normal,
               record.distance);
    }
}

// Runs inside the fixed step, before the motor. Shrinking always succeeds; standing up
// is refused while the standing capsule would overlap geometry (low ceiling).
void PlayerCharacterController::stepCrouch() {
    JoltWorld* world = activeCollisionWorld();
    if (!world || character_handle_ == kInvalidCharacter) {
        return;
    }
    const bool want = crouchWanted();
    if (want && !crouched_) {
        if (world->setCharacterCapsule(character_handle_, config_.capsule_radius,
                                       config_.crouch_height, false)) {
            crouched_ = true;
            crouch_blocked_ = false;
            post("character.crouched", 1.f);
        }
    } else if (!want && crouched_) {
        if (world->setCharacterCapsule(character_handle_, config_.capsule_radius,
                                       config_.capsule_height, true)) {
            crouched_ = false;
            crouch_blocked_ = false;
            post("character.crouched", 0.f);
        } else {
            crouch_blocked_ = true;
        }
    } else if (!want) {
        crouch_blocked_ = false;
    }
}

bool PlayerCharacterController::stepCharacter(const Vec3& input, float dt) {
    JoltWorld* world = activeCollisionWorld();
    if (!world || character_handle_ == kInvalidCharacter) {
        jump_pending_ = false;
        return false;
    }
    if (scatter_contacts_) {
        scatter_contacts_->refresh(config_, *world, owned_collider_bodies_, owned_collider_names_);
    }
    stepCrouch();
    const Vec3 up = upAt(feet_);
    Vec3 target(0.0f);
    Vec3 heading = tangent(facing_, up);
    float commanded = 0.f;
    if (input.length_squared() >= kSmall) {
        heading = (config_.camera_relative_movement || firstPerson())
            ? viewHeading(up) : tangent(facing_, up);
        const Vec3 right = Vec3::cross(heading, up);
        const Vec3 direction = tangent(heading * input.z + right * input.x, up);
        const float speed = crouched_ ? config_.crouch_speed
                          : sprinting() ? config_.run_speed : config_.move_speed;
        commanded = speed * (std::min)(1.f, input.length());
        target = direction * commanded;
    }
    // ground_accel == 0 is the legacy instant response, in the air as well.
    Vec3 desired = target;
    if (config_.ground_accel > 0.f) {
        float rate = config_.ground_accel;
        if (!character_on_ground_) {
            rate *= config_.air_control;
        } else if (commanded <= 0.f && config_.ground_decel > 0.f) {
            rate = config_.ground_decel;
        }
        desired = moveTowards(horizontal_velocity_, target, rate * dt);
    }

    JoltCharacterStep request;
    request.desired_velocity = desired;
    request.jump = jump_pending_ && config_.jump_speed > 0.f;
    request.allow_air_jump = config_.coyote_time_s > 0.f && !jumped_since_ground_ &&
                             time_since_ground_ <= config_.coyote_time_s;
    request.jump_speed = config_.jump_speed;
    request.up = up;
    request.gravity = up * -config_.gravity;   // radial worlds pull toward the centre
    request.walk_stairs = config_.step_height;
    request.stick_to_floor = config_.ground_snap;

    const bool was_on_ground = character_on_ground_;
    const float fall_speed = (std::max)(0.f, -Vec3::dot(character_velocity_, up));
    previous_feet_ = feet_;
    JoltCharacterState state;
    if (!world->stepCharacter(character_handle_, dt, request, state)) {
        jump_pending_ = false;
        return false;
    }
    feet_ = state.feet;
    character_velocity_ = state.velocity;
    character_on_ground_ = state.on_ground;
    character_on_steep_ = state.on_steep;
    ground_normal_ = state.ground_normal;
    const Vec3 next_up = upAt(feet_);
    Vec3 relative = state.velocity - state.ground_velocity;
    horizontal_velocity_ = relative - next_up * Vec3::dot(relative, next_up);

    // Jump queue: consumed when it fires, otherwise kept for jump_buffer_s (one step min).
    if (state.jumped) {
        jump_pending_ = false;
        jumped_since_ground_ = true;
        post("character.jumped", config_.jump_speed);
    } else if (jump_pending_) {
        jump_timer_ -= dt;
        if (jump_timer_ <= 0.f) {
            jump_pending_ = false;
        }
    }
    if (character_on_ground_) {
        time_since_ground_ = 0.f;
        if (!state.jumped) {
            jumped_since_ground_ = false;
        }
        if (!was_on_ground) {
            last_landing_speed_ = fall_speed;
            post("character.landed", fall_speed);
            const LandDipConfig& dip = config_.first_person.land_dip;
            if (firstPerson() && dip.per_speed > 0.f) {
                land_dip_depth_ = (std::min)(dip.max, dip.per_speed * fall_speed);
                land_dip_time_ = 0.f;
            }
        }
    } else {
        time_since_ground_ += dt;
    }

    if (scatter_contacts_) {
        scatter_contacts_->update(feet_,next_up,currentCapsuleHeight(),config_.capsule_radius,
            [&](const std::string& group,bool inside) {
                postAt(inside ? "character.scatter_enter" : "character.scatter_exit",
                       playerName(),group,feet_,next_up,inside ? 1.f : 0.f);
            });
        scatter_contacts_->updateAnimals(feet_, Fauna::animalPoses(), Fauna::animalSpecies(),
                                         InstanceManager::getInstance().getGroups());
    }
    reference_forward_ = tangent(reference_forward_, next_up);
    // "Moving" is the realised horizontal displacement, so pushing into a wall does not
    // keep the Walk clip playing.
    const Vec3 delta = feet_ - previous_feet_;
    const Vec3 lateral = delta - next_up * Vec3::dot(delta, next_up);
    const bool moving = commanded > 0.f &&
        lateral.length() / dt > (std::max)(0.1f, 0.25f * commanded);
    previous_bob_phase_ = bob_phase_;
    if (character_on_ground_ && config_.first_person.head_bob.cycle_length > 0.f) {
        constexpr float kTau = 6.28318530718f;
        bob_phase_ = std::fmod(bob_phase_ + kTau * lateral.length() /
                                                config_.first_person.head_bob.cycle_length,
                               2.f * kTau);
        if (bob_phase_ < previous_bob_phase_) {
            previous_bob_phase_ -= 2.f * kTau;   // keep the render lerp monotonic
        }
    }
    if (config_.footstep_stride > 0.f && character_on_ground_) {
        stride_accum_ += lateral.length();
        if (stride_accum_ >= config_.footstep_stride) {
            stride_accum_ = std::fmod(stride_accum_, config_.footstep_stride);
            post("character.footstep", lateral.length() / dt);
        }
    }
    if (firstPerson()) {
        facing_ = viewHeading(next_up);            // the body always faces the view
    } else if (moving) {
        facing_ = tangent(heading, next_up);
    }
    return moving;
}

void PlayerCharacterController::play(int clip) {
    if (clips_[static_cast<size_t>(clip)].empty()) {
        clip = 1;
    }
    const float blend = clip == 6 ? .08f : .16f;
    if (clip_ != clip && rtapi::playAnimClip(character_, clips_[static_cast<size_t>(clip)], blend, 0).ok) {
        clip_ = clip;
    }
}

bool PlayerCharacterController::updateReach(Camera& camera, float dt) {
    JoltWorld* world = activeCollisionWorld();
    if (!world) {
        return false;
    }
    const Vec3 up = upAt(feet_);
    const Vec3 head = feet_ + up * (firstPerson() ? eye_height_
                                                  : config_.capsule_height * .82f);
    if (config_.reach_distance > 0.f && !reaching_) {
        // With camera effects on, aim from the steady pose: the reach ray must not bob or shake.
        const auto ray = camera.get_viewport_ray(.5f, .5f);
        const Vec3 aim = steady_target_ - steady_eye_;
        const bool steady = camera_effects_active_ && aim.length_squared() > kSmall;
        interaction_target_ = Game::pickInteractionTarget(
            *scene_, *world, head, steady ? steady_eye_ : ray.origin,
            steady ? aim.normalize() : ray.direction, config_.reach_distance);
    }
    if (interact_pending_) {
        interact_pending_ = false;
        // First person acts at once: there is no visible body to play the reach on.
        if (!firstPerson() && interaction_target_.reach_animation && !clips_[6].empty()) {
            RaycastHit hit;
            const Vec3 direction = interaction_target_.position - feet_;
            if (direction.length_squared() > kSmall) {
                facing_ = tangent(direction, up);
            }
            reach_time_ = 0.f;
            pending_target_ = interaction_target_;
            reach_height_ = config_.reach_jump_height;
            if (reach_height_ > 0.f &&
                world->sphereCast(head, .14f, up, reach_height_, hit)) {
                reach_height_ = (std::max)(0.f, hit.distance - kSkin);
            }
            play(6);
            reaching_ = clip_ == 6;
        } else if (interaction_target_) {
            Game::activateInteractionTarget(*scene_, interaction_target_);
        }
        interaction_target_ = {};
    }
    if (!reaching_) {
        return false;
    }
    reach_time_ += (std::min)(dt, .05f);
    const float phase = std::clamp(reach_time_ / config_.reach_duration, 0.f, 1.f);
    if (pending_target_ && phase >= config_.reach_contact_fraction) {
        Game::activateInteractionTarget(*scene_, pending_target_);
        pending_target_ = {};
    }
    reaching_ = phase < 1.f;
    reach_lift_ = reaching_ ? reach_height_ * 4.f * phase * (1.f - phase) : 0.f;
    return reaching_;
}

Vec3 PlayerCharacterController::interpolatedFeet() const {
    return previous_feet_ + (feet_ - previous_feet_) * (accumulator_ / kStep);
}

bool PlayerCharacterController::writeCamera(Camera& camera, const Vec3& eye, const Vec3& target,
                                            const Vec3& up) {
    if ((camera.lookfrom - eye).length_squared() < kSmall &&
        (camera.lookat - target).length_squared() < kSmall &&
        (camera.vup - up).length_squared() < kSmall) {
        return false;
    }
    camera.lookat = target;
    camera.lookfrom = eye;
    camera.vup = up;
    camera.update_camera_vectors();
    camera.markDirty();
    return true;
}

// Camera effects (F4) on top of the steady pose. With every effect off and no shake
// running this is exactly writeCamera(eye, target, up): the pose stays bit-identical to F1.
bool PlayerCharacterController::writeCameraWithEffects(Camera& camera, const Vec3& eye,
                                                       const Vec3& target, const Vec3& up,
                                                       float dt) {
    steady_eye_ = eye;
    steady_target_ = target;
    const float frame_dt = std::isfinite(dt) ? (std::max)(dt, 0.f) : 0.f;
    const Game::CameraShake::Offset shake = Game::CameraShake::sample(frame_dt);

    Vec3 offset(0.0f);   // world space
    bool active = shake.active;
    if (firstPerson()) {
        const HeadBobConfig& bob = config_.first_person.head_bob;
        if (bob.amplitude > 0.f || bob.sway > 0.f) {
            const float speed = horizontal_velocity_.length();
            const float wanted = character_on_ground_ && config_.move_speed > 0.f
                ? std::clamp(speed / config_.move_speed, 0.f, 1.f)
                : 0.f;
            bob_weight_ += (wanted - bob_weight_) * (std::min)(1.f, 8.f * frame_dt);
            if (bob_weight_ > 1e-4f) {
                const float alpha = std::clamp(accumulator_ / kStep, 0.f, 1.f);
                const float phase = previous_bob_phase_ + (bob_phase_ - previous_bob_phase_) * alpha;
                const Vec3 view = target - eye;
                Vec3 right = Vec3::cross(view, up);
                right = right.length_squared() > kSmall ? right.normalize() : Vec3(0.0f);
                offset = offset + up * (bob.amplitude * bob_weight_ * std::sin(2.f * phase)) +
                         right * (bob.sway * bob_weight_ * std::sin(phase));
                active = true;
            }
        }
        const LandDipConfig& dip = config_.first_person.land_dip;
        if (land_dip_time_ >= 0.f) {
            land_dip_time_ += frame_dt;
            const float x = land_dip_time_ / (std::max)(dip.recover_s, 1e-3f);
            if (x >= 1.f) {
                land_dip_time_ = -1.f;
            } else {
                // Quick drop, slow return: sin over a time warped toward the start.
                constexpr float kPi = 3.14159265f;
                const float warped = std::sqrt(x);
                offset = offset - up * (land_dip_depth_ * std::sin(kPi * warped));
                active = true;
            }
        }
    }
    camera_effects_active_ = active;
    effect_offset_ = offset;
    if (!active) {
        return writeCamera(camera, eye, target, up);
    }

    Vec3 forward = target - eye;
    const float distance = forward.length();
    forward = distance > kSmall ? forward / distance : Vec3(0, 0, -1);
    Vec3 right = Vec3::cross(forward, up);
    right = right.length_squared() > kSmall ? right.normalize() : Vec3(1, 0, 0);
    const Vec3 camera_up = Vec3::cross(right, forward);
    offset = offset + right * shake.right + camera_up * shake.up + forward * shake.forward;
    effect_offset_ = offset;
    const Vec3 shaken = (forward + right * std::tan(shake.yaw) +
                         camera_up * std::tan(shake.pitch)).normalize();
    const Vec3 rolled_up = shake.roll != 0.f
        ? (camera_up * std::cos(shake.roll) + right * std::sin(shake.roll))
        : up;
    const Vec3 moved_eye = eye + offset;
    return writeCamera(camera, moved_eye, moved_eye + shaken * (std::max)(distance, 1e-3f),
                       rolled_up);
}

// Rig dispatch; the motor is shared by both rigs.
bool PlayerCharacterController::updateCamera(Camera& camera, float dt) {
    return firstPerson() ? updateFirstPersonCamera(camera, dt)
                         : updateThirdPersonCamera(camera, dt);
}

// Eye camera. Position: interpolated feet + blended eye height. Rotation: the current
// yaw/pitch with no smoothing, so a mouse event reaches the view on the frame it arrives.
bool PlayerCharacterController::updateFirstPersonCamera(Camera& camera, float dt) {
    const FirstPersonViewConfig& view = config_.first_person;
    const float target_height = crouched_ ? view.crouch_eye_height : view.eye_height;
    const float span = std::abs(view.eye_height - view.crouch_eye_height);
    if (config_.crouch_transition_s <= 0.f || span < kSmall || dt <= 0.f) {
        eye_height_ = target_height;
    } else {
        const float step = span * dt / config_.crouch_transition_s;
        eye_height_ += std::clamp(target_height - eye_height_, -step, step);
    }
    const Vec3 feet = interpolatedFeet();
    const Vec3 up = upAt(feet);
    const Vec3 heading = viewHeading(up);
    const Vec3 forward = heading * std::cos(pitch_) + up * std::sin(pitch_);
    Vec3 eye = feet + up * eye_height_;
    Vec3 rolled_up = up;
    if (view.lean.distance_m > 0.f) {
        const Vec3 right = Vec3::cross(heading, up).normalize();
        updateFirstPersonLean(right, eye, dt);
        if (lean_offset_m_ != 0.f && view.lean.roll_deg > 0.f) {
            const float roll = view.lean.roll_deg * kDegrees * lean_offset_m_ / view.lean.distance_m;
            rolled_up = Vec3::cross(right, forward) * std::cos(roll) + right * std::sin(roll);
        }
    }
    return writeCameraWithEffects(camera, eye, eye + forward, rolled_up, dt);
}

void PlayerCharacterController::updateFirstPersonLean(const Vec3& right, Vec3& eye, float dt) {
    const auto& settings = config_.first_person.lean;
    const float keyboard = static_cast<float>(actionDown(PlayerInputAction::LeanRight)) -
                           static_cast<float>(actionDown(PlayerInputAction::LeanLeft));
    lean_requested_ = std::clamp(keyboard + virtual_lean_, -1.f, 1.f);
    const float desired = lean_requested_ * settings.distance_m;
    const float step = settings.transition_s > 0.f && dt > 0.f
        ? settings.distance_m * dt / settings.transition_s : settings.distance_m;
    const float proposed = lean_offset_m_ + std::clamp(desired - lean_offset_m_, -step, step);
    const float distance = std::abs(proposed);
    const float side = proposed < 0.f ? -1.f : 1.f;
    float allowed = distance;
    if (JoltWorld* world = activeCollisionWorld(); world && distance > 1e-5f) {
        RaycastHit hit;
        if (world->sphereCast(eye, settings.clearance_m, right * side, distance, hit)) {
            allowed = (std::max)(0.f, hit.distance - .002f);
        }
    }
    lean_blocked_ = allowed < distance;
    lean_offset_m_ = side * allowed;
    eye = eye + right * lean_offset_m_;
}

bool PlayerCharacterController::updateThirdPersonCamera(Camera& camera, float dt) {
    const ThirdPersonViewConfig& view = config_.third_person;
    ThirdPersonRigState& rig = third_person_rig_;
    const Vec3 feet = interpolatedFeet();
    const Vec3 up = upAt(feet);
    const Vec3 heading = turn(tangent(reference_forward_, up), up, yaw_);
    const Vec3 side = Vec3::cross(heading, up);
    const Vec3 target = feet + up * view.height;
    const Vec3 offset = heading * (-view.distance * std::cos(pitch_)) +
                        up * (view.distance * std::sin(pitch_)) +
                        side * view.shoulder;
    const float alpha = rig.initialized && view.smoothing > 0
        ? 1.f - std::exp(-view.smoothing * dt) : 1.f;
    rig.target = rig.target + (target - rig.target) * alpha;
    // Sweep from the current target to the smoothed eye. The correction is
    // immediate inwards; outward recovery inherits the camera's damping.
    Vec3 eye = rig.eye + (target + offset - rig.eye) * alpha;
    const Vec3 arm = eye - rig.target;
    RaycastHit hit;
    if (JoltWorld* world = activeCollisionWorld();
        world && world->sphereCast(rig.target, .16f, arm, arm.length(), hit)) {
        eye = rig.target + arm.normalize() * (std::max)(.12f, hit.distance - kSkin);
    }
    rig.eye = eye;
    rig.initialized = true;
    return writeCameraWithEffects(camera, eye, rig.target, up, dt);
}

// Left stick move, right stick look (deg/s * dt), A jump, B crouch, L3 sprint, RT fire,
// LT aim, X reload. Reads the
// first controller InputMap opened; InputMap bindings on the same pad still fire.
void PlayerCharacterController::pollGamepad(float dt) {
    const GamepadState previous = pad_;
    pad_ = {};
    if (!config_.gamepad.enabled) {
        return;
    }
    const Game::GamepadSnapshot snap = Game::primaryGamepad();
    if (!snap.connected) {
        return;
    }
    const GamepadLookConfig& cfg = config_.gamepad;
    pad_.connected = true;
    pad_.move = Vec3(stickAxis(snap.left_x, cfg), 0.f, -stickAxis(snap.left_y, cfg));
    const float rx = stickAxis(snap.right_x, cfg);
    const float ry = stickAxis(snap.right_y, cfg);
    if (rx != 0.f || ry != 0.f) {
        const float speed = cfg.look_speed_deg * kDegrees * dt;
        // look() applies invert_mouse_y; cancel it so the pad uses its own invert_y.
        const float sign = cfg.invert_y == config_.invert_mouse_y ? 1.f : -1.f;
        look(rx * speed, sign * ry * speed);
    }
    pad_.jump_down = snap.a;
    pad_.sprint_down = snap.left_stick;
    pad_.fire_down = snap.right_trigger > .5f;
    pad_.aim_down = snap.left_trigger > .5f;
    pad_.reload_button = snap.x;
    if (pad_.fire_down && !previous.fire_down) {
        requestFire();
    }
    if (snap.x && !previous.reload_button) {
        requestReload();
    }
    if (snap.a && !previous.jump_down) {
        requestJump();
    }
    pad_.crouch_button = snap.b;
    if (config_.crouch_toggle) {
        if (snap.b && !previous.crouch_button) {   // edge on the raw button
            crouch_toggled_ = !crouch_toggled_;
        }
    } else {
        pad_.crouch_down = snap.b;
    }
}

CharacterControllerChanges PlayerCharacterController::tick(float dt, Camera& camera) {
    if (!config_.enabled || suspended_ || !std::isfinite(dt) || dt <= 0.f) {
        return {};
    }
    if (!prepared_) {
        return {};
    }
    // A dead character (health component) takes no input until a respawn heals it.
    if (const auto dead = Game::components().readValue(playerName(), "dead");
        dead && *dead > 0.5) {
        fire_pending_ = interact_pending_ = jump_pending_ = false;
        return {};
    }
    ++ticks_;
    dt = Game::inputRecorderBeginTick(*this, dt);   // replay: feeds the recorded frame
    const VirtualInputSample virtual_sample = virtual_input_.sample(dt);
    virtual_sprint_ = virtual_sample.active && virtual_sample.sprint;
    virtual_crouch_ = virtual_sample.active && virtual_sample.crouch;
    virtual_lean_ = virtual_sample.lean;
    virtual_fire_ = virtual_sample.active && virtual_sample.fire;
    virtual_aim_ = virtual_sample.active && virtual_sample.aim;
    pollGamepad(dt);
    if (virtual_sample.active && virtual_sample.fire_pressed) {
        requestFire();
    }
    if (virtual_sample.active && virtual_sample.reload) {
        requestReload();
    }
    updateAim(dt);
    if (virtual_sample.active &&
        (std::abs(virtual_sample.look_dx) > 1e-7f || std::abs(virtual_sample.look_dy) > 1e-7f)) {
        look(virtual_sample.look_dx, virtual_sample.look_dy);
        ++virtual_looks_applied_;
        virtual_look_total_dx_ += virtual_sample.look_dx;
    }
    if (virtual_sample.active && virtual_sample.interact) {
        requestInteraction();
    }
    const auto previous_target = interaction_target_;
    const bool reaching = updateReach(camera, dt);
    const bool hint_changed = previous_target.kind != interaction_target_.kind ||
        previous_target.index != interaction_target_.index ||
        (previous_target.position - interaction_target_.position).length_squared() > kSmall;
    const Vec3 input(
        std::clamp(touch_x_ + virtual_sample.move_x + pad_.move.x +
                   static_cast<float>(actionDown(PlayerInputAction::Right) -
                                      actionDown(PlayerInputAction::Left)),
                   -1.f, 1.f),
        0.f,
        std::clamp(touch_y_ + virtual_sample.move_y + pad_.move.z +
                   static_cast<float>(actionDown(PlayerInputAction::Forward) -
                                      actionDown(PlayerInputAction::Back)),
                   -1.f, 1.f));
    if (Game::inputRecorderActive()) {
        Game::ResolvedInput resolved;
        resolved.dt = dt;
        resolved.move_x = input.x;
        resolved.move_z = input.z;
        resolved.lean = std::clamp(
            static_cast<float>(actionDown(PlayerInputAction::LeanRight)) -
                static_cast<float>(actionDown(PlayerInputAction::LeanLeft)) + virtual_lean_,
            -1.f, 1.f);
        const auto held = [&](PlayerInputAction a, bool on) {
            return on ? (1u << static_cast<unsigned>(a)) : 0u;
        };
        resolved.held_mask =
            held(PlayerInputAction::Sprint, sprinting()) |
            held(PlayerInputAction::Crouch, crouchWanted()) |
            held(PlayerInputAction::Aim, aimHeld()) |
            held(PlayerInputAction::Fire,
                 virtual_fire_ || pad_.fire_down || actionDown(PlayerInputAction::Fire));
        Game::inputRecorderResolved(*this, resolved);
    }
    accumulator_ = (std::min)(accumulator_ + dt, 4.f * kStep);
    const bool stepping = accumulator_ >= kStep;
    bool moving = false;
    for (; accumulator_ >= kStep; accumulator_ -= kStep) {
        moving = stepCharacter(reaching ? Vec3(0.f) : input, kStep);
    }
    if (stepping && !reaching && !character_.empty()) {
        int clip = 0;
        if (moving) {
            if (input.z < -.2f) {
                clip = 3;
            } else if (input.z > .2f) {
                clip = sprinting() ? 2 : 1;
            } else {
                clip = input.x < 0.f ? 4 : 5;
            }
        }
        play(clip);
    }
    const Vec3 feet = interpolatedFeet();
    const Vec3 up = upAt(feet);
    const auto delta = frame(feet + up * reach_lift_, up, tangent(facing_, up)) * spawn_inverse_;
    bool moved = false;
    for (const auto& handle : transforms_) {
        if (!same(handle->current, delta)) {
            handle->setCurrent(delta);
            moved = true;
        }
    }
    const bool fov_changed = applyAimFov(camera);
    const bool pose_changed = updateCamera(camera, dt);
    const bool dof_changed = aim_dof_.update(config_.aim.dof, aim_blend_, dt, steady_eye_,
                                             steady_target_, activeCollisionWorld(), camera);
    const bool camera_changed = pose_changed || fov_changed || dof_changed;
    view_model_flash_remaining_ = (std::max)(0.f, view_model_flash_remaining_ - dt);
    updateClearance(dt);
    updateViewModelReticle(camera);
    updateFire(dt, camera);  // the steady eye already contains the resolved lean
    view_model_anim_.tick(dt, horizontal_velocity_.length(), character_on_ground_, aiming_);
    const bool held_moved = updateViewModel(camera);
    const bool flash_changed = updateViewModelFlash();
    // W4b: wading, swimming or jumping in leaves a wake in the dynamic wave
    // field (the capsule from the feet up; no-op without water bodies).
    Water::reportWakeBody(Water::waterWakeId(Water::WaterWakeKind::Player,
                                             static_cast<uint64_t>(reinterpret_cast<uintptr_t>(this))),
                          feet_.x, feet_.z, feet_.y, feet_.y + currentCapsuleHeight(),
                          config_.capsule_radius, character_velocity_.x, character_velocity_.y,
                          character_velocity_.z);
    return {moved || held_moved || flash_changed, camera_changed, hint_changed};
}

bool PlayerCharacterController::teleport(const Vec3& feet) {
    JoltWorld* world = activeCollisionWorld();
    if (!prepared_ || !world || character_handle_ == kInvalidCharacter) {
        return false;
    }
    if (crouched_) {   // a respawn always stands up (shrinking back is always allowed)
        (void)world->setCharacterCapsule(character_handle_, config_.capsule_radius,
                                         config_.capsule_height, false);
        crouched_ = crouch_blocked_ = false;
        post("character.crouched", 0.f);
    }
    if (!world->setCharacterFeet(character_handle_, feet)) {
        return false;
    }
    feet_ = previous_feet_ = feet;
    character_velocity_ = horizontal_velocity_ = Vec3(0.0f);
    character_on_ground_ = jump_pending_ = fire_pending_ = false;
    last_landing_speed_ = 0.f;
    accumulator_ = 0.f;
    return true;
}

bool PlayerCharacterController::setYawPitch(float yaw_rad, float pitch_rad) {
    if (!prepared_ || !std::isfinite(yaw_rad) || !std::isfinite(pitch_rad)) {
        return false;
    }
    yaw_ = std::remainder(yaw_rad, 6.2831853f);
    pitch_ = firstPerson()
        ? std::clamp(pitch_rad, config_.first_person.pitch_min_deg * kDegrees,
                     config_.first_person.pitch_max_deg * kDegrees)
        : std::clamp(pitch_rad, -.5f, .65f);
    // The view is not smoothed, so the next camera write already uses the new angles; the
    // body heading and the orbit rig must not swing from the old ones.
    facing_ = viewHeading(upAt(feet_));
    third_person_rig_.initialized = false;
    return true;
}

PlayerCharacterController& characterController() {
    static PlayerCharacterController controller;
    return controller;
}
} // namespace AppRuntime
