#include "Core/PlayerCharacterController.h"

#include "Api/RtApi.h"
#include "AnimationController.h"
#include "Camera.h"
#include "Game/GameEvents.h"
#include "Game/InputMap.h"
#include "TerrainManager.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "scene_data.h"
#include "../Physics/Jolt/JoltWorld.h"

#include <algorithm>
#include <cmath>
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
        if (body != "hidden" && body != "visible") {
            invalid("first_person.body must be hidden or visible");
        }
        v.body_visible = body == "visible";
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
    c.colliders = names(value, "colliders");
    if (value.contains("spawn") && !value.at("spawn").is_null()) {
        c.spawn = vector(value.at("spawn"), "spawn");
        c.has_spawn = true;
    }
    if (value.contains("world_center") && !value.at("world_center").is_null()) {
        c.world_center = vector(value.at("world_center"), "world_center");
        c.radial = true;
    }
    if (c.enabled && (!c.has_spawn || c.colliders.empty())) {
        invalid("enabled controller requires spawn and colliders");
    }
    if (c.enabled && c.character.empty() && c.view != CharacterView::FirstPerson) {
        invalid("third_person view requires a character (first_person may run without one)");
    }
    if (c.radial && (c.spawn - c.world_center).length_squared() < kSmall) {
        invalid("spawn cannot equal world_center");
    }
    return c;
}

json characterControllerConfigJson(const CharacterControllerConfig& c) {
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
                              {"body", c.first_person.body_visible ? "visible" : "hidden"}}},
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
            {"colliders", c.colliders},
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
    pad_ = {};
    touch_x_ = touch_y_ = 0.f;
}

void PlayerCharacterController::setSuspended(bool suspended) {
    if (suspended && !suspended_) {
        clearInput();
        interaction_target_ = {};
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
    transforms_.clear();
    initial_transforms_.clear();
    if (JoltWorld* world = activeCollisionWorld(); world && world->isInitialized()) {
        releaseCharacter();
        for (const uint32_t handle : owned_collider_bodies_) {
            world->removeBody(handle);
        }
    }
    owned_collider_bodies_.clear();
    character_handle_ = kInvalidCharacter;
    character_on_ground_ = character_on_steep_ = jump_pending_ = false;
    jump_timer_ = time_since_ground_ = last_landing_speed_ = stride_accum_ = 0.f;
    jumped_since_ground_ = crouched_ = crouch_blocked_ = false;
    eye_height_ = 0.f;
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

    // Bind any authored terrain collider via Jolt HeightFieldShape directly
    // from TerrainObject::heightmap (zero triangle-soup duplication).
    std::unordered_set<std::string> terrain_heightfield_names;
    for (const auto& t : TerrainManager::getInstance().getTerrains()) {
        if (t.heightmap.data.empty() || t.heightmap.scale_xz <= 0.0f ||
            t.heightmap.width < 2 || t.heightmap.height < 2) {
            continue;
        }
        if (std::find(config_.colliders.begin(), config_.colliders.end(), t.name) ==
            config_.colliders.end()) {
            continue;
        }
        const int src_w = t.heightmap.width;
        const int src_h = t.heightmap.height;
        const uint32_t n = (src_w == src_h && src_w >= 4 && src_w <= 512 && (src_w % 2) == 0)
            ? static_cast<uint32_t>(src_w)
            : 256u;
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
            terrain_heightfield_names.insert(t.name);
        }
    }

    JoltBodyDesc desc;
    desc.shape = JoltShapeType::Mesh;
    desc.motion_type = JoltMotionType::Static;
    desc.dynamic = false;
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
        if (std::find(config_.colliders.begin(), config_.colliders.end(), mesh->nodeName) ==
            config_.colliders.end()) {
            continue;
        }
        const auto* points = mesh->geometry->get_positions_orig();
        const auto count = mesh->geometry->get_positions_orig_count();
        if (!points || count == 0) {
            continue;
        }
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
    if ((!character_.empty() && transforms_.empty()) ||
        (desc.mesh_indices.empty() && owned_collider_bodies_.empty())) {
        reset();
        return false;
    }
    if (!desc.mesh_indices.empty()) {
        const JoltBodyHandle mesh_handle = active_world->createBody(desc);
        if (mesh_handle == kInvalidBody) {
            reset();
            return false;
        }
        owned_collider_bodies_.push_back(mesh_handle);
    }
    active_world->optimizeBroadPhase();
    spawn_ = feet_ = previous_feet_ = config_.spawn;
    const auto up = upAt(feet_);
    JoltCharacterDesc character;
    character.radius = config_.capsule_radius;
    character.height = config_.capsule_height;
    character.max_slope_deg = config_.max_slope_deg;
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
        if (!config_.first_person.body_visible) {
            // Hidden from every ray, shadows included, until a per-object
            // camera/shadow visibility flag exists (FIRST_PERSON_CONTROLLER.md F3).
            for (const auto& name : body_meshes) {
                if (rtapi::setObjectVisible(name, false).ok) {
                    hidden_meshes_.push_back(name);
                }
            }
        }
    }
    updateCamera(camera, 0.f);
    return true;
}

void PlayerCharacterController::look(float dx, float dy) {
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
    return true;
}

bool PlayerCharacterController::requestJump() {
    if (!prepared_ || suspended_ || config_.jump_speed <= 0.f || reaching_) {
        return false;
    }
    jump_pending_ = true;
    jump_timer_ = config_.jump_buffer_s;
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
        {"position", {feet_.x, feet_.y, feet_.z}},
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
        {"eye_height", firstPerson() ? eye_height_ : 0.f},
        {"eye", firstPerson() ? json{feet_.x + upAt(feet_).x * eye_height_,
                                     feet_.y + upAt(feet_).y * eye_height_,
                                     feet_.z + upAt(feet_).z * eye_height_}
                              : json(nullptr)},
        {"crouched", crouched_},
        {"crouch_blocked", crouch_blocked_},
        {"capsule_height", crouched_ ? config_.crouch_height : config_.capsule_height},
        {"last_landing_speed", last_landing_speed_},
        {"jump_pending", jump_pending_},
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
        }
    } else {
        time_since_ground_ += dt;
    }

    reference_forward_ = tangent(reference_forward_, next_up);
    // "Moving" is the realised horizontal displacement, so pushing into a wall does not
    // keep the Walk clip playing.
    const Vec3 delta = feet_ - previous_feet_;
    const Vec3 lateral = delta - next_up * Vec3::dot(delta, next_up);
    const bool moving = commanded > 0.f &&
        lateral.length() / dt > (std::max)(0.1f, 0.25f * commanded);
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
        const auto ray = camera.get_viewport_ray(.5f, .5f);
        interaction_target_ = Game::pickInteractionTarget(
            *scene_, *world, head, ray.origin, ray.direction, config_.reach_distance);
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
    const Vec3 eye = feet + up * eye_height_;
    return writeCamera(camera, eye, eye + forward, up);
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
    return writeCamera(camera, eye, rig.target, up);
}

// Left stick move, right stick look (deg/s * dt), A jump, B crouch, L3 sprint. Reads the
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
    const VirtualInputSample virtual_sample = virtual_input_.sample(dt);
    virtual_sprint_ = virtual_sample.active && virtual_sample.sprint;
    virtual_crouch_ = virtual_sample.active && virtual_sample.crouch;
    pollGamepad(dt);
    if (virtual_sample.active &&
        (std::abs(virtual_sample.look_dx) > 1e-7f || std::abs(virtual_sample.look_dy) > 1e-7f)) {
        look(virtual_sample.look_dx, virtual_sample.look_dy);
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
    return {moved, updateCamera(camera, dt), hint_changed};
}

PlayerCharacterController& characterController() {
    static PlayerCharacterController controller;
    return controller;
}
} // namespace AppRuntime
