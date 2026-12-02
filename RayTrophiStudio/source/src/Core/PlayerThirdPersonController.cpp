#include "Core/PlayerThirdPersonController.h"

#include "Api/RtApi.h"
#include "AnimationController.h"
#include "Camera.h"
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

Vec3 vector(const json& value) {
    if (!value.is_array() || value.size() != 3) {
        throw std::invalid_argument("third person vector requires three coordinates");
    }
    Vec3 result(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
    if (!std::isfinite(result.length_squared())) {
        throw std::invalid_argument("third person vector must be finite");
    }
    return result;
}

float scalar(const json& value, const char* key, float fallback, float low, float high) {
    const float v = value.value(key, fallback);
    if (!std::isfinite(v) || v < low || v > high) {
        throw std::invalid_argument(std::string("invalid third person field: ") + key);
    }
    return v;
}
} // namespace

PlayerThirdPersonConfig parseThirdPersonConfig(const json& value) {
    if (!value.is_object()) {
        throw std::invalid_argument("third person configuration must be an object");
    }
    if (value.contains("movement")) {
        throw std::invalid_argument(
            "movement was removed (2026-11-30): the controller always uses the Jolt character; "
            "delete this key");
    }
    PlayerThirdPersonConfig c;
    c.enabled = value.value("enabled", false);
    c.character = value.value("character", std::string());
    if (value.contains("input_bindings")) {
        c.input_bindings = parsePlayerInputBindings(value.at("input_bindings"));
    }
    if (value.contains("animation_clips")) {
        const auto& clips = value.at("animation_clips");
        if (!clips.is_object()) {
            throw std::invalid_argument("animation_clips must be an object");
        }
        for (auto entry = clips.begin(); entry != clips.end(); ++entry) {
            const auto slot = std::find(thirdPersonClipSlots.begin(), thirdPersonClipSlots.end(),
                                        entry.key());
            if (slot == thirdPersonClipSlots.end() || !entry->is_string()) {
                throw std::invalid_argument("invalid animation clip slot: " + entry.key());
            }
            c.animation_clips[slot - thirdPersonClipSlots.begin()] = entry->get<std::string>();
        }
    }
    c.move_speed = scalar(value, "move_speed", c.move_speed, 0.f, 50.f);
    c.run_speed = scalar(value, "run_speed", c.run_speed, c.move_speed, 50.f);
    c.camera_distance = scalar(value, "camera_distance", c.camera_distance, .5f, 30.f);
    c.camera_height = scalar(value, "camera_height", c.camera_height, 0.f, 10.f);
    c.camera_shoulder = scalar(value, "camera_shoulder", c.camera_shoulder, -5.f, 5.f);
    c.camera_smoothing = scalar(value, "camera_smoothing", c.camera_smoothing, 0.f, 40.f);
    c.mouse_look_without_button = value.value("mouse_look_without_button", false);
    c.camera_relative_movement = value.value("camera_relative_movement", true);
    c.invert_mouse_y = value.value("invert_mouse_y", false);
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
    c.colliders = value.value("colliders", std::vector<std::string>{});
    if (value.contains("spawn") && !value["spawn"].is_null()) {
        c.spawn = vector(value["spawn"]);
        c.has_spawn = true;
    }
    if (value.contains("world_center") && !value["world_center"].is_null()) {
        c.world_center = vector(value["world_center"]);
        c.radial = true;
    }
    if (c.enabled && (c.character.empty() || !c.has_spawn || c.colliders.empty())) {
        throw std::invalid_argument("enabled third person requires character, spawn and colliders");
    }
    if (c.radial && (c.spawn - c.world_center).length_squared() < kSmall) {
        throw std::invalid_argument("third person spawn cannot equal world center");
    }
    return c;
}

json thirdPersonConfigJson(const PlayerThirdPersonConfig& c) {
    json clips = json::object();
    for (size_t i = 0; i < thirdPersonClipSlots.size(); ++i) {
        if (!c.animation_clips[i].empty()) {
            clips[thirdPersonClipSlots[i]] = c.animation_clips[i];
        }
    }
    return {{"enabled", c.enabled}, {"character", c.character}, {"animation_clips", clips},
            {"input_bindings", playerInputBindingsJson(c.input_bindings)},
            {"move_speed", c.move_speed},
            {"run_speed", c.run_speed}, {"camera_distance", c.camera_distance},
            {"camera_height", c.camera_height}, {"camera_shoulder", c.camera_shoulder},
            {"camera_smoothing", c.camera_smoothing}, {"spawn_yaw", c.spawn_yaw},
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

PlayerThirdPersonController::~PlayerThirdPersonController() = default;

void PlayerThirdPersonController::configure(const PlayerThirdPersonConfig& config) {
    reset();
    config_ = config;
}

void PlayerThirdPersonController::clearInput() {
    keys_down_.fill(false);
    look_dragging_ = move_touch_ = look_touch_ = false;
    interact_pending_ = false;
    touch_x_ = touch_y_ = 0.f;
}

void PlayerThirdPersonController::setSuspended(bool suspended) {
    if (suspended && !suspended_) {
        clearInput();
        interaction_target_ = {};
    }
    suspended_ = suspended;
}

JoltWorld* PlayerThirdPersonController::activeCollisionWorld() const {
    if (fallback_world_) {
        return fallback_world_.get();
    }
    if (const auto rbs = shared_physics_system_.lock()) {
        return rbs->sharedWorld();
    }
    return nullptr;
}

void PlayerThirdPersonController::reset() {
    for (size_t i = 0; i < transforms_.size(); ++i) {
        transforms_[i]->setCurrent(initial_transforms_[i]);
    }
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
    character_velocity_ = Vec3(0.0f);
    shared_physics_system_.reset();
    fallback_world_.reset();
    clearInput();
    clearVirtualInput();
    prepared_ = camera_initialized_ = suspended_ = false;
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

void PlayerThirdPersonController::releaseCharacter() {
    if (character_handle_ == kInvalidCharacter) {
        return;
    }
    if (JoltWorld* world = activeCollisionWorld()) {
        world->removeCharacter(character_handle_);
    }
    character_handle_ = kInvalidCharacter;
}

Vec3 PlayerThirdPersonController::upAt(const Vec3& position) const {
    return config_.radial ? (position - config_.world_center).normalize() : Vec3(0, 1, 0);
}

bool PlayerThirdPersonController::prepare(SceneData& scene, Camera& camera) {
    if (!config_.enabled) {
        return true;
    }
    const auto actor = std::find_if(scene.importedModelContexts.begin(),
        scene.importedModelContexts.end(),
        [this](const auto& model) { return model.importName == config_.character; });
    if (actor == scene.importedModelContexts.end() || !actor->animator) {
        return false;
    }
    character_ = actor->importName;
    for (const auto& clip : actor->animator->getAllClips()) {
        for (size_t i = 0; i < thirdPersonClipSlots.size(); ++i) {
            const auto* name = thirdPersonClipSlots[i];
            const auto& explicit_clip = config_.animation_clips[i];
            if (explicit_clip.empty() ? (clip.name == name || clip.name == character_ + "_" + name)
                                      : clip.name == explicit_clip) {
                clips_[i] = clip.name;
            }
        }
    }
    if (clips_[0].empty() || clips_[1].empty() || clips_[2].empty()) {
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
    for (const auto& object : scene.world.objects) {
        const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (!mesh || !mesh->geometry || !mesh->transform) {
            continue;
        }
        if (mesh->nodeName.compare(0, prefix.size(), prefix) == 0) {
            if (std::find(transforms_.begin(), transforms_.end(), mesh->transform) ==
                transforms_.end()) {
                transforms_.push_back(mesh->transform);
                initial_transforms_.push_back(mesh->transform->current);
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
    if (transforms_.empty() || (desc.mesh_indices.empty() && owned_collider_bodies_.empty())) {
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
    play(0);
    if (clip_ != 0) {
        reset();
        return false;
    }
    updateCamera(camera, 0.f);
    return true;
}

void PlayerThirdPersonController::look(float dx, float dy) {
    yaw_ = std::remainder(yaw_ + dx, 6.2831853f);
    const float pitch_delta = config_.invert_mouse_y ? dy : -dy;
    pitch_ = std::clamp(pitch_ + pitch_delta, -.5f, .65f);
}

bool PlayerThirdPersonController::requestInteraction() {
    if (!prepared_ || suspended_ || config_.reach_distance <= 0.f || reaching_) {
        return false;
    }
    interact_pending_ = true;
    return true;
}

bool PlayerThirdPersonController::requestJump() {
    if (!prepared_ || suspended_ || config_.jump_speed <= 0.f || reaching_) {
        return false;
    }
    jump_pending_ = true;
    return true;
}

bool PlayerThirdPersonController::injectVirtualInput(
    const VirtualInputCommand& command, bool replace) {
    if (!prepared_) {
        return false;
    }
    return virtual_input_.push(command, replace);
}

void PlayerThirdPersonController::clearVirtualInput() {
    virtual_input_.clear();
    virtual_sprint_ = false;
}

nlohmann::json PlayerThirdPersonController::virtualInputStatus() const {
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
        {"on_ground", character_on_ground_},
        {"velocity", {character_velocity_.x, character_velocity_.y, character_velocity_.z}}
    };
}

bool PlayerThirdPersonController::actionDown(PlayerInputAction action) const {
    if (action == PlayerInputAction::Sprint && virtual_sprint_) {
        return true;
    }
    const auto index = static_cast<size_t>(action);
    const auto& bindings = config_.input_bindings.keys[index];
    return std::any_of(bindings.begin(), bindings.end(), [this](SDL_Scancode key) {
        return keys_down_[static_cast<size_t>(key)];
    });
}

bool PlayerThirdPersonController::handleEvent(const SDL_Event& event, bool ui_captures_input) {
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
        if (key == SDL_SCANCODE_SPACE &&
            std::none_of(actions.begin(), actions.end(), [](const auto& bound) {
                return std::find(bound.begin(), bound.end(), SDL_SCANCODE_SPACE) != bound.end();
            })) {
            if (down && !event.key.repeat) {
                requestJump();
            }
            return true;
        }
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
        if (event.button.button == bindings.look_mouse_button) {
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
        (look_dragging_ || (config_.mouse_look_without_button && SDL_GetRelativeMouseMode()))) {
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

bool PlayerThirdPersonController::stepCharacter(const Vec3& input, float dt) {
    JoltWorld* world = activeCollisionWorld();
    if (!world || character_handle_ == kInvalidCharacter) {
        jump_pending_ = false;
        return false;
    }
    const Vec3 up = upAt(feet_);
    Vec3 desired(0.0f);
    Vec3 heading = tangent(facing_, up);
    float commanded = 0.f;
    if (input.length_squared() >= kSmall) {
        heading = config_.camera_relative_movement
            ? turn(reference_forward_, up, yaw_) : tangent(facing_, up);
        const Vec3 right = Vec3::cross(heading, up);
        const Vec3 direction = tangent(heading * input.z + right * input.x, up);
        const bool running = actionDown(PlayerInputAction::Sprint);
        commanded = (running ? config_.run_speed : config_.move_speed) *
                    (std::min)(1.f, input.length());
        desired = direction * commanded;
    }
    JoltCharacterStep request;
    request.desired_velocity = desired;
    request.jump = jump_pending_ && config_.jump_speed > 0.f;
    request.jump_speed = config_.jump_speed;
    request.up = up;
    request.gravity = up * -config_.gravity;   // radial worlds pull toward the centre
    request.walk_stairs = config_.step_height;
    request.stick_to_floor = config_.ground_snap;
    jump_pending_ = false;

    previous_feet_ = feet_;
    JoltCharacterState state;
    if (!world->stepCharacter(character_handle_, dt, request, state)) {
        return false;
    }
    feet_ = state.feet;
    character_velocity_ = state.velocity;
    character_on_ground_ = state.on_ground;
    character_on_steep_ = state.on_steep;
    const Vec3 next_up = upAt(feet_);
    reference_forward_ = tangent(reference_forward_, next_up);
    // "Moving" is the realised horizontal displacement, so pushing into a wall does not
    // keep the Walk clip playing.
    const Vec3 delta = feet_ - previous_feet_;
    const Vec3 lateral = delta - next_up * Vec3::dot(delta, next_up);
    const bool moving = commanded > 0.f &&
        lateral.length() / dt > (std::max)(0.1f, 0.25f * commanded);
    if (moving) {
        facing_ = tangent(heading, next_up);
    }
    return moving;
}

void PlayerThirdPersonController::play(int clip) {
    if (clips_[static_cast<size_t>(clip)].empty()) {
        clip = 1;
    }
    const float blend = clip == 6 ? .08f : .16f;
    if (clip_ != clip && rtapi::playAnimClip(character_, clips_[static_cast<size_t>(clip)], blend, 0).ok) {
        clip_ = clip;
    }
}

bool PlayerThirdPersonController::updateReach(Camera& camera, float dt) {
    JoltWorld* world = activeCollisionWorld();
    if (!world) {
        return false;
    }
    const Vec3 up = upAt(feet_);
    const Vec3 head = feet_ + up * (config_.capsule_height * .82f);
    if (config_.reach_distance > 0.f && !reaching_) {
        const auto ray = camera.get_viewport_ray(.5f, .5f);
        interaction_target_ = Game::pickInteractionTarget(
            *scene_, *world, head, ray.origin, ray.direction, config_.reach_distance);
    }
    if (interact_pending_) {
        interact_pending_ = false;
        if (interaction_target_.reach_animation && !clips_[6].empty()) {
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

bool PlayerThirdPersonController::updateCamera(Camera& camera, float dt) {
    const Vec3 feet = previous_feet_ + (feet_ - previous_feet_) * (accumulator_ / kStep);
    const Vec3 up = upAt(feet);
    const Vec3 heading = turn(tangent(reference_forward_, up), up, yaw_);
    const Vec3 side = Vec3::cross(heading, up);
    const Vec3 target = feet + up * config_.camera_height;
    const Vec3 offset = heading * (-config_.camera_distance * std::cos(pitch_)) +
                        up * (config_.camera_distance * std::sin(pitch_)) +
                        side * config_.camera_shoulder;
    const float alpha = camera_initialized_ && config_.camera_smoothing > 0
        ? 1.f - std::exp(-config_.camera_smoothing * dt) : 1.f;
    camera_target_ = camera_target_ + (target - camera_target_) * alpha;
    // Sweep from the current target to the smoothed eye. The correction is
    // immediate inwards; outward recovery inherits the camera's damping.
    Vec3 eye = camera_eye_ + (target + offset - camera_eye_) * alpha;
    const Vec3 arm = eye - camera_target_;
    RaycastHit hit;
    if (JoltWorld* world = activeCollisionWorld();
        world && world->sphereCast(camera_target_, .16f, arm, arm.length(), hit)) {
        eye = camera_target_ + arm.normalize() * (std::max)(.12f, hit.distance - kSkin);
    }
    camera_eye_ = eye;
    camera_initialized_ = true;
    if ((camera.lookfrom - eye).length_squared() < kSmall &&
        (camera.lookat - camera_target_).length_squared() < kSmall &&
        (camera.vup - up).length_squared() < kSmall) {
        return false;
    }
    camera.lookat = camera_target_;
    camera.lookfrom = eye;
    camera.vup = up;
    camera.update_camera_vectors();
    camera.markDirty();
    return true;
}

PlayerThirdPersonChanges PlayerThirdPersonController::tick(float dt, Camera& camera) {
    if (!config_.enabled || suspended_ || !std::isfinite(dt) || dt <= 0.f) {
        return {};
    }
    if (!prepared_) {
        return {};
    }
    const VirtualInputSample virtual_sample = virtual_input_.sample(dt);
    virtual_sprint_ = virtual_sample.active && virtual_sample.sprint;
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
        std::clamp(touch_x_ + virtual_sample.move_x +
                   static_cast<float>(actionDown(PlayerInputAction::Right) -
                                      actionDown(PlayerInputAction::Left)),
                   -1.f, 1.f),
        0.f,
        std::clamp(touch_y_ + virtual_sample.move_y +
                   static_cast<float>(actionDown(PlayerInputAction::Forward) -
                                      actionDown(PlayerInputAction::Back)),
                   -1.f, 1.f));
    accumulator_ = (std::min)(accumulator_ + dt, 4.f * kStep);
    const bool stepping = accumulator_ >= kStep;
    bool moving = false;
    for (; accumulator_ >= kStep; accumulator_ -= kStep) {
        moving = stepCharacter(reaching ? Vec3(0.f) : input, kStep);
    }
    if (stepping && !reaching) {
        int clip = 0;
        if (moving) {
            if (input.z < -.2f) {
                clip = 3;
            } else if (input.z > .2f) {
                clip = actionDown(PlayerInputAction::Sprint) ? 2 : 1;
            } else {
                clip = input.x < 0.f ? 4 : 5;
            }
        }
        play(clip);
    }
    const Vec3 feet = previous_feet_ + (feet_ - previous_feet_) * (accumulator_ / kStep);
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

PlayerThirdPersonController& thirdPersonController() {
    static PlayerThirdPersonController controller;
    return controller;
}
} // namespace AppRuntime
