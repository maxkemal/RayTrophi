#pragma once

#include "Vec3.h"
#include "Matrix4x4.h"
#include "Game/GameRuntime.h"
#include "Core/PlayerInputBindings.h"
#include "Core/VirtualInputQueue.h"

#include <SDL.h>
#include <array>
#include <memory>
#include <string>
#include <vector>
#include "json.hpp"

class Camera;
class Transform;
struct SceneData;
namespace RayTrophiSim { class RigidBodySystem; }
namespace RayTrophiSim::JoltIntegration { class JoltWorld; }

namespace AppRuntime {
inline constexpr std::array<const char*, 7> thirdPersonClipSlots{
    "Idle", "Walk", "Run", "WalkBack", "StrafeLeft", "StrafeRight", "Reach"};

struct PlayerThirdPersonConfig {
    bool enabled = false;
    std::string character;
    std::array<std::string, 7> animation_clips;
    PlayerInputBindings input_bindings;
    float move_speed = 2.5f;
    float run_speed = 5.0f;
    float camera_distance = 4.0f;
    float camera_height = 1.6f;
    float camera_shoulder = 0.45f;
    float camera_smoothing = 10.0f;
    bool mouse_look_without_button = false;
    bool camera_relative_movement = true;
    bool invert_mouse_y = false;
    float mouse_sensitivity = .003f;
    float reach_distance = 0.f;
    float reach_jump_height = .34f;
    float reach_duration = .56f;
    float reach_contact_fraction = .43f;
    Vec3 spawn{0.0f};
    bool has_spawn = false;
    float spawn_yaw = 0.0f;
    float capsule_radius = 0.35f;
    float capsule_height = 1.8f;
    float ground_snap = 0.6f;
    float jump_speed = 4.5f;      // m/s; 0 disables jumping
    float gravity = 9.81f;        // m/s^2
    float max_slope_deg = 50.0f;
    float step_height = 0.4f;     // m, Character only
    bool radial = false;
    Vec3 world_center{0.0f};
    std::vector<std::string> colliders;
};

PlayerThirdPersonConfig parseThirdPersonConfig(const nlohmann::json& value);
nlohmann::json thirdPersonConfigJson(const PlayerThirdPersonConfig& config);

struct PlayerThirdPersonChanges {
    bool actor = false;
    bool camera = false;
    bool interaction_hint = false;
};

class PlayerThirdPersonController final {
public:
    ~PlayerThirdPersonController();
    void configure(const PlayerThirdPersonConfig& config);
    const PlayerThirdPersonConfig& config() const { return config_; }
    void reset();
    void clearInput();
    void setSuspended(bool suspended);
    bool ready() const { return prepared_; }
    const Vec3& position() const { return feet_; }
    bool prepare(SceneData& scene, Camera& camera);
    bool handleEvent(const SDL_Event& event, bool ui_captures_input);
    bool requestInteraction();
    bool injectVirtualInput(const VirtualInputCommand& command, bool replace = false);
    void clearVirtualInput();
    // Queue a jump for the next fixed step (jump_speed > 0). Returns false when the
    // controller is not ready/suspended or jumping is disabled.
    bool requestJump();
    bool hasVirtualInput() const { return virtual_input_.active(); }
    nlohmann::json virtualInputStatus() const;
    const Game::InteractionTarget& interactionTarget() const { return interaction_target_; }
    PlayerThirdPersonChanges tick(float dt_seconds, Camera& camera);

private:
    Vec3 upAt(const Vec3& position) const;
    bool stepCharacter(const Vec3& input, float dt);
    void releaseCharacter();
    bool updateCamera(Camera& camera, float dt);
    void play(int clip);
    void look(float dx, float dy);
    bool updateReach(Camera& camera, float dt);
    bool actionDown(PlayerInputAction action) const;
    RayTrophiSim::JoltIntegration::JoltWorld* activeCollisionWorld() const;

    PlayerThirdPersonConfig config_;
    std::string character_;
    std::array<std::string, 7> clips_;
    std::vector<std::shared_ptr<Transform>> transforms_;
    std::vector<Matrix4x4> initial_transforms_;
    std::weak_ptr<RayTrophiSim::RigidBodySystem> shared_physics_system_;
    std::unique_ptr<RayTrophiSim::JoltIntegration::JoltWorld> fallback_world_;
    std::vector<uint32_t> owned_collider_bodies_;
    uint32_t character_handle_ = 0xffffffffu;   // JoltCharacterHandle (kInvalidCharacter)
    bool character_on_ground_ = false;
    bool character_on_steep_ = false;
    bool jump_pending_ = false;
    Vec3 character_velocity_{0.0f};
    Vec3 spawn_forward_{0, 0, -1};
    Vec3 reference_forward_{0, 0, -1};
    Vec3 facing_{0, 0, -1};
    Vec3 spawn_{0.0f};
    Vec3 feet_{0.0f};
    Vec3 previous_feet_{0.0f};
    Vec3 camera_eye_{0.0f};
    Vec3 camera_target_{0.0f};
    Matrix4x4 spawn_inverse_ = Matrix4x4::identity();
    float yaw_ = 0.0f;
    float pitch_ = 0.08f;
    float accumulator_ = 0.0f;
    float reach_time_ = 0.f;
    float reach_height_ = 0.f;
    float reach_lift_ = 0.f;
    SceneData* scene_ = nullptr;
    Game::InteractionTarget interaction_target_;
    Game::InteractionTarget pending_target_;
    int clip_ = -1;
    bool interact_pending_ = false;
    bool reaching_ = false;
    bool prepared_ = false;
    bool camera_initialized_ = false;
    bool suspended_ = false;
    std::array<bool, SDL_NUM_SCANCODES> keys_down_{};
    bool look_dragging_ = false;
    bool move_touch_ = false;
    bool look_touch_ = false;
    SDL_FingerID move_finger_ = 0;
    SDL_FingerID look_finger_ = 0;
    float touch_start_x_ = 0.0f;
    float touch_start_y_ = 0.0f;
    float touch_x_ = 0.0f;
    float touch_y_ = 0.0f;
    VirtualInputQueue virtual_input_;
    bool virtual_sprint_ = false;
};

PlayerThirdPersonController& thirdPersonController();
} // namespace AppRuntime
