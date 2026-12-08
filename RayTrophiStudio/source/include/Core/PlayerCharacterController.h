#pragma once

// Engine-level player character controller: Jolt capsule motor, look state, input and
// a camera rig. Game-agnostic (CLAUDE.md §9). RTP: game_design.character_controller.
// Plan: docs/dev/FIRST_PERSON_CONTROLLER.md.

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
inline constexpr std::array<const char*, 7> characterClipSlots{
    "Idle", "Walk", "Run", "WalkBack", "StrafeLeft", "StrafeRight", "Reach"};

enum class CharacterView { ThirdPerson, FirstPerson };
inline constexpr std::array<const char*, 2> characterViewNames{"third_person", "first_person"};

// Orbit/shoulder camera. JSON: character_controller.third_person.{distance,height,shoulder,smoothing}.
struct ThirdPersonViewConfig {
    float distance = 4.0f;
    float height = 1.6f;
    float shoulder = 0.45f;
    float smoothing = 10.0f;
};

// Eye camera. JSON: character_controller.first_person.{...}. The view is never smoothed:
// rotation is the latest mouse/pad sum at render time; only the position is interpolated.
struct FirstPersonViewConfig {
    float eye_height = 1.65f;        // m above the feet, standing
    float crouch_eye_height = 0.95f; // m above the feet, crouched
    float fov_deg = 75.0f;           // vertical; 0 keeps the scene camera's FOV
    float pitch_min_deg = -89.0f;
    float pitch_max_deg = 89.0f;
    bool body_visible = false;       // JSON body: "hidden" | "visible" (only with a character)
};

struct GamepadLookConfig {
    bool enabled = true;             // left stick move, right stick look, A jump, B crouch, L3 sprint
    float deadzone = 0.15f;          // fraction of full deflection
    float look_speed_deg = 180.0f;   // deg/s at full right-stick deflection
    float response_exponent = 2.0f;  // 1 linear; >1 finer near the centre
    bool invert_y = false;
};

struct CharacterControllerConfig {
    bool enabled = false;
    CharacterView view = CharacterView::ThirdPerson;
    std::string character;           // optional for first_person
    std::array<std::string, 7> animation_clips;
    PlayerInputBindings input_bindings;
    float move_speed = 2.5f;
    float run_speed = 5.0f;
    ThirdPersonViewConfig third_person;
    FirstPersonViewConfig first_person;
    GamepadLookConfig gamepad;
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
    // Motor feel. 0 keeps the legacy instant response (velocity = input every step).
    float ground_accel = 0.0f;    // m/s^2 towards the commanded velocity; 0 = instant
    float ground_decel = 0.0f;    // m/s^2 when no input; 0 = same as ground_accel
    float air_control = 1.0f;     // 0..1 fraction of ground_accel available in the air
    float coyote_time_s = 0.0f;   // jump still allowed this long after leaving the ground
    float jump_buffer_s = 0.0f;   // a jump pressed this long before landing still fires
    // Crouch. crouch_height 0 disables crouching.
    float crouch_height = 0.0f;   // m, capsule height while crouched (>= 2 * radius)
    float crouch_speed = 1.3f;    // m/s
    bool crouch_toggle = false;   // press toggles instead of hold
    float crouch_transition_s = 0.12f; // eye height blend time
    float footstep_stride = 0.0f; // m between character.footstep events; 0 = none
    bool radial = false;
    Vec3 world_center{0.0f};
    std::vector<std::string> colliders;
};

// Throws std::invalid_argument on a wrong type, range or a removed key; never lets a
// json type_error escape (JSON exceptions abort the process in this build).
CharacterControllerConfig parseCharacterControllerConfig(const nlohmann::json& value);
nlohmann::json characterControllerConfigJson(const CharacterControllerConfig& config);

struct CharacterControllerChanges {
    bool actor = false;
    bool camera = false;
    bool interaction_hint = false;
};

class PlayerCharacterController final {
public:
    ~PlayerCharacterController();
    void configure(const CharacterControllerConfig& config);
    const CharacterControllerConfig& config() const { return config_; }
    void reset();
    void clearInput();
    void setSuspended(bool suspended);
    bool ready() const { return prepared_; }
    const Vec3& position() const { return feet_; }
    bool firstPerson() const { return config_.view == CharacterView::FirstPerson; }
    // Hosts lock the cursor (SDL relative mode) when this is true and the UI is free.
    bool wantsRelativeMouse() const {
        return config_.mouse_look_without_button || firstPerson();
    }
    bool prepare(SceneData& scene, Camera& camera);
    bool handleEvent(const SDL_Event& event, bool ui_captures_input);
    bool requestInteraction();
    bool injectVirtualInput(const VirtualInputCommand& command, bool replace = false);
    void clearVirtualInput();
    // Queue a jump (jump_speed > 0). It stays queued for jump_buffer_s (at least one fixed
    // step). Returns false when the controller is not ready/suspended or jumping is disabled.
    bool requestJump();
    bool hasVirtualInput() const { return virtual_input_.active(); }
    nlohmann::json virtualInputStatus() const;
    const Game::InteractionTarget& interactionTarget() const { return interaction_target_; }
    CharacterControllerChanges tick(float dt_seconds, Camera& camera);

private:
    // Per-rig camera state. The motor (feet, velocity, Jolt handle) is shared by every rig.
    struct ThirdPersonRigState {
        Vec3 eye{0.0f};
        Vec3 target{0.0f};
        bool initialized = false;
    };
    struct GamepadState {
        bool connected = false;
        Vec3 move{0.0f};          // x strafe, z forward
        bool jump_down = false;
        bool crouch_down = false;     // held crouch (hold mode)
        bool crouch_button = false;   // raw B, for toggle edges
        bool sprint_down = false;
    };

    Vec3 upAt(const Vec3& position) const;
    Vec3 interpolatedFeet() const;
    Vec3 viewHeading(const Vec3& up) const;
    bool stepCharacter(const Vec3& input, float dt);
    void stepCrouch();
    void releaseCharacter();
    bool updateCamera(Camera& camera, float dt);
    bool updateThirdPersonCamera(Camera& camera, float dt);
    bool updateFirstPersonCamera(Camera& camera, float dt);
    static bool writeCamera(Camera& camera, const Vec3& eye, const Vec3& target, const Vec3& up);
    void pollGamepad(float dt);
    void post(const char* type, float value) const;
    void play(int clip);
    void look(float dx, float dy);
    bool updateReach(Camera& camera, float dt);
    bool actionDown(PlayerInputAction action) const;
    bool crouchWanted() const;
    bool sprinting() const;
    RayTrophiSim::JoltIntegration::JoltWorld* activeCollisionWorld() const;

    CharacterControllerConfig config_;
    std::string character_;
    std::array<std::string, 7> clips_;
    std::vector<std::shared_ptr<Transform>> transforms_;
    std::vector<Matrix4x4> initial_transforms_;
    std::vector<std::string> hidden_meshes_;     // body meshes this controller hid
    std::weak_ptr<RayTrophiSim::RigidBodySystem> shared_physics_system_;
    std::unique_ptr<RayTrophiSim::JoltIntegration::JoltWorld> fallback_world_;
    std::vector<uint32_t> owned_collider_bodies_;
    uint32_t character_handle_ = 0xffffffffu;   // JoltCharacterHandle (kInvalidCharacter)
    bool character_on_ground_ = false;
    bool character_on_steep_ = false;
    bool jump_pending_ = false;
    float jump_timer_ = 0.f;
    float time_since_ground_ = 0.f;
    bool jumped_since_ground_ = false;
    float last_landing_speed_ = 0.f;
    float stride_accum_ = 0.f;
    bool crouched_ = false;
    bool crouch_blocked_ = false;
    bool crouch_toggled_ = false;
    float eye_height_ = 0.f;                     // current, blends on crouch
    Vec3 character_velocity_{0.0f};
    Vec3 horizontal_velocity_{0.0f};             // relative to the ground, accel state
    Vec3 ground_normal_{0, 1, 0};
    Vec3 spawn_forward_{0, 0, -1};
    Vec3 reference_forward_{0, 0, -1};
    Vec3 facing_{0, 0, -1};
    Vec3 spawn_{0.0f};
    Vec3 feet_{0.0f};
    Vec3 previous_feet_{0.0f};
    ThirdPersonRigState third_person_rig_;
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
    bool virtual_crouch_ = false;
    GamepadState pad_;
};

PlayerCharacterController& characterController();
} // namespace AppRuntime
