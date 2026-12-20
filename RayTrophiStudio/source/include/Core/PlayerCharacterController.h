#pragma once

// Engine-level player character controller: Jolt capsule motor, look state, input and
// a camera rig. Game-agnostic (CLAUDE.md §9). RTP: game_design.character_controller.
// Plan: docs/dev/FIRST_PERSON_CONTROLLER.md.

#include "Vec3.h"
#include "Matrix4x4.h"
#include "Game/GameRuntime.h"
#include "Core/AimDof.h"
#include "Core/PlayerInputBindings.h"
#include "Core/VirtualInputQueue.h"
#include "Core/ViewModelAnimator.h"
#include "Core/ViewModelPresentation.h"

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

// What happens to the character meshes in first person. ShadowOnly keeps their
// shadow (per-object ray visibility, Backend/ObjectRayVisibility.h).
enum class FirstPersonBody { Hidden, Visible, ShadowOnly };
inline constexpr std::array<const char*, 3> firstPersonBodyNames{"hidden", "visible", "shadow_only"};

enum class ColliderMode { List, AllStatic };
inline constexpr std::array<const char*, 2> colliderModeNames{"list", "all_static"};

// Orbit/shoulder camera. JSON: character_controller.third_person.{distance,height,shoulder,smoothing}.
struct ThirdPersonViewConfig {
    float distance = 4.0f;
    float height = 1.6f;
    float shoulder = 0.45f;
    float smoothing = 10.0f;
};

// Walk bob (F4). JSON first_person.head_bob. Phase advances with ground distance, so it
// stops with the feet; amplitude 0 and sway 0 = off (the eye pose is then untouched).
struct HeadBobConfig {
    float amplitude = 0.0f;     // m, vertical (two bounces per cycle)
    float sway = 0.0f;          // m, sideways (one swing per cycle)
    float cycle_length = 1.5f;  // m walked per full left-right cycle
};

// Landing dip (F4). JSON first_person.land_dip. depth = min(max, per_speed * fall speed),
// eased down and back over recover_s. per_speed 0 = off.
struct LandDipConfig {
    float per_speed = 0.0f;     // m of dip per m/s of landing speed
    float max = 0.25f;          // m
    float recover_s = 0.3f;
};

// View-model (F6). JSON first_person.view_model. A scene object held in front of the eye:
// placed in camera space every frame, drawn with its own FOV and pulled toward the eye by
// depth_scale so it never sinks into walls. Both are plain linear maps in camera space
// (FOV = x/y scale, depth = uniform shrink about the eye), so every renderer and every
// depth consumer (TAA, RT shadows, reflections) sees one consistent world position.
// Casts no shadow (camera-only ray visibility while active). object "" = off.
struct ViewModelConfig {
    std::string object;                       // scene object name; its parts keep their layout
    Vec3 offset{0.2f, -0.22f, -0.45f};        // camera space, m: x right, y up, z back
    Vec3 rotation_deg{0.0f};                  // camera space, Rz*Ry*Rx (composeTRS order)
    float fov_deg = 0.0f;                     // 0 = the camera FOV (zooms with aim); else fixed
    float depth_scale = 0.05f;                // 1 = true size and depth; smaller = nearer the eye
    std::string flash_object;                  // optional, a named view-model piece
    // Animated view-model (G5): states -> clips of an imported character's own animator.
    // `animations` all empty = static held object. character "" = `object`.
    std::string character;
    ViewModelAnimConfig animations;
    ViewModelPresentation presentation;
    ViewModelReticle reticle;
    float flash_duration_s = 0.075f;
    // Held-tool clearance (P2). A sphere cast from the steady eye along the view measures how
    // close a wall is; the held object then retracts toward the eye and tilts its muzzle up.
    // Distances are TRUE scale (before depth_scale). length_m 0 = off. First person only.
    struct ViewModelClearance {
        float length_m = 0.f;     // reach of the probe; 0 = off
        float radius_m = 0.05f;   // probe sphere radius
        float raise_deg = 35.f;   // muzzle-up tilt at full obstruction
        float retract_m = 0.f;    // pull back toward the eye at full obstruction; 0 = length_m*0.6
        float response_s = 0.08f; // exponential smoothing time; 0 = snap
        float fire_block = 1.01f; // obstruction >= this refuses fire; > 1 = never
    } clearance;
};

struct FirstPersonLeanConfig {
    float distance_m = 0.0f;  // zero disables leaning
    float transition_s = 0.13f;
    float roll_deg = 8.0f;
    float clearance_m = 0.11f;
};

// Eye camera. JSON: character_controller.first_person.{...}. The view is never smoothed:
// rotation is the latest mouse/pad sum at render time; only the position is interpolated.
struct FirstPersonViewConfig {
    float eye_height = 1.65f;        // m above the feet, standing
    float crouch_eye_height = 0.95f; // m above the feet, crouched
    float fov_deg = 75.0f;           // vertical; 0 keeps the scene camera's FOV
    float pitch_min_deg = -89.0f;
    float pitch_max_deg = 89.0f;
    FirstPersonBody body = FirstPersonBody::Hidden;  // JSON body: firstPersonBodyNames
    HeadBobConfig head_bob;
    LandDipConfig land_dip;
    ViewModelConfig view_model;
    FirstPersonLeanConfig lean;
};

// Fire (F5). One ray per shot from the steady eye along the view (bob/shake never move it)
// against Jolt colliders: the controller's own colliders (one body per object) and scene
// rigid bodies. Posts character.fire (every shot) and character.hit (target = object name).
// What a hit does is a rule, e.g. character.hit -> entity.damage {entity:"$target"}.
// Optional cost per shot, spent from a named entity resource (Game components). The engine
// knows no "ammo": a magazine is resource "ammo" + rule character.reload -> resource.transfer.
// A shot the resource cannot pay (empty, or locked by a running transfer) is not fired and
// posts character.fire_blocked (target = shooter, other = resource).
struct FireCost {
    std::string entity;      // components entity; empty = the shooter (character.* target)
    std::string resource;    // empty = free fire
    float amount = 1.0f;
};

struct FireConfig {
    float range = 0.0f;          // m; 0 = fire off
    float cooldown_s = 0.15f;    // min time between shots; a press inside it waits for it
    bool automatic = false;      // default hold-to-repeat behavior
    std::string mode_var;        // optional scene boolean overriding automatic
    FireCost cost;
};

// Aim (F5). Held aim blends the camera FOV and the look speed; posts character.aim 1/0.
struct AimConfig {
    float fov_deg = 0.0f;        // 0 = no zoom; else the vertical FOV at full aim
    float transition_s = 0.12f;  // 0 = instant
    float look_scale = 1.0f;     // look-speed multiplier at full aim
    AimDofConfig dof;
};

struct GamepadLookConfig {
    bool enabled = true;             // left stick move, right stick look, A jump, B crouch, L3 sprint,
                                     // RT fire, LT aim, X reload
    float deadzone = 0.15f;          // fraction of full deflection
    float look_speed_deg = 180.0f;   // deg/s at full right-stick deflection
    float response_exponent = 2.0f;  // 1 linear; >1 finer near the centre
    bool invert_y = false;
};

struct ScatterContacts;
struct ScatterContactRule {
    std::string group, source;
    float radius = 0.f, height = 0.f;
    bool solid = false;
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
    // Pushing dynamic bodies (Jolt CharacterVirtual). mass_kg is the weight the character
    // puts on what it stands on; push_strength_n caps the force it can push with (0 = it
    // cannot shove props, only collide). A prop as tall as step_height is climbed instead.
    float mass_kg = 70.0f;
    float push_strength_n = 100.0f;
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
    FireConfig fire;
    AimConfig aim;
    bool radial = false;
    Vec3 world_center{0.0f};
    // Static collision set. JSON character_controller.colliders is either an array (the
    // include list) or {mode:"list"|"all_static", include:[...], exclude:[...]}.
    // list: only the named meshes collide (every other mesh is a ghost).
    // all_static: every visible mesh without a rigid body (minus the view-model and the
    // character's own body meshes) collides, minus `collider_exclude`; `colliders` still
    // forces extra names in. The object form is saved back as an object (round-trip).
    ColliderMode collider_mode = ColliderMode::List;
    std::vector<std::string> colliders;          // include list
    std::vector<std::string> collider_exclude;
    std::vector<ScatterContactRule> scatter_contacts;
    bool colliders_object_form = false;          // loaded/edited as an object, not a bare array
};

// Throws std::invalid_argument on a wrong type, range or a removed key; never lets a
// json type_error escape (JSON exceptions abort the process in this build).
void validateScatterContacts(const CharacterControllerConfig& config);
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
    float currentCapsuleHeight() const {
        return (crouched_ && config_.crouch_height > 0.f) ? config_.crouch_height
                                                          : config_.capsule_height;
    }
    RayTrophiSim::JoltIntegration::JoltWorld* collisionWorld() const {
        return activeCollisionWorld();
    }
    std::string bodyName(uint32_t body) const;
    bool firstPerson() const { return config_.view == CharacterView::FirstPerson; }
    Vec3 reticleOffset() const { return suspended_ ? Vec3(0.f) : reticle_offset_; }
    // Hosts lock the cursor (SDL relative mode) when this is true and the UI is free.
    bool wantsRelativeMouse() const {
        return config_.mouse_look_without_button || firstPerson();
    }
    bool prepare(SceneData& scene, Camera& camera);
    bool handleEvent(const SDL_Event& event, bool ui_captures_input);
    bool requestInteraction();
    bool injectVirtualInput(const VirtualInputCommand& command, bool replace = false);
    void clearVirtualInput();
    // Queue a shot (fire.range > 0); it fires once the cooldown allows. False when not ready.
    bool requestFire();
    // Posts character.reload at once (what it does is a rule). False when not ready/suspended.
    bool requestReload();
    // Moves the character to `feet` (respawn): velocity, pending jump/fire and crouch reset.
    // False when not prepared. Does not change the facing.
    bool teleport(const Vec3& feet);
    // Sets the look orientation (radians): yaw about up, relative to the spawn heading (the
    // `yaw` of the status), pitch clamped like mouse look. Resets third-person rig smoothing.
    // False when not prepared.
    bool setYawPitch(float yaw_rad, float pitch_rad);
    // Queue a jump (jump_speed > 0). It stays queued for jump_buffer_s (at least one fixed
    // step). Returns false when the controller is not ready/suspended or jumping is disabled.
    bool requestJump();
    bool hasVirtualInput() const { return virtual_input_.active(); }
    nlohmann::json virtualInputStatus() const;
    // Visible meshes with no collider and no rigid body, measured at prepare().
    size_t ghostMeshCount() const { return ghost_mesh_count_; }
    const std::vector<std::string>& ghostMeshSample() const { return ghost_mesh_sample_; }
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
        bool fire_down = false;       // right trigger
        bool aim_down = false;        // left trigger
        bool reload_button = false;   // X, for edges
    };
    struct FireRecord {
        bool hit = false;
        std::string object;           // empty: missed, or a body with no scene name
        Vec3 origin{0.0f};
        Vec3 direction{0.0f};
        Vec3 point{0.0f};             // the hit, or the end of the ray
        Vec3 normal{0.0f};
        float distance = 0.f;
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
    void updateFirstPersonLean(const Vec3& right, Vec3& eye, float dt);
    static bool writeCamera(Camera& camera, const Vec3& eye, const Vec3& target, const Vec3& up);
    // Adds head bob / land dip / camera shake to the steady pose and writes it. The
    // steady pose is kept for the interaction ray, which must not shake.
    bool writeCameraWithEffects(Camera& camera, const Vec3& eye, const Vec3& target,
                                const Vec3& up, float dt);
    void pollGamepad(float dt);
    void post(const char* type, float value) const;
    void postAt(const char* type, const std::string& target, const std::string& other,
                const Vec3& position, const Vec3& normal, float value) const;
    std::string playerName() const;
    std::string fireCostEntity() const;
    bool fireHeld() const;
    bool aimHeld() const;
    void updateAim(float dt);
    bool applyAimFov(Camera& camera);
    void updateFire(float dt, const Camera& camera);
    void fireShot(const Camera& camera);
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
    struct SavedRayVisibility { std::string name; bool camera = true; bool shadow = true; };
    std::vector<SavedRayVisibility> shadow_only_meshes_;  // body meshes set to shadow only
    // View-model (F6): one entry per distinct transform of the object's meshes.
    struct ViewModelPiece {
        std::shared_ptr<Transform> transform;
        Matrix4x4 initial_current;   // restored by reset()
        Matrix4x4 camera_relative;   // T(offset) R local base^-1: current = C K camera_relative
        bool flash_only = false;    // no visible part shares this handle
    };
    std::vector<ViewModelPiece> view_model_pieces_;
    std::vector<SavedRayVisibility> view_model_rays_;     // ray visibility before camera-only
    float view_model_near_ = 0.f;    // m, nearest point to the eye after depth_scale
    float view_model_fov_ratio_ = 1.f;
    Vec3 reticle_offset_{0.f};
    bool prepareViewModel(const SceneData& scene);
    ViewModelAnimator view_model_anim_;
    bool updateViewModel(const Camera& camera);
    void updateViewModelReticle(const Camera& camera);
    bool updateViewModelFlash();
    void updateClearance(float dt);
    float clearance_obstruction_ = 0.f;      // smoothed 0..1
    float clearance_target_ = 0.f;           // last accepted (hysteresis-filtered) probe result
    float clearance_hit_distance_ = -1.f;    // m, -1 = no hit
    std::uint64_t clearance_fire_refused_ = 0;
    bool view_model_flash_ready_ = false;
    bool view_model_flash_active_ = false;
    float view_model_flash_remaining_ = 0.0f;
    uint64_t view_model_flash_pulses_ = 0;
    std::weak_ptr<RayTrophiSim::RigidBodySystem> shared_physics_system_;
    std::unique_ptr<RayTrophiSim::JoltIntegration::JoltWorld> fallback_world_;
    // Visible meshes with neither a collider nor a rigid body ("ghost" meshes), measured
    // at prepare(): distinct names in scene order. Reported in the status.
    size_t ghost_mesh_count_ = 0;
    std::vector<std::string> ghost_mesh_sample_;     // first 8
    std::unique_ptr<ScatterContacts> scatter_contacts_;
    std::vector<uint32_t> owned_collider_bodies_;
    std::vector<std::pair<uint32_t, std::string>> owned_collider_names_;   // body -> object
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
    float lean_requested_ = 0.0f;
    float lean_offset_m_ = 0.0f;
    bool lean_blocked_ = false;
    float bob_phase_ = 0.f;                      // rad, advanced per fixed step
    float previous_bob_phase_ = 0.f;
    float bob_weight_ = 0.f;                     // 0..1, fades the bob in/out
    float land_dip_depth_ = 0.f;                 // m, of the running dip
    float land_dip_time_ = -1.f;                 // s since landing; <0 = none
    bool camera_effects_active_ = false;         // last written pose was offset
    Vec3 steady_eye_{0.0f};                      // last pose before effects
    Vec3 steady_target_{0.0f};
    Vec3 effect_offset_{0.0f};                   // world offset added to the eye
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
    std::uint64_t ticks_ = 0;                    // tick() calls that ran (not suspended)
    std::uint64_t virtual_looks_applied_ = 0;    // injected look samples that reached look()
    float virtual_look_total_dx_ = 0.f;          // sum of the injected yaw (rad), pre-scale
    float virtual_lean_ = 0.0f;
    bool virtual_sprint_ = false;
    bool virtual_crouch_ = false;
    bool virtual_fire_ = false;
    bool virtual_aim_ = false;
    bool fire_pending_ = false;
    bool fire_mouse_down_ = false;
    bool aim_mouse_down_ = false;
    float fire_cooldown_ = 0.f;
    std::uint64_t fire_blocked_ = 0;
    uint64_t shots_ = 0;
    FireRecord last_fire_;
    bool aiming_ = false;                        // last posted aim state
    float aim_blend_ = 0.f;                      // 0..1
    float base_fov_ = 0.f;                       // camera FOV the aim blends from
    float current_fov_ = 0.f;                    // last FOV this controller wrote
    AimDofState aim_dof_;
    GamepadState pad_;
};

PlayerCharacterController& characterController();
} // namespace AppRuntime
