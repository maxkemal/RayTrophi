#include "Game/GameRuntime.h"
#include "CameraSpot.h"
#include "FootstepMix.h"
#include "PlayerBreathing.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "Camera.h"
#include "Atmosphere/OutdoorDaylight.h"
#include "Core/PlayerCharacterController.h"
#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameDesign.h"
#include "Game/GameFlow.h"
#include "Game/GameModule.h"
#include "Game/GameNpc.h"
#include "Game/GameNpcPerception.h"
#include "Game/GameNpcTactics.h"
#include "Game/GameRulesV2.h"
#include "Game/GameScript.h"
#include "Game/GameSession.h"
#include "Game/GameSimBridge.h"
#include "Game/GameStateMachine.h"
#include "Game/HudBriefing.h"
#include "Game/HudCanvas.h"
#include "Game/InputMap.h"
#include "Game/InteractionTargetScorer.h"
#include "GameDoors.h"
#include "Transform.h"
#include "globals.h"
#include "imgui.h"
#include "Animation/PhysicalAnimation.h"
#ifndef RT_PLAYER
#include "Animation/RigPoseView.h"
#include "AnimationController.h"
#include "Api/RtApiAnimation.h"
#include "Api/RtApiGame.h"
#endif
#include "Input/ExternalBodyRig.h"
#include "RigidBodySystem.h"
#include "TriangleMesh.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>

namespace Game {
namespace {
double metric_sample_time = 0.0;
double runtime_clock_s = 0.0;
PlayerBreathing breathing;
// Module-reported game metrics (see ModuleHooks::sample_metrics); mirrored into
// Game::blackboard() under scope "scene" and consumed by Session::tick.
std::map<std::string, double, std::less<>> metrics;
double contact_time = 0.0;
std::vector<std::string> contact_targets;
nlohmann::json authored_session;
bool authored_session_active = false;
struct PreviousSession {
  Session session;
  double metric_sample_time;
  std::map<std::string, double, std::less<>> metrics;
  double contact_time;
  std::vector<std::string> targets;
};
std::optional<PreviousSession> previous_session;

// Bridges rigid-body contact/sensor events into the game event queue while the
// game runtime ticks. Contact capture may already be on for another consumer
// (fracture), so the previous flag is remembered and restored; the system's
// sensor flag is write-only here, and nothing else consumes sensor events, so
// it is restored to off.
struct PhysicsEventTap {
  std::weak_ptr<RayTrophiSim::RigidBodySystem> system;
  bool engaged = false;
  bool previous_contact = false;
  std::uint64_t serial = 0;
};
PhysicsEventTap physics_tap;
constexpr float kMinImpactImpulse = 0.5f;
constexpr std::size_t kMaxPhysicsEventsPerTick = 256;

void releasePhysicsEventTap() {
  if (physics_tap.engaged) {
    if (auto system = physics_tap.system.lock()) {
      system->setContactEventsEnabled(physics_tap.previous_contact);
      system->setSensorEventsEnabled(false);
    }
  }
  physics_tap = {};
}

void pumpPhysicsEvents(SceneData &scene, double time_s,
                       std::vector<Event> &emitted) {
  auto *system = scene.rigid_body_system.get();
  if (!system) {
    releasePhysicsEventTap();
    return;
  }
  if (physics_tap.system.lock().get() != system) {
    releasePhysicsEventTap();
    physics_tap.system = scene.rigid_body_system;
  }
  if (!physics_tap.engaged) {
    physics_tap.previous_contact = system->contactEventsEnabled();
    physics_tap.engaged = true;
    physics_tap.serial =
        system->eventSerial(); // events already in the buffer are stale
    system->setContactEventsEnabled(true);
    system->setSensorEventsEnabled(true);
    return;
  }
  if (system->eventSerial() == physics_tap.serial) {
    return; // no physics step since the last poll; the buffers still hold old
            // events
  }
  physics_tap.serial = system->eventSerial();
  std::size_t budget = kMaxPhysicsEventsPerTick;
  for (const auto &impact : system->contactEvents()) {
    if (budget == 0) {
      break;
    }
    if (!impact.is_new || impact.impulse < kMinImpactImpulse) {
      continue;
    }
    const bool a_named = !impact.source_a.empty();
    if (!a_named && impact.source_b.empty()) {
      continue;
    }
    Event ev;
    ev.type = "physics.impact";
    ev.target = a_named ? impact.source_a : impact.source_b;
    ev.other = a_named ? impact.source_b : impact.source_a;
    ev.value = impact.impulse;
    ev.position[0] = impact.point.x;
    ev.position[1] = impact.point.y;
    ev.position[2] = impact.point.z;
    // Contact normal points from body A toward B; flip it when B is the target.
    const float flip = a_named ? 1.0f : -1.0f;
    ev.normal[0] = impact.normal.x * flip;
    ev.normal[1] = impact.normal.y * flip;
    ev.normal[2] = impact.normal.z * flip;
    ev.time_s = time_s;
    emitted.push_back(std::move(ev));
    --budget;
  }
  for (const auto &zone : system->sensorEvents()) {
    if (budget == 0) {
      break;
    }
    if (zone.sensor.empty()) {
      continue;
    }
    Event ev;
    ev.type = zone.entered ? "zone.enter" : "zone.exit";
    ev.target = zone.sensor;
    ev.other = zone.other;
    ev.value = zone.entered ? 1.0f : 0.0f;
    ev.time_s = time_s;
    emitted.push_back(std::move(ev));
    --budget;
  }
}

bool collectContactTargets(SceneData &scene, const nlohmann::json &config,
                           std::vector<std::string> &targets,
                           std::string &error) {
  if (!config.contains("contact_targets") ||
      !config["contact_targets"].is_array()) {
    return true;
  }
  for (const auto &value : config["contact_targets"]) {
    if (!value.is_string()) {
      error = "contact_target_requires_name";
      return false;
    }
    const auto &name = value.get_ref<const std::string &>();
    if (!scene.getFlatNodeMesh(name)) {
      error = "unknown_flat_contact_target: " + name;
      return false;
    }
    targets.push_back(name);
  }
  return true;
}

using RayTrophiSim::JoltIntegration::JoltWorld;
using RayTrophiSim::JoltIntegration::RaycastHit;

struct DoorTarget {
  std::string object;
  std::weak_ptr<Transform> transform;
  Matrix4x4 closed_pose;
  Vec3 center{0.0f};
  float yaw = 0.0f;
  float open_duration_s = 0.45f;
  float open_progress = 0.0f;
  bool open = false;
  bool initially_open = false;
  bool locked = false;
  bool initial_locked = false;
  std::string key_resource;
  float key_amount = 1.0f;
  bool consume_key = false;
};
std::vector<DoorTarget> doors;
std::uint64_t door_revision = 0;

bool applyDoorProgress(DoorTarget &door, float progress) {
  auto transform = door.transform.lock();
  if (!transform) {
    return false;
  }
  door.open_progress = std::clamp(progress, 0.0f, 1.0f);
  if (door.open_progress <= 0.0f) {
    transform->setCurrent(door.closed_pose);
  } else {
    const float p = door.open_progress;
    const float eased = p * p * (3.0f - 2.0f * p);
    const auto &base = transform->base;
    const auto rotation = Matrix4x4::rotationY(door.yaw * eased);
    transform->setCurrent(door.closed_pose * base * rotation * base.inverse());
  }
  g_gpu_refit_pending = true;
  return true;
}

bool applyDoorPose(DoorTarget &door, bool open, bool instant = false) {
  auto transform = door.transform.lock();
  if (!transform) {
    return false;
  }
  door.open = open;
  if (instant || door.open_duration_s <= 1e-4f) {
    return applyDoorProgress(door, open ? 1.0f : 0.0f);
  }
  return true;
}

void tickDoors(float dt) {
  if (dt <= 0.0f || doors.empty()) {
    return;
  }
  for (auto &door : doors) {
    const float target = door.open ? 1.0f : 0.0f;
    if (std::fabs(door.open_progress - target) <= 1e-5f) {
      continue;
    }
    if (door.open_duration_s <= 1e-4f) {
      (void)applyDoorProgress(door, target);
      continue;
    }
    const float delta = dt / door.open_duration_s;
    const float next = (target > door.open_progress)
                           ? (std::min)(target, door.open_progress + delta)
                           : (std::max)(target, door.open_progress - delta);
    (void)applyDoorProgress(door, next);
  }
}

bool resetDoors() {
  bool changed = false;
  for (auto &door : doors) {
    if (auto transform = (door.open || door.open_progress > 0.0f)
                             ? door.transform.lock()
                             : nullptr) {
      transform->setCurrent(door.closed_pose);
      changed = true;
    }
  }
  doors.clear();
  door_revision = 0;
  return changed;
}

void updateDoors(SceneData &scene, std::uint64_t revision) {
  if (revision == door_revision) {
    return;
  }
  g_gpu_refit_pending |= resetDoors();
  door_revision = revision;
  for (const auto &entry : Game::authoredInteractionTargets()) {
    DoorTarget door;
    door.object = entry.at("object").get<std::string>();
    const auto *mesh = scene.getFlatNodeMesh(door.object);
    if (!mesh || !mesh->geometry || !mesh->transform) {
      continue;
    }
    const auto *vertices = mesh->geometry->get_positions_orig();
    const auto count = mesh->geometry->get_positions_orig_count();
    if (!vertices || count == 0) {
      continue;
    }
    Vec3 lo = vertices[0];
    Vec3 hi = lo;
    for (size_t i = 1; i < count; ++i) {
      for (int axis = 0; axis < 3; ++axis) {
        lo[axis] = (std::min)(lo[axis], vertices[i][axis]);
        hi[axis] = (std::max)(hi[axis], vertices[i][axis]);
      }
    }
    door.center = (lo + hi) * .5f;
    door.transform = mesh->transform;
    door.closed_pose = mesh->transform->current;
    door.yaw = entry.at("open_yaw_degrees").get<float>() * .01745329252f;
    door.open_duration_s = entry.value("open_duration_s", 0.45f);
    door.initially_open = entry.value("initially_open", false);
    door.initial_locked = entry.value("locked", false);
    door.locked = door.initial_locked;
    door.key_resource = entry.value("key_resource", std::string());
    door.key_amount = entry.value("key_amount", 1.0f);
    door.consume_key = entry.value("consume_key", false);
    if (door.initially_open) {
      (void)applyDoorPose(door, true, true);
    }
    doors.push_back(std::move(door));
  }
}

DoorTarget *findDoorTarget(SceneData &scene, const std::string &object) {
  updateDoors(scene, Game::authoredInteractionRevision());
  for (auto &door : doors) {
    if (door.object == object) {
      return &door;
    }
  }
  return nullptr;
}

void postDoorEvent(const char *type, const DoorTarget &door,
                   const Vec3 &position, float value,
                   const std::string &other = {}) {
  Event event;
  event.type = type;
  event.target = door.object;
  event.other = other;
  event.position[0] = position.x;
  event.position[1] = position.y;
  event.position[2] = position.z;
  event.value = value;
  event.time_s = runtime_clock_s;
  postEvent(std::move(event));
}

struct InteractionQuery {
  const JoltWorld &collision;
  const Vec3 &player;
  const InteractionTargetScorer &scorer;
  InteractionTarget target;
  float best_score = -1.f;

  void consider(InteractionTarget candidate, float radius, const Vec3 &half_extent) {
    const float score = scorer.score(candidate.position, radius);
    if (score < 0.f || score <= best_score) {
      return;
    }
    const Vec3 offset = candidate.position - player;
    const float length = offset.length();
    const float ray_length = length - radius - .04f;
    RaycastHit hit;
    if (ray_length > 0.f &&
        collision.raycast(player, offset / length, ray_length, hit)) {
      // The ray ends at the target's centre, so a solid target is hit on its own surface first.
      constexpr float skin = .05f;
      const Vec3 away = hit.point - candidate.position;
      if (std::abs(away.x) > half_extent.x + skin || std::abs(away.y) > half_extent.y + skin ||
          std::abs(away.z) > half_extent.z + skin) {
        return;
      }
    }
    best_score = score;
    target = candidate;
  }
};

#ifndef RT_PLAYER
struct StudioPlayerState {
  std::weak_ptr<Camera> camera;
  Vec3 eye, target, up;
  float vfov = 45.0f, fov = 45.0f; // first-person play overrides the FOV
  std::string character;
  rtapi::AnimPlaybackInfo animation;
  bool has_animation = false;
  bool used_graph = false;
  bool rest_pose = false;
  bool animation_replaced = false;
  bool relative_mouse = false;
  float elapsed = 0.0f;
  float animation_origin = 0.0f;
  bool animation_started = false;
};
StudioPlayerState studio_player;

void releaseStudioMouse() {
  if (studio_player.relative_mouse) {
    SDL_SetRelativeMouseMode(SDL_FALSE);
    studio_player.relative_mouse = false;
  }
}
#endif

bool execute(SceneData &scene, const RuleAction &command, std::string &error) {
  const auto &action = command.action;
  if (!action.is_object() || !action.contains("type") ||
      !action["type"].is_string()) {
    error = "unsupported_rule_action";
    return false;
  }
  const ActionSpec *spec =
      registry().findAction(action["type"].get_ref<const std::string &>());
  if (!spec) {
    error = "unsupported_rule_action";
    return false;
  }
  ActionContext context{
      scene, command, [](std::string_view metric, double value) {
        metrics[std::string(metric)] = value;
        std::string ignored;
        (void)blackboard().set("scene", metric, value, ignored);
      }};
  return spec->execute(context, error);
}

void sampleContacts(SceneData &scene,
                    const std::map<int, Input::BodyPerson> &people) {
  // Analytic joint spheres against named flat-mesh world AABBs. No Triangle
  // facades.
  for (const auto &object : scene.world.objects) {
    const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
    if (!mesh || std::find(contact_targets.begin(), contact_targets.end(),
                           mesh->nodeName) == contact_targets.end()) {
      continue;
    }
    AABB box;
    if (!mesh->bounding_box(0, 0, box)) {
      continue;
    }
    for (const auto &entry : people) {
      const auto &person = entry.second;
      if (person.confidence < 0.5) {
        continue;
      }
      for (const char *name :
           {"l_wrist", "r_wrist", "l_ankle", "r_ankle", "pelvis"}) {
        const auto &point = person.joints.at(name);
        if (point[3] < 0.5) {
          continue;
        }
        const double radius = std::string(name) == "pelvis" ? 0.18 : 0.09;
        double squared = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
          const double closest =
              std::clamp(point[axis], static_cast<double>(box.min[axis]),
                         static_cast<double>(box.max[axis]));
          squared += (point[axis] - closest) * (point[axis] - closest);
        }
        if (squared <= radius * radius) {
          Event event;
          event.type = "contact";
          event.target = mesh->nodeName;
          event.person = person.id;
          // The game clock (runtime_clock_s, clamped per frame) is what Rules
          // v2 cooldowns and delay_ms compare against; the body-pose clock is
          // not clamped and runs ahead after any hitch, parking delayed
          // actions.
          event.time_s = runtime_clock_s;
          event.value = 1.0f;
          for (int axis = 0; axis < 3; ++axis) {
            event.position[axis] = static_cast<float>(point[axis]);
          }
          postEvent(event);
          break; // one event per person/mesh, never one per joint
        }
      }
    }
  }
}
} // namespace

PlaytestState &playtest() {
  static PlaytestState state;
  return state;
}

void resetRuntime() {
    breathing = {};
    FootstepMix::lastStep.clear();
  PhysicalAnimation::clear();
  resetNpcPerception();
  resetNpcTactics();
  resetNpcRuntimeState();
  authored_session = nullptr;
  authored_session_active = false;
  previous_session.reset();
  resetDoors();
#ifndef RT_PLAYER
  AppRuntime::characterController().reset();
  // Project replacement may run on the loading thread. Release SDL capture
  // on the next Studio frame, leaving no references into the old scene.
  const bool captured = studio_player.relative_mouse;
  studio_player = {};
  studio_player.relative_mouse = captured;
  playtest() = {};
#endif
  Input::resetExternalBodyRigs();
  session().clear();
  blackboard().clearSceneAndEntities();
  components().clear();
  rulesV2().clear();
  hudCanvas().clear();
  hudBriefing().clear();
  simBridge().reset();
  releasePhysicsEventTap();
  Input::bodyPoses().clear();
  metric_sample_time = contact_time = runtime_clock_s = 0.0;
  setInputMapClock(0.0);
  metrics.clear();
  contact_targets.clear();
  std::vector<Event> discarded;
  drainEvents(discarded);
}

void loadPlayerController(const std::string &project_path) {
  const auto &authored = Game::authoredCharacterController();
  auto &controller = AppRuntime::characterController();
  // A queued scene.load may carry a spawn position for the player (one shot).
  const auto with_spawn_override = [](nlohmann::json config) {
    float position[3];
    if (config.is_object() && Game::takeSpawnOverride(position)) {
      config["spawn"] = {position[0], position[1], position[2]};
    }
    return config;
  };
  if (!authored.is_null()) {
    controller.configure(AppRuntime::parseCharacterControllerConfig(
        with_spawn_override(authored)));
    return;
  }
  if (!project_path.empty()) {
    auto sidecar = std::filesystem::path(
        std::u8string(project_path.begin(), project_path.end()));
    sidecar += ".controller.json";
    if (std::filesystem::exists(sidecar)) {
      std::ifstream stream(sidecar);
      controller.configure(AppRuntime::parseCharacterControllerConfig(
          with_spawn_override(nlohmann::json::parse(stream))));
      return;
    }
  }
  controller.configure({});
}

bool preparePlayerController(SceneData &scene) {
  return scene.camera &&
         AppRuntime::characterController().prepare(scene, *scene.camera);
}

AppRuntime::CharacterControllerChanges tickPlayerController(SceneData &scene,
                                                            float dt) {
  // game_state pause: the character stands still (Player and Studio frame step).
  if (gameplayFrozen()) {
    return AppRuntime::CharacterControllerChanges{};
  }
  return scene.camera
             ? AppRuntime::characterController().tick(dt, *scene.camera)
             : AppRuntime::CharacterControllerChanges{};
}

InteractionTarget
pickInteractionTarget(SceneData &scene, const JoltWorld &collision,
                      const Vec3 &player, const Vec3 &view_origin,
                      const Vec3 &view_direction, float reach) {
  const InteractionTargetScorer scorer(player, view_origin, view_direction,
                                       reach);
  InteractionQuery query{collision, player, scorer, {}};
  for (const auto &provider : registry().interactionProviders()) {
    if (!registry().isModuleEnabled(provider.module)) {
      continue;
    }
    provider.visit(scene, [&](const InteractionCandidate &candidate) {
      query.consider({provider.kind, candidate.index, candidate.position,
                      candidate.revision, provider.reach_animation},
                     candidate.radius, candidate.half_extent);
    });
  }
  return query.target;
}

bool activateInteractionTarget(SceneData &scene,
                               const InteractionTarget &target) {
  const InteractionProvider *provider =
      registry().findInteractionProvider(target.kind);
  return provider && provider->activate(scene, target);
}

namespace detail {
void visitDoors(
    SceneData &scene,
    const std::function<void(const InteractionCandidate &)> &visit) {
  const auto revision = Game::authoredInteractionRevision();
  updateDoors(scene, revision);
  for (size_t i = 0; i < doors.size(); ++i) {
    const auto &door = doors[i];
    const auto *mesh = scene.getFlatNodeMesh(door.object);
    if (mesh && mesh->visible && mesh->transform) {
      visit({static_cast<int>(i),
             mesh->transform->getFinal().transform_point(door.center), 0.f,
             revision});
    }
  }
}

bool activateDoor(SceneData &scene, const InteractionTarget &target) {
  if (target.index < 0 || target.revision != door_revision ||
      door_revision != Game::authoredInteractionRevision() ||
      static_cast<size_t>(target.index) >= doors.size()) {
    return false;
  }
  auto &door = doors[static_cast<size_t>(target.index)];
  const auto *mesh = scene.getFlatNodeMesh(door.object);
  auto transform = door.transform.lock();
  if (!mesh || !mesh->visible || !transform || mesh->transform != transform) {
    return false;
  }
  if (door.locked) {
    bool unlocked_by_key = false;
    if (!door.key_resource.empty()) {
      const auto held = components().readValue("player", door.key_resource);
      if (held && *held >= static_cast<double>(door.key_amount)) {
        if (door.consume_key) {
          std::vector<Event> emitted;
          std::string err;
          if (!components().resourceConsume("player", door.key_resource,
                                            door.key_amount, emitted, err)) {
            postDoorEvent("door.locked", door, target.position, 0.f,
                          door.key_resource);
            return false;
          }
          for (auto &ev : emitted) {
            postEvent(std::move(ev));
          }
        }
        door.locked = false;
        unlocked_by_key = true;
        postDoorEvent("door.unlocked", door, target.position, 1.f,
                      door.key_resource);
      }
    }
    if (!unlocked_by_key) {
      postDoorEvent("door.locked", door, target.position, 0.f,
                    door.key_resource);
      return false;
    }
  }
  if (!applyDoorPose(door, !door.open)) {
    return false;
  }
  if (session().configured() || !rulesV2().empty()) {
    postDoorEvent("interaction.door", door, target.position,
                  door.open ? 1.f : 0.f);
  }
  return true;
}

bool setDoorState(SceneData &scene, const std::string &object, bool open,
                  std::string &error) {
  DoorTarget *door = findDoorTarget(scene, object);
  if (!door) {
    error = "door_not_found: " + object;
    return false;
  }
  const auto *mesh = scene.getFlatNodeMesh(door->object);
  auto transform = door->transform.lock();
  if (!mesh || !transform || mesh->transform != transform) {
    error = "door_transform_missing: " + object;
    return false;
  }
  if (!applyDoorPose(*door, open)) {
    error = "door_transform_missing: " + object;
    return false;
  }
  const Vec3 pos = transform->getFinal().transform_point(door->center);
  postDoorEvent("interaction.door", *door, pos, door->open ? 1.f : 0.f);
  return true;
}

bool toggleDoorState(SceneData &scene, const std::string &object,
                     std::string &error) {
  DoorTarget *door = findDoorTarget(scene, object);
  if (!door) {
    error = "door_not_found: " + object;
    return false;
  }
  return setDoorState(scene, object, !door->open, error);
}

bool setDoorLocked(SceneData &scene, const std::string &object, bool locked,
                   std::string &error) {
  DoorTarget *door = findDoorTarget(scene, object);
  if (!door) {
    error = "door_not_found: " + object;
    return false;
  }
  if (door->locked == locked) {
    return true;
  }
  door->locked = locked;
  auto transform = door->transform.lock();
  const Vec3 pos = transform
                       ? transform->getFinal().transform_point(door->center)
                       : door->center;
  postDoorEvent(locked ? "door.locked" : "door.unlocked", *door, pos,
                locked ? 0.f : 1.f, door->key_resource);
  return true;
}
} // namespace detail

nlohmann::json doorStatusJson() {
  nlohmann::json rows = nlohmann::json::array();
  for (const auto &door : doors) {
    nlohmann::json row = {{"object", door.object},
                          {"open", door.open},
                          {"open_progress", door.open_progress},
                          {"open_duration_s", door.open_duration_s},
                          {"locked", door.locked}};
    if (!door.key_resource.empty()) {
      row["key_resource"] = door.key_resource;
      row["key_amount"] = door.key_amount;
      row["consume_key"] = door.consume_key;
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

void drawPlayerInteractionHint(const Camera &camera) {
  const auto &target = AppRuntime::characterController().interactionTarget();
  if (!target || !ImGui::GetCurrentContext()) {
    return;
  }
  const Vec3 relative = target.position - camera.lookfrom;
  const float depth = -Vec3::dot(relative, camera.w);
  if (depth <= .01f) {
    return;
  }
  const float half_height = camera.orthographic
                                ? camera.ortho_height * .5f
                                : depth * std::tan(camera.vfov * .00872664626f);
  const float x =
      Vec3::dot(relative, camera.u) / (half_height * camera.aspect_ratio);
  const float y = Vec3::dot(relative, camera.v) / half_height;
  if (std::abs(x) >= 1.f || std::abs(y) >= 1.f) {
    return;
  }
  const auto size = ImGui::GetIO().DisplaySize;
  const ImVec2 center(size.x * (.5f + .5f * x), size.y * (.5f - .5f * y));
  auto *draw = ImGui::GetForegroundDrawList();
  draw->AddCircle(center, 11.f, IM_COL32(30, 38, 44, 185), 24, 3.f);
  draw->AddCircle(center, 10.f, IM_COL32(255, 240, 166, 255), 24, 2.f);
}

#ifndef RT_PLAYER
void beginStudioPlaytestFrame(bool can_step) {
  auto &state = playtest();
  state.stepping_frame =
      can_step && state.active && state.paused && state.step_pending;
}

bool consumeStudioPlaytestStep() {
  auto &state = playtest();
  if (!state.stepping_frame) {
    return false;
  }
  state.stepping_frame = false;
  state.step_pending = false;
  ++state.steps_completed;
  return true;
}

void releaseStudioPlaytestInput(bool clear_virtual) {
  releaseStudioMouse();
  auto &controller = AppRuntime::characterController();
  controller.clearInput();
  controller.setSuspended(true);
  if (clear_virtual) {
    controller.clearVirtualInput();
  }
}

bool prepareStudioPlayer(SceneData &scene, const std::string &project_path,
                         std::string &error) {
  try {
    loadPlayerController(project_path);
    const auto &config = AppRuntime::characterController().config();
    if (!config.enabled) {
      return true;
    }
    if (!scene.camera) {
      error = "Playtest requires an active camera";
      return false;
    }
    studio_player.camera = scene.camera;
    studio_player.eye = scene.camera->lookfrom;
    studio_player.target = scene.camera->lookat;
    studio_player.up = scene.camera->vup;
    studio_player.vfov = scene.camera->vfov;
    studio_player.fov = scene.camera->fov;
    studio_player.character = config.character;
    studio_player.has_animation =
        rtapi::getAnimPlayback(config.character, 0, studio_player.animation).ok;
    for (const auto &actor : scene.importedModelContexts) {
      if (actor.importName == config.character) {
        studio_player.used_graph = actor.useAnimGraph;
        break;
      }
    }
    studio_player.rest_pose =
        RigAuthoring::isRestPoseView(scene, config.character);
    if (preparePlayerController(scene)) {
      studio_player.animation_replaced = true;
      g_camera_dirty = true;
      return true;
    }
    error = "Playtest character controller setup: missing actor, clips or "
            "collision meshes";
  } catch (const std::exception &exception) {
    error = exception.what();
  }
  stopStudioPlayer(scene);
  return false;
}

void stopStudioPlayer(SceneData &scene) {
  CameraSpot::reset();
  releaseStudioMouse();
  releasePhysicsEventTap();
  g_gpu_refit_pending |= resetDoors();
  AppRuntime::characterController().configure({});
  if (auto camera = studio_player.camera.lock()) {
    camera->lookfrom = studio_player.eye;
    camera->lookat = studio_player.target;
    camera->vup = studio_player.up;
    camera->vfov = studio_player.vfov;
    camera->fov = studio_player.fov;
    camera->update_camera_vectors();
    camera->markDirty();
    g_camera_dirty = true;
    g_gpu_refit_pending = true;
  }
  if (studio_player.animation_replaced && !studio_player.character.empty()) {
    if (studio_player.has_animation &&
        (studio_player.animation.playing || studio_player.animation.paused) &&
        !studio_player.animation.clip.empty()) {
      (void)rtapi::playAnimClip(studio_player.character,
                                studio_player.animation.clip, 0.f);
      (void)rtapi::setAnimTime(studio_player.character,
                               studio_player.animation.time);
    } else {
      (void)rtapi::stopAnimation(studio_player.character, 0.f);
    }
    for (auto &actor : scene.importedModelContexts) {
      if (actor.importName == studio_player.character) {
        actor.useAnimGraph = studio_player.used_graph;
        if (actor.animator && studio_player.has_animation) {
          actor.animator->setPaused(studio_player.animation.paused);
        }
        break;
      }
    }
    if (studio_player.rest_pose) {
      std::string ignored;
      (void)RigAuthoring::setPoseView(scene, studio_player.character, "rest",
                                      ignored);
    }
  }
  for (const auto &hooks : registry().hooks()) {
    if (hooks.cancel_input) {
      hooks.cancel_input();
    }
  }
  studio_player = {};
}

bool routeStudioPlaytestInput(const SDL_Event &event, bool blocked) {
  auto &controller = AppRuntime::characterController();
  if (!playtestActive()) {
    return false;
  }
  const bool was_modal = hudCanvas().menuBlocksGameplay();
  if (hudCanvas().routeMenuInput(event,
                                 blocked && !studio_player.relative_mouse)) {
    if (!was_modal && hudCanvas().menuBlocksGameplay()) {
      releaseInputMapActions();
      for (const auto &hooks : registry().hooks()) {
        if (registry().isModuleEnabled(hooks.module) && hooks.cancel_input) {
          hooks.cancel_input();
        }
      }
    }
    return true;
  }
  if (hudCanvas().menuBlocksGameplay()) {
    return false;
  }
  if (routeMappedInput(event,
                       blocked || playtest().paused || playtest().ejected)) {
    return true;
  }
  if (!controller.ready()) {
    if (event.type == SDL_WINDOWEVENT &&
        event.window.event == SDL_WINDOWEVENT_FOCUS_LOST) {
      for (const auto &hooks : registry().hooks()) {
        if (hooks.cancel_input) {
          hooks.cancel_input();
        }
      }
      return false;
    }
    if (event.type == SDL_KEYDOWN && event.key.keysym.sym == SDLK_ESCAPE &&
        !blocked) {
      nlohmann::json output;
      return rtapi::gamePlaytest("stop", output).ok;
    }
    if (playtest().paused || playtest().ejected || gameplayFrozen()) {
      return false;
    }
    PlayerInputContext ctx;
    ctx.window = SDL_GetMouseFocus();
    if (!ctx.window) {
      if (event.type == SDL_MOUSEBUTTONDOWN ||
          event.type == SDL_MOUSEBUTTONUP) {
        ctx.window = SDL_GetWindowFromID(event.button.windowID);
      } else if (event.type == SDL_MOUSEMOTION) {
        ctx.window = SDL_GetWindowFromID(event.motion.windowID);
      } else if (event.type == SDL_MOUSEWHEEL) {
        ctx.window = SDL_GetWindowFromID(event.wheel.windowID);
      } else if (event.type == SDL_KEYDOWN || event.type == SDL_KEYUP) {
        ctx.window = SDL_GetWindowFromID(event.key.windowID);
      }
    }
    ctx.overlay_open = false;
    ctx.scene_loading = false;
    ctx.ui_captures_mouse = blocked;
    ctx.actor_interacts = false;
    ctx.window_focused = true;
    for (const auto &hooks : registry().hooks()) {
      if (!registry().isModuleEnabled(hooks.module)) {
        continue;
      }
      if (hooks.route_input && hooks.route_input(event, ctx)) {
        return true;
      }
    }
    return false;
  }
  if (event.type == SDL_WINDOWEVENT &&
      event.window.event == SDL_WINDOWEVENT_FOCUS_LOST) {
    controller.clearInput();
    releaseStudioMouse();
    return false;
  }
  if (event.type == SDL_KEYDOWN && event.key.keysym.sym == SDLK_ESCAPE &&
      (!blocked || studio_player.relative_mouse)) {
    nlohmann::json output;
    return rtapi::gamePlaytest("stop", output).ok;
  }
  if (playtest().paused || playtest().ejected || gameplayFrozen()) {
    return false;
  }
  if ((event.type == SDL_KEYDOWN || event.type == SDL_KEYUP) &&
      (event.key.keysym.mod & (KMOD_CTRL | KMOD_ALT | KMOD_GUI))) {
    controller.clearInput();
    return false;
  }
  if (!blocked || studio_player.relative_mouse) {
    if (controller.handleEvent(event, false)) {
      return true;
    }
    if (event.type == SDL_MOUSEBUTTONDOWN || event.type == SDL_MOUSEBUTTONUP ||
        event.type == SDL_MOUSEMOTION || event.type == SDL_MOUSEWHEEL) {
      return true;
    }
  } else if (event.type == SDL_KEYUP || event.type == SDL_MOUSEBUTTONUP) {
    controller.clearInput();
  }
  return false;
}

bool tickStudioPlayer(SceneData &scene, float dt, bool blocked) {
  auto &controller = AppRuntime::characterController();
  if (!playtestActive()) {
    releaseStudioMouse();
    return false;
  }
  if (hudCanvas().menuBlocksGameplay()) {
    releaseStudioMouse();
    controller.setSuspended(true);
    return false;
  }
  if (!controller.ready()) {
    releaseStudioMouse();
    const auto &state = playtest();
    if ((state.paused && !state.stepping_frame) || gameplayFrozen()) {
      return false;
    }
    const float step = state.stepping_frame
                           ? kStudioPlaytestStepSeconds
                           : std::clamp(dt, 0.0f, 0.25f);
    studio_player.elapsed += step;
    if (state.ejected) {
      return true;
    }
    PlayerInputContext ctx;
    ctx.window = SDL_GetMouseFocus();
    ctx.overlay_open = false;
    ctx.scene_loading = false;
    ctx.ui_captures_mouse = blocked;
    ctx.actor_interacts = false;
    ctx.window_focused = !blocked;
    for (const auto &hooks : registry().hooks()) {
      if (!registry().isModuleEnabled(hooks.module)) {
        continue;
      }
      if (hooks.flush_input) {
        (void)hooks.flush_input(ctx);
      }
    }
    return true;
  }
  const auto &state = playtest();
  // game_state pause also suspends the controller and releases the mouse; the
  // elapsed clock (character animation time) stops with it.
  if (state.ejected || (state.paused && !state.stepping_frame) ||
      gameplayFrozen()) {
    releaseStudioMouse();
    controller.setSuspended(true);
    return false;
  }
  if (state.stepping_frame) {
    releaseStudioMouse();
    controller.setSuspended(false);
    studio_player.elapsed += kStudioPlaytestStepSeconds;
    const auto changed =
        tickPlayerController(scene, kStudioPlaytestStepSeconds);
    g_camera_dirty |= changed.camera;
    g_gpu_refit_pending |= changed.actor;
    return changed.camera || changed.actor;
  }
  if (blocked && !controller.hasVirtualInput()) {
    releaseStudioMouse();
    controller.setSuspended(true);
    return false;
  }
  controller.setSuspended(false);
  if (blocked) {
    releaseStudioMouse();
  } else if (controller.wantsRelativeMouse() && !studio_player.relative_mouse) {
    studio_player.relative_mouse = SDL_SetRelativeMouseMode(SDL_TRUE) == 0;
  }
  studio_player.elapsed += std::clamp(dt, 0.0f, 0.25f);
  const auto changed = tickPlayerController(scene, dt);
  g_camera_dirty |= changed.camera;
  g_gpu_refit_pending |= changed.actor;
  return true;
}

bool studioPlayerOwnsCamera() {
  return playtestActive() && !playtest().ejected &&
         AppRuntime::characterController().ready();
}

bool studioPlayerOwnsInteraction() {
  const auto &controller = AppRuntime::characterController();
  return studioPlayerOwnsCamera() && controller.config().reach_distance > 0.0f;
}

float studioPlayerAnimationTime(float timeline_time) {
  if (!playtestActive()) {
    return timeline_time;
  }
  if (!studio_player.animation_started) {
    studio_player.animation_origin = timeline_time - studio_player.elapsed;
    studio_player.animation_started = true;
  }
  return studio_player.animation_origin + studio_player.elapsed;
}
#endif

const nlohmann::json &authoredSession() { return authored_session; }

bool setAuthoredSession(SceneData &scene, const nlohmann::json &config,
                        std::string &error) {
  if (config.is_null()) {
    authored_session = nullptr;
    return true;
  }
  if (!config.is_object() || (config.contains("start_on_play") &&
                              !config["start_on_play"].is_boolean())) {
    error = "game_session requires an object and a boolean start_on_play";
    return false;
  }
  auto runtime_config = config;
  const bool start_on_play = runtime_config.value("start_on_play", true);
  runtime_config.erase("start_on_play");
  Session candidate;
  nlohmann::json snapshot;
  std::vector<std::string> targets;
  if (!candidate.command("configure", runtime_config, snapshot, error) ||
      !collectContactTargets(scene, runtime_config, targets, error)) {
    return false;
  }
  authored_session = std::move(snapshot["config"]);
  authored_session["start_on_play"] = start_on_play;
  return true;
}

bool startAuthoredSession(SceneData &scene, std::string &error) {
  if (authored_session_active || authored_session.is_null()) {
    return true;
  }
  auto runtime_config = authored_session;
  const bool start = runtime_config.value("start_on_play", true);
  runtime_config.erase("start_on_play");
  Session candidate;
  nlohmann::json output;
  std::vector<std::string> targets;
  if (!candidate.command("configure", runtime_config, output, error) ||
      !collectContactTargets(scene, runtime_config, targets, error) ||
      (start &&
       !candidate.command("start", nlohmann::json::object(), output, error))) {
    return false;
  }
  previous_session.emplace(
      PreviousSession{std::move(session()), metric_sample_time, metrics,
                      contact_time, std::move(contact_targets)});
  session() = std::move(candidate);
  contact_targets = std::move(targets);
  metric_sample_time = contact_time = 0.0;
  metrics.clear();
  std::vector<Event> discarded;
  drainEvents(discarded);
  authored_session_active = true;
  return true;
}

void endAuthoredSession() {
  if (!authored_session_active) {
    return;
  }
  session() = std::move(previous_session->session);
  metric_sample_time = previous_session->metric_sample_time;
  metrics = std::move(previous_session->metrics);
  contact_time = previous_session->contact_time;
  contact_targets = std::move(previous_session->targets);
  previous_session.reset();
  authored_session_active = false;
  std::vector<Event> discarded;
  drainEvents(discarded);
}

bool runtimeCommand(SceneData &scene, const std::string &operation,
                    const nlohmann::json &config, nlohmann::json &output,
                    std::string &error) {
  std::vector<std::string> targets;
  if (operation == "configure" &&
      !collectContactTargets(scene, config, targets, error)) {
    return false;
  }
  if (!session().command(operation, config, output, error)) {
    return false;
  }
  if (operation == "status") {
    output["breathing"] = breathing.status();
  }
  if (operation == "configure") {
    contact_targets = std::move(targets);
    metric_sample_time = contact_time = 0.0;
    metrics.clear();
    std::vector<Event> discarded;
    drainEvents(discarded);
  }
  return true;
}

double runtimeClockSeconds() { return runtime_clock_s; }

void tickRuntime(SceneData &scene, double dt) {
  Input::bodyPoses().tick(dt);
  Input::tickExternalBodyRigs(scene);
  if (!std::isfinite(dt) || dt < 0) {
    return;
  }
  const double clamped_dt = (std::min)(dt, 0.25);
  // game_state pause (G2): a frozen frame keeps the HUD and the rule event queue
  // alive (rules still react to game_state.* events) but stops the game clock,
  // timers, NPCs, physics events and scripts. gameStateTick itself runs on wall
  // dt and also performs a queued soft restart.
  gameStateTick(scene, clamped_dt);
  const bool frozen = gameplayFrozen();
  if (!frozen) {
    runtime_clock_s += clamped_dt;
    setInputMapClock(runtime_clock_s);
  }

  // One trace record per game frame, whichever early return leaves below.
  // Studio Playtest and the Player both step the game here (the shared
  // simulation clock), so the trace is identical in both hosts.
  struct TraceFrameScope {
    double dt;
    ~TraceFrameScope() {
      if (!Game::trace().active()) {
        return;
      }
      const auto &tpc = AppRuntime::characterController();
      const Vec3 *feet = tpc.ready() ? &tpc.position() : nullptr;
      const bool virtual_active = tpc.ready() && tpc.hasVirtualInput();
      Game::trace().endFrame(runtime_clock_s, dt, feet, virtual_active);
    }
  } trace_scope{clamped_dt};

  const auto &controller = AppRuntime::characterController();
  const Vec3 *player_feet =
      controller.ready() ? &controller.position() : nullptr;
  if (door_revision != Game::authoredInteractionRevision()) {
    updateDoors(scene, Game::authoredInteractionRevision());
  }
  std::vector<Event> v2_emitted;
  if (!frozen) {
    tickDoors(static_cast<float>(clamped_dt));
    blackboard().tickTimers(clamped_dt, runtime_clock_s, v2_emitted);
    components().tick(scene, clamped_dt, runtime_clock_s, player_feet,
                      v2_emitted);
    simBridge().tick(scene, clamped_dt, runtime_clock_s, player_feet,
                     v2_emitted);
    breathing.tick(scene.camera.get(), player_feet, clamped_dt, runtime_clock_s, v2_emitted);
    pumpPhysicsEvents(scene, runtime_clock_s, v2_emitted);
    script().tick(clamped_dt, runtime_clock_s, v2_emitted);
  }
  hudCanvas().tick(clamped_dt);
  if (!hudCanvas().menuBlocksGameplay()) {
    hudBriefing().tick(scene, clamped_dt);
  }
  for (auto &ev : v2_emitted) {
    postEvent(std::move(ev));
  }

  const bool has_session = session().configured();
  const bool has_v2 = !rulesV2().empty() || !components().empty() ||
                      blackboard().hasActiveTimers() ||
                      script().hasActiveScript();
  if (!has_session && !has_v2) {
    return;
  }

  // A frozen game neither samples metrics nor runs the kiosk session; only the
  // plain event -> rule dispatch below stays alive.
  const bool use_session = has_session && !frozen;
  if (!frozen) {
    metric_sample_time += clamped_dt;
    contact_time += clamped_dt;
  }
  if (!frozen && metric_sample_time >= 0.5) {
    metric_sample_time = 0.0;
    const MetricSink sink = [](std::string_view metric, double value) {
      metrics[std::string(metric)] = value;
      std::string ignored;
      (void)blackboard().set("scene", metric, value, ignored);
    };
    if (blackboard().get("scene", "environment.daylight")) {
        const Vec3 position = player_feet ? *player_feet :
            (scene.camera ? scene.camera->lookfrom : Vec3(0.0f, 0.0f, 0.0f));
        sink("environment.daylight", atmosphere::outdoorDaylight(position.x, position.z));
    }
    for (const auto &hooks : registry().hooks()) {
      if (!registry().isModuleEnabled(hooks.module)) {
        continue;
      }
      if (hooks.sample_metrics) {
        hooks.sample_metrics(scene, sink);
      }
    }
  }

  std::vector<RuleAction> actions;
  if (use_session) {
    const auto people = Input::bodyPoses().persons();
    if (contact_time >= 0.1) {
      contact_time = 0.0;
      sampleContacts(scene, people);
    }
    session().tick(dt, people, metrics, actions, player_feet);
  } else {
    std::vector<Event> events;
    drainEvents(events);
    for (auto &event : events) {
      PhysicalAnimation::observe(event);
      if (event.time_s <= 0.0) {
        event.time_s = runtime_clock_s;
      }
      observeNpcSoundEvent(event);
      observeNpcTacticsEvent(event);
      for (const auto &hooks : registry().hooks()) {
        if (!registry().isModuleEnabled(hooks.module)) {
          continue;
        }
        if (hooks.on_event) {
          hooks.on_event(event, actions);
        }
      }
    }
  }

  if (!frozen) {
    rulesV2().tickDelayed(runtime_clock_s, actions);
  }

  for (const auto &action : actions) {
    std::string error;
    const bool ok = execute(scene, action, error);
    if (!ok && trace().active()) {
      trace().recordRejected(
          "", "action_failed:" + action.action.value("type", std::string("?")) +
                  ":" + (error.empty() ? std::string("game_action_failed") : error));
    }
    if (use_session) {
      session().actionResult(ok, error.empty() && !ok ? "game_action_failed"
                                                      : error);
    } else if (!ok) {
      SCENE_LOG_WARN(
          "[GameRulesV2] action failed: " +
          (error.empty() ? std::string("game_action_failed") : error));
    }
  }
}

bool postExternalEvent(const nlohmann::json &value, std::string &error) {
  try {
    if (!value.is_object() || !value.contains("type") ||
        !value["type"].is_string() ||
        !registry().hasEventType(
            value["type"].get_ref<const std::string &>())) {
      error = "invalid_game_event_type";
      return false;
    }
    Event event;
    event.type = value["type"].get<std::string>();
    event.target = value.value("target", "");
    if (value.contains("other")) {
        if (!value["other"].is_string() ||
            value["other"].get_ref<const std::string&>().size() > 128) {
            error = "invalid_game_event_other";
            return false;
        }
        event.other = value["other"].get<std::string>();
    }
    if (event.target.size() > 128 ||
        (value.contains("person") &&
         (!value["person"].is_number_integer() ||
          value["person"].get<double>() < -1 ||
          value["person"].get<double>() > 2147483647.0))) {
      error = "invalid_game_event_target_or_person";
      return false;
    }
    event.person = value.value("person", -1);
    // Stamp with the game clock (see the contact event above): a body-pose
    // timestamp parked delay_ms actions forever after a long frame.
    event.time_s = runtime_clock_s;
    if (value.contains("value")) {
      if (!value["value"].is_number() ||
          !std::isfinite(value["value"].get<double>()) ||
          std::abs(value["value"].get<double>()) > 1e9) {
        error = "invalid_game_event_value";
        return false;
      }
      event.value = value["value"].get<float>();
    }
    for (const char *key : {"position", "normal"}) {
      if (!value.contains(key)) {
        continue;
      }
      if (!value[key].is_array() || value[key].size() != 3) {
        error = "invalid_game_event_vec3";
        return false;
      }
      for (int axis = 0; axis < 3; ++axis) {
        if (!value[key][axis].is_number() ||
            !std::isfinite(value[key][axis].get<double>()) ||
            std::abs(value[key][axis].get<double>()) > 10000) {
          error = "invalid_game_event_vec3";
          return false;
        }
        (std::string(key) == "position" ? event.position : event.normal)[axis] =
            value[key][axis].get<float>();
      }
    }
    postEvent(event);
    return true;
  } catch (const std::exception &) {
    error = "invalid_game_event";
    return false;
  }
}
} // namespace Game
