#pragma once

// Player input recording and replay for automated QA (module "game.input_record").
//
// Engine-generic: the recorder knows no game names. It captures, at the one point where the
// character controller has resolved a tick's input (real keyboard/mouse/pad OR virtual input),
// a compact frame, and can feed those frames back through the same virtual-input channel that
// game.input_inject uses (replace semantics, one frame per controller tick).
//
// Events: input_record.started, input_record.stopped, input_replay.finished (value = max
// position error in metres).
// Scripting: rtapi::gameInputRecordCommand (IPC game.input_record).

#include "json.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace AppRuntime {
class PlayerCharacterController;
}

namespace Game {

class ModuleRegistry;

// Registers module "game.input_record" (events, lifecycle hooks). Called from registry().
void registerInputRecorderGameModule(ModuleRegistry &registry);

// ---- controller hooks (called from PlayerCharacterController::tick and its request*()) ----

// What the controller resolved for one tick, handed to inputRecorderResolved().
struct ResolvedInput {
    float dt = 0.0f;
    float move_x = 0.0f;
    float move_z = 0.0f;
    // Bit i = PlayerInputAction index i, for HELD actions (sprint, crouch, aim, fire).
    std::uint32_t held_mask = 0;
    float lean = 0.0f;
};

// True while a recording or a replay is running (cheap atomic read).
bool inputRecorderActive();
// True while a replay owns the input: real input events are ignored.
bool inputReplayActive();
// Start of a controller tick (before the virtual sample is taken). During a replay this pushes
// the next recorded frame into the controller's virtual-input queue and returns the dt the
// controller must use (the recorded dt when use_recorded_dt); otherwise returns dt unchanged.
float inputRecorderBeginTick(AppRuntime::PlayerCharacterController &controller, float dt);
// Resolved input of this tick: recorded when recording, checked against the recording when
// replaying.
void inputRecorderResolved(const AppRuntime::PlayerCharacterController &controller,
                           const ResolvedInput &input);
// Look delta (radians, pre-scale) passed to the controller's look().
void inputRecorderNoteLook(float dx, float dy);
// One-shot press of a PlayerInputAction (jump, interact, fire, reload).
void inputRecorderNotePress(int action_index);

// ---- API (rtapi::gameInputRecordCommand) ----

struct InputRecordStartOptions {
    std::string scene;                 // recorded in the file header
    std::vector<std::string> watch;    // "scope:name" Blackboard values added to checkpoints
    int checkpoint_every = 30;         // ticks; 0 = no periodic checkpoints
    std::uint64_t max_ticks = 0;       // 0 = unbounded; recording stops itself at the limit
};

struct InputReplayOptions {
    double position_tolerance_m = 0.05;
    double angle_tolerance_rad = 0.02;
    bool use_recorded_dt = true;       // feed the recorded dt to the controller tick
    bool align_start = false;          // teleport the player to the first recorded position
};

bool inputRecordStart(const InputRecordStartOptions &options, std::string &error);
bool inputRecordStop(nlohmann::json &output, std::string &error);
nlohmann::json inputRecordStatus();
bool inputRecordSave(const std::string &path, nlohmann::json &output, std::string &error);
bool inputRecordLoad(const std::string &path, nlohmann::json &output, std::string &error);
bool inputReplayStart(const InputReplayOptions &options, nlohmann::json &output,
                      std::string &error);
bool inputReplayStop(nlohmann::json &output, std::string &error);
nlohmann::json inputReplayStatus();

// Strict validation + parse of a recording document (no throwing json accessors).
// Exposed for tests of the file format; fills nothing on failure.
bool inputRecordingValidate(const nlohmann::json &document, std::string &error);

} // namespace Game
