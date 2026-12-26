#pragma once
// Game flow services shared by Studio and Player. Game-agnostic: nothing here
// knows a concrete game's events, actions or variables.
//
//  1. PlaytestTrace  - per-frame record of what the game loop did (player
//     position, events consumed, Rules v2 rules that fired). Recorded from the
//     frame loop (Game::tickRuntime); IPC only reads it. An IPC handler that
//     stepped frames itself would race the frame loop, which is why the trace
//     is collected where the frames really happen.
//  2. Scene load queue - requestSceneLoad() only RECORDS a request; the host
//     loop consumes it on a later frame (never while a rule is executing,
//     which would destroy the scene the rule is running on).
//  3. Progress saves - game save files separate from the project file. They
//     carry the Blackboard "persistent" scope plus the scene path.

#include "json.hpp"

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

class Vec3;

namespace Game {

struct Event;

struct TraceFrame {
    std::uint64_t seq = 0;
    double time_s = 0.0;
    double dt = 0.0;
    bool has_player = false;
    float player_pos[3] = {0, 0, 0};
    float player_vel[3] = {0, 0, 0};
    bool virtual_input_active = false;
    std::vector<nlohmann::json> events;
    std::vector<std::string> rules;
    // Rules whose event condition matched but did not run (and failed actions):
    // {rule, reason}. Reasons: cooldown, once_used, disabled, state_mismatch:<s>,
    // condition_failed:<path>, action_failed:<type>:<error>.
    std::vector<nlohmann::json> rejected;
    std::vector<std::string> notes;
};

class PlaytestTrace {
public:
    bool start(int max_frames, std::string &error);
    void stop();
    bool active() const { return active_flag(); }
    nlohmann::json status() const;
    // Records with seq >= since (at most `limit`); cursor = next seq to ask for.
    nlohmann::json read(std::uint64_t since, int limit) const;

    // Frame-loop side. recordEvent/recordRule/recordNote attach to the frame
    // that ends next (so events posted between frames land on the next one).
    void recordEvent(const Event &event);
    void recordRule(const std::string &rule_id);
    void recordNote(const std::string &note);
    void recordRejected(const std::string &rule_id, const std::string &reason);
    void endFrame(double time_s, double dt, const Vec3 *player_feet, bool virtual_input_active);

private:
    bool active_flag() const;
    mutable std::mutex mutex_;
    bool active_ = false;
    std::size_t max_frames_ = 600;
    std::uint64_t next_seq_ = 0;
    std::uint64_t dropped_total_ = 0;
    TraceFrame pending_;
    std::deque<TraceFrame> frames_;
    bool have_last_pos_ = false;
    float last_pos_[3] = {0, 0, 0};
};

PlaytestTrace &trace();

// ---- scene load queue -----------------------------------------------------

struct SceneLoadRequest {
    std::string path;       // absolute, verified to exist
    nlohmann::json spawn;   // null, or [x,y,z] world position for the player
    nlohmann::json progress; // null, or validated persistent values to restore on success
    bool replace_progress = false;
    nlohmann::json world; // the living world of a save slot; null = keep the project's
};

// Validates and records a request. Relative paths resolve against the folder
// of the current project. A missing file is an error (never a silent no-op).
// Studio never loads: the request surfaces as a `scene.load_requested` event,
// a HUD toast and a trace note, and `output.deferred_in_studio` is true.
bool requestSceneLoad(const std::string &path, const nlohmann::json &spawn,
                      nlohmann::json &output, std::string &error);
// Host loop: pops the pending request (Player only produces them).
std::optional<SceneLoadRequest> takeSceneLoadRequest();
bool sceneLoadPending();
// Called by the host when it starts a queued load: the persistent Blackboard
// scope must survive, so authored variable defaults stop overwriting it.
void noteSceneLoadStarted(const SceneLoadRequest &request);
void finishSceneLoad(const SceneLoadRequest &request, bool loaded);
// GameDesign: drop authored persistent defaults that already hold a live value.
void filterAuthoredPersistentForLoad(nlohmann::json &variables);
// Called after the authored variables of the new scene were applied.
void noteAuthoredVariablesApplied();
void noteSceneDesignApplied();
// Controller setup: spawn override carried by the last queued load (one shot).
bool takeSpawnOverride(float out_position[3]);

// ---- progress saves ---------------------------------------------------------

bool validSlotName(const std::string &slot);
bool saveProgress(const std::string &slot, nlohmann::json &output, std::string &error);
bool loadProgress(const std::string &slot, nlohmann::json &output, std::string &error);
bool listProgress(nlohmann::json &output, std::string &error);
bool deleteProgress(const std::string &slot, nlohmann::json &output, std::string &error);

} // namespace Game
