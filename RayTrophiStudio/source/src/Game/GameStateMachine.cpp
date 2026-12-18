// Game state machine (module "game.state"). See Game/GameStateMachine.h.

#include "Game/GameStateMachine.h"

#include "Api/RtApiProject.h"
#include "Core/PlayerCharacterController.h"
#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameEvents.h"
#include "Game/GameFlow.h"
#include "Game/GameModule.h"
#include "Game/GameRuntime.h"
#include "Game/HudBriefing.h"
#include "Game/HudCanvas.h"
#include "Game/InputMap.h"
#include "Game/PlaytestSnapshot.h"
#include "Vec3.h"
#include "globals.h"
#include "scene_data.h"

#include <SDL.h>

#include <algorithm>
#include <cmath>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace Game {

// Defined in GameRuntime.cpp.
double runtimeClockSeconds();

namespace {

constexpr const char *kModule = "game.state";
constexpr std::size_t kMaxStates = 32;
constexpr const char *kPaused = "paused";

// The Player never sets playtest().active: it is always a live game. Studio is live only
// during a playtest.
bool liveSession() {
#ifdef RT_PLAYER
    return true;
#else
    return playtestActive();
#endif
}

struct Config {
    bool configured = false;
    std::string initial = "playing";
    std::vector<std::string> states{"title", "playing", "paused", "won", "lost"};
    bool pause_freezes_simulation = true;
    std::string restart = "reload_scene";
    std::vector<std::string> allow_pause_in{"playing"};
    std::vector<std::string> freeze_in{"paused"};
    bool pause_on_escape = true;
#ifdef RT_PLAYER
    std::string on_player_death = "lost_menu";
#else
    std::string on_player_death = "custom";
#endif
    float death_delay_s = 1.2f;
};

struct Runtime {
    bool started = false; // initial state announced for this session
    std::string current;
    std::string previous;
    std::string resume_state;
    std::string lose_reason;
    std::string last_restart_kind;
    double time_in_state = 0.0;
    std::uint64_t transitions = 0;
    bool soft_reset_pending = false;
    bool checkpoint_reset_pending = false;
    bool stopped_freeze = false;
    bool runtime_paused = false;
    bool runtime_stopped = false;
    bool was_player_dead = false;
    bool death_handled = false;
    double death_timer_s = 0.0;
};

struct State {
    Config config;
    nlohmann::json authored = nlohmann::json::object();
    Runtime runtime;
};

State &state() {
    static State value;
    return value;
}

bool contains(const std::vector<std::string> &list, const std::string &name) {
    return std::find(list.begin(), list.end(), name) != list.end();
}

bool validStateName(const std::string &name) {
    if (name.empty() || name.size() > 48) {
        return false;
    }
    for (const char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

// Strict string-array reader: every element a valid state name, no duplicates.
bool readNameList(const nlohmann::json &value, const char *field, std::vector<std::string> &out,
                  std::string &error) {
    if (!value.is_array() || value.size() > kMaxStates) {
        error = std::string("game_state_") + field + "_must_be_array_of_at_most_32_names";
        return false;
    }
    std::vector<std::string> list;
    for (const auto &item : value) {
        if (!item.is_string() || !validStateName(item.get_ref<const std::string &>())) {
            error = std::string("game_state_") + field + "_invalid_name";
            return false;
        }
        const std::string &name = item.get_ref<const std::string &>();
        if (contains(list, name)) {
            error = std::string("game_state_") + field + "_duplicate: " + name;
            return false;
        }
        list.push_back(name);
    }
    out = std::move(list);
    return true;
}

bool parseConfig(const nlohmann::json &section, Config &out, std::string &error) {
    out = Config{};
    if (section.is_null()) {
        return true;
    }
    if (!section.is_object()) {
        error = "game_state_must_be_object";
        return false;
    }
    for (auto it = section.begin(); it != section.end(); ++it) {
        const std::string &key = it.key();
        if (key != "initial" && key != "states" && key != "pause_freezes_simulation" &&
            key != "restart" && key != "allow_pause_in" && key != "freeze_in" &&
            key != "pause_on_escape" && key != "on_player_death" && key != "death_delay_s") {
            error = "game_state_unknown_field: " + key;
            return false;
        }
    }
    Config cfg;
    cfg.configured = true;
    if (const auto it = section.find("states"); it != section.end()) {
        if (!readNameList(*it, "states", cfg.states, error)) {
            return false;
        }
        if (cfg.states.empty()) {
            error = "game_state_states_must_not_be_empty";
            return false;
        }
    }
    if (const auto it = section.find("initial"); it != section.end()) {
        if (!it->is_string() || !validStateName(it->get_ref<const std::string &>())) {
            error = "game_state_initial_invalid_name";
            return false;
        }
        cfg.initial = it->get_ref<const std::string &>();
    } else if (!contains(cfg.states, cfg.initial)) {
        cfg.initial = cfg.states.front();
    }
    if (!contains(cfg.states, cfg.initial)) {
        error = "game_state_initial_not_in_states: " + cfg.initial;
        return false;
    }
    if (const auto it = section.find("pause_freezes_simulation"); it != section.end()) {
        if (!it->is_boolean()) {
            error = "game_state_pause_freezes_simulation_must_be_boolean";
            return false;
        }
        cfg.pause_freezes_simulation = it->get<bool>();
    }
    if (const auto it = section.find("pause_on_escape"); it != section.end()) {
        if (!it->is_boolean()) {
            error = "game_state_pause_on_escape_must_be_boolean";
            return false;
        }
        cfg.pause_on_escape = it->get<bool>();
    }
    if (const auto it = section.find("restart"); it != section.end()) {
        if (!it->is_string() || (it->get_ref<const std::string &>() != "reload_scene" &&
                                 it->get_ref<const std::string &>() != "reset_modules")) {
            error = "game_state_restart_must_be_reload_scene_or_reset_modules";
            return false;
        }
        cfg.restart = it->get_ref<const std::string &>();
    }
    if (const auto it = section.find("on_player_death"); it != section.end()) {
        if (!it->is_string()) {
            error = "game_state_on_player_death_invalid";
            return false;
        }
        const auto &mode = it->get_ref<const std::string &>();
        if (mode != "lost_menu" && mode != "checkpoint_reload" && mode != "restart" &&
            mode != "custom") {
            error = "game_state_on_player_death_must_be_lost_menu_checkpoint_reload_restart_or_custom";
            return false;
        }
        cfg.on_player_death = mode;
    }
    if (const auto it = section.find("death_delay_s"); it != section.end()) {
        if (!it->is_number() || !std::isfinite(it->get<double>()) || it->get<double>() < 0.0 ||
            it->get<double>() > 10.0) {
            error = "game_state_death_delay_s_out_of_range";
            return false;
        }
        cfg.death_delay_s = static_cast<float>(it->get<double>());
    }
    // allow_pause_in / freeze_in default to the state names that exist; explicit lists must
    // only name declared states.
    cfg.allow_pause_in = contains(cfg.states, "playing") ? std::vector<std::string>{"playing"}
                                                         : std::vector<std::string>{};
    cfg.freeze_in = contains(cfg.states, kPaused) ? std::vector<std::string>{kPaused}
                                                  : std::vector<std::string>{};
    if (const auto it = section.find("allow_pause_in"); it != section.end()) {
        if (!readNameList(*it, "allow_pause_in", cfg.allow_pause_in, error)) {
            return false;
        }
    }
    if (const auto it = section.find("freeze_in"); it != section.end()) {
        if (!readNameList(*it, "freeze_in", cfg.freeze_in, error)) {
            return false;
        }
    }
    for (const auto &name : cfg.allow_pause_in) {
        if (!contains(cfg.states, name)) {
            error = "game_state_allow_pause_in_unknown_state: " + name;
            return false;
        }
    }
    for (const auto &name : cfg.freeze_in) {
        if (!contains(cfg.states, name)) {
            error = "game_state_freeze_in_unknown_state: " + name;
            return false;
        }
    }
    out = std::move(cfg);
    return true;
}

nlohmann::json namesJson(const std::vector<std::string> &names) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto &name : names) {
        arr.push_back(name);
    }
    return arr;
}

nlohmann::json serializeConfig(const Config &cfg) {
    if (!cfg.configured) {
        return nlohmann::json::object();
    }
    return {
        {"initial", cfg.initial},
        {"states", namesJson(cfg.states)},
        {"pause_freezes_simulation", cfg.pause_freezes_simulation},
        {"restart", cfg.restart},
        {"allow_pause_in", namesJson(cfg.allow_pause_in)},
        {"freeze_in", namesJson(cfg.freeze_in)},
        {"pause_on_escape", cfg.pause_on_escape},
    };
}

void mirrorBlackboard() {
    const State &s = state();
    if (!s.config.configured) {
        return;
    }
    std::string ignored;
    auto &bb = blackboard();
    (void)bb.set("scene", "game_state.current", s.runtime.current, ignored);
    (void)bb.set("scene", "game_state.previous", s.runtime.previous, ignored);
    (void)bb.set("scene", "game_state.time_in_state", s.runtime.time_in_state, ignored);
    (void)bb.set("scene", "game_state.lose_reason", s.runtime.lose_reason, ignored);
}

void postStateEvent(const char *type, const std::string &target, const std::string &other) {
    Event ev;
    ev.type = type;
    ev.target = target;
    ev.other = other;
    ev.time_s = runtimeClockSeconds();
    postEvent(std::move(ev));
}

// Announces the initial state once per live session (lazy: IPC may act before the first tick).
void ensureStarted() {
    State &s = state();
    if (!s.config.configured || s.runtime.started) {
        return;
    }
    s.runtime.started = true;
    s.runtime.current = s.config.initial;
    s.runtime.previous.clear();
    s.runtime.time_in_state = 0.0;
    ++s.runtime.transitions;
    postStateEvent("game_state.entered", s.runtime.current, std::string{});
    mirrorBlackboard();
}

void transitionTo(const std::string &to) {
    State &s = state();
    Runtime &rt = s.runtime;
    if (to == rt.current) {
        return;
    }
    const std::string from = rt.current;
    if (to == kPaused) {
        rt.resume_state = from; // resume returns to whatever was paused
    }
    postStateEvent("game_state.exited", from, to);
    rt.previous = from;
    rt.current = to;
    rt.time_in_state = 0.0;
    if (to != "lost") {
        rt.lose_reason.clear();
    }
    ++rt.transitions;
    postStateEvent("game_state.entered", to, from);
    mirrorBlackboard();
    if (gameplayFrozen()) {
        // Keys held at the moment of the freeze must not stay "down" through the pause.
        AppRuntime::characterController().clearInput();
        releaseInputMapActions();
    }
}

// Common gate of every mutating operation.
bool beginOperation(std::string &error) {
    State &s = state();
    if (!s.config.configured) {
        error = "game_state_not_configured";
        return false;
    }
    if (!liveSession()) {
        error = "game_state_requires_live_session: start Studio Playtest first";
        return false;
    }
    ensureStarted();
    return true;
}

bool canPauseNow() {
    const State &s = state();
    return contains(s.config.states, kPaused) && s.runtime.current != kPaused &&
           contains(s.config.allow_pause_in, s.runtime.current);
}

bool resumeTarget(std::string &out) {
    const State &s = state();
    if (!s.runtime.resume_state.empty() && contains(s.config.states, s.runtime.resume_state)) {
        out = s.runtime.resume_state;
    } else if (contains(s.config.states, "playing")) {
        out = "playing";
    } else {
        out = s.config.initial;
    }
    return true;
}

void performSoftReset(SceneData &scene) {
    // Undo runtime spawned/despawned entities before restoring the baseline snapshot.
    restoreRuntimeEntities(scene);
    // Keep the baseline snapshot active so repeated Restarts and Full Stops work in both
    // Studio Playtest and the standalone Player without reloading the .rtp from disk.
    if (playtestSnapshot().active()) {
        playtestSnapshot().restore(scene, true);
    }
    for (const auto &hooks : registry().hooks()) {
        if (hooks.module == kModule || !registry().isModuleEnabled(hooks.module)) {
            continue; // this machine already sits in its initial state
        }
        if (hooks.playtest_stop) {
            hooks.playtest_stop(scene);
        }
        if (hooks.playtest_start) {
            hooks.playtest_start(scene);
        }
    }
    auto &controller = AppRuntime::characterController();
    if (controller.ready() && controller.config().has_spawn) {
        (void)controller.teleport(controller.config().spawn);
        (void)controller.setYawPitch(controller.config().spawn_yaw, 0.0f);
    }
    if (auto *player = components().findMutable("player"); player && player->health.enabled) {
        player->health.dead = false;
        if (player->health.current <= 0.0f) {
            player->health.current = player->health.max;
        }
    }
    State &s = state();
    s.runtime.was_player_dead = false;
    s.runtime.death_handled = false;
    s.runtime.death_timer_s = 0.0;
    std::vector<Event> discarded; // stale events of the finished round
    drainEvents(discarded);
    if (s.config.configured) {
        // The snapshot restore overwrote the blackboard mirror.
        mirrorBlackboard();
    }
}

void performCheckpointReset(SceneData &scene) {
    if (!checkpointSnapshot().active()) {
        performSoftReset(scene);
        return;
    }
    restoreRuntimeEntities(scene);
    checkpointSnapshot().restore(scene, true);
    for (const auto &hooks : registry().hooks()) {
        if (hooks.module == kModule || hooks.module == "game.objectives" ||
            !registry().isModuleEnabled(hooks.module)) {
            continue; // preserve active checkpoint and checkpoint snapshot
        }
        if (hooks.playtest_stop) {
            hooks.playtest_stop(scene);
        }
        if (hooks.playtest_start) {
            hooks.playtest_start(scene);
        }
    }
    if (auto *player = components().findMutable("player"); player && player->health.enabled) {
        player->health.dead = false;
        if (player->health.current <= 0.0f) {
            player->health.current = player->health.max;
        }
    }
    State &s = state();
    s.runtime.was_player_dead = false;
    s.runtime.death_handled = false;
    s.runtime.death_timer_s = 0.0;
    std::vector<Event> discarded;
    drainEvents(discarded);
    if (s.config.configured) {
        mirrorBlackboard();
    }
}

std::string actionStateName(const ActionContext &context) {
    return context.command.action["state"].get<std::string>();
}

} // namespace

bool gameplayFrozen() {
    const State &s = state();
    if (s.runtime.runtime_paused || s.runtime.runtime_stopped || hudBriefing().freezesWorld()) {
        return true;
    }
    if (!s.config.configured || !s.config.pause_freezes_simulation || !s.runtime.started ||
        !liveSession()) {
        return false;
    }
    return s.runtime.stopped_freeze || contains(s.config.freeze_in, s.runtime.current);
}

void gameStateTick(SceneData &scene, double dt) {
    State &s = state();
    if (liveSession() && s.runtime.checkpoint_reset_pending) {
        s.runtime.checkpoint_reset_pending = false;
        performCheckpointReset(scene);
    }
    if (liveSession() && s.runtime.soft_reset_pending) {
        s.runtime.soft_reset_pending = false;
        performSoftReset(scene);
    }
    // Standard player death flow: watch player dead state and apply on_player_death policy.
    if (liveSession() && !gameplayFrozen() && s.config.on_player_death != "custom" &&
        AppRuntime::characterController().ready()) {
        const auto dead_val = components().readValue("player", "dead");
        const bool is_dead = dead_val.has_value() && *dead_val > 0.5;
        if (is_dead) {
            if (!s.runtime.was_player_dead) {
                s.runtime.was_player_dead = true;
                s.runtime.death_handled = false;
                s.runtime.death_timer_s = static_cast<double>(s.config.death_delay_s);
            }
            if (!s.runtime.death_handled) {
                if (std::isfinite(dt) && dt > 0.0) {
                    s.runtime.death_timer_s -= (std::min)(dt, 0.25);
                }
                if (s.runtime.death_timer_s <= 0.0) {
                    s.runtime.death_handled = true;
                    if (s.config.on_player_death == "lost_menu") {
                        if (s.config.configured && contains(s.config.states, "lost")) {
                            ensureStarted();
                            transitionTo("lost");
                        }
                        setRuntimePaused(true);
                        (void)hudCanvas().openMenuPage("lost");
                    } else if (s.config.on_player_death == "checkpoint_reload") {
                        requestRuntimeCheckpointRespawn();
                    } else if (s.config.on_player_death == "restart") {
                        requestRuntimeSoftRestart();
                    }
                }
            }
        } else {
            s.runtime.was_player_dead = false;
            s.runtime.death_handled = false;
            s.runtime.death_timer_s = 0.0;
        }
    }
    if (!s.config.configured || !liveSession()) {
        return;
    }
    ensureStarted();
    if (std::isfinite(dt) && dt > 0.0) {
        s.runtime.time_in_state += (std::min)(dt, 0.25);
    }
    std::string ignored;
    (void)blackboard().set("scene", "game_state.time_in_state", s.runtime.time_in_state, ignored);
}

bool gameStateRoutePauseKey(const SDL_Event &event) {
    const State &s = state();
    if (!s.config.configured || !s.config.pause_on_escape || event.type != SDL_KEYDOWN ||
        event.key.repeat || event.key.keysym.sym != SDLK_ESCAPE || !liveSession()) {
        return false;
    }
    ensureStarted();
    std::string error;
    if (s.runtime.current == kPaused) {
        return gameStateResume(error);
    }
    if (canPauseNow()) {
        return gameStatePause(error);
    }
    return false;
}

nlohmann::json gameStateStatus() {
    const State &s = state();
    nlohmann::json j = {
        {"configured", s.config.configured},
        {"session_active", liveSession()},
        {"frozen", gameplayFrozen()},
        {"runtime_paused", s.runtime.runtime_paused},
        {"runtime_stopped", s.runtime.runtime_stopped},
        {"stopped", s.runtime.runtime_stopped || s.runtime.stopped_freeze},
        {"snapshot_ready", playtestSnapshot().active()},
        {"checkpoint_snapshot_ready", checkpointSnapshot().active()},
        {"on_player_death", s.config.on_player_death},
        {"death_delay_s", s.config.death_delay_s},
    };
    if (!s.config.configured) {
        return j;
    }
    j["started"] = s.runtime.started;
    j["current"] = s.runtime.started ? s.runtime.current : std::string{};
    j["previous"] = s.runtime.previous;
    j["time_in_state_s"] = s.runtime.time_in_state;
    j["lose_reason"] = s.runtime.lose_reason;
    j["initial"] = s.config.initial;
    j["states"] = namesJson(s.config.states);
    j["pause_freezes_simulation"] = s.config.pause_freezes_simulation;
    j["restart"] = s.config.restart;
    j["allow_pause_in"] = namesJson(s.config.allow_pause_in);
    j["freeze_in"] = namesJson(s.config.freeze_in);
    j["pause_on_escape"] = s.config.pause_on_escape;
    j["can_pause"] = s.runtime.started && canPauseNow();
    j["transitions"] = s.runtime.transitions;
    j["restart_pending"] = s.runtime.soft_reset_pending;
    j["last_restart_kind"] = s.runtime.last_restart_kind;
    return j;
}

bool gameStateSet(const std::string &target, std::string &error) {
    if (!beginOperation(error)) {
        return false;
    }
    if (!contains(state().config.states, target)) {
        error = "game_state_unknown_state: " + target;
        return false;
    }
    transitionTo(target);
    return true;
}

bool gameStatePause(std::string &error) {
    if (!beginOperation(error)) {
        return false;
    }
    if (state().runtime.current == kPaused) {
        error = "game_state_already_paused";
        return false;
    }
    if (!contains(state().config.states, kPaused)) {
        error = "game_state_unknown_state: paused";
        return false;
    }
    if (!canPauseNow()) {
        error = "game_state_pause_not_allowed_in: " + state().runtime.current;
        return false;
    }
    transitionTo(kPaused);
    return true;
}

bool gameStateResume(std::string &error) {
    if (!beginOperation(error)) {
        return false;
    }
    State &s = state();
    if (s.runtime.current != kPaused && !s.runtime.stopped_freeze) {
        error = "game_state_not_paused";
        return false;
    }
    s.runtime.stopped_freeze = false;
    s.runtime.runtime_paused = false;
    s.runtime.runtime_stopped = false;
    std::string target;
    resumeTarget(target);
    transitionTo(target);
    return true;
}

bool gameStateTogglePause(std::string &error) {
    if (!beginOperation(error)) {
        return false;
    }
    return state().runtime.current == kPaused ? gameStateResume(error) : gameStatePause(error);
}

bool gameStateStop(std::string &error) {
    if (!beginOperation(error)) {
        return false;
    }
    State &s = state();
    s.runtime.stopped_freeze = true;
    s.runtime.runtime_paused = false;
    s.runtime.runtime_stopped = true;
    s.runtime.soft_reset_pending = true;
    s.runtime.last_restart_kind = "stop_reset";
    AppRuntime::characterController().clearInput();
    releaseInputMapActions();
    if (contains(s.config.states, "stopped")) {
        transitionTo("stopped");
    } else if (contains(s.config.states, "title")) {
        transitionTo("title");
    } else {
        transitionTo(s.config.initial);
    }
    return true;
}

bool gameStateWin(std::string &error) {
    return gameStateSet("won", error);
}

bool gameStateLose(const std::string &reason, std::string &error) {
    if (reason.size() > 256) {
        error = "game_state_lose_reason_too_long";
        return false;
    }
    if (!gameStateSet("lost", error)) {
        return false;
    }
    state().runtime.lose_reason = reason;
    mirrorBlackboard();
    return true;
}

bool gameStateRestart(std::string &error) {
    if (!beginOperation(error)) {
        return false;
    }
    State &s = state();
    bool soft = true;
#ifdef RT_PLAYER
    if (s.config.restart == "reload_scene") {
        const std::string path = rtapi::currentProjectPath();
        if (path.empty()) {
            error = "game_state_restart_no_scene_path";
            return false;
        }
        nlohmann::json output;
        if (!requestSceneLoad(path, nlohmann::json(), output, error)) {
            return false;
        }
        s.runtime.last_restart_kind = "scene_load_queued";
        soft = false;
    }
#endif
    if (soft) {
        // Executed at the top of the next game frame, never inside rule execution.
        s.runtime.soft_reset_pending = true;
        s.runtime.last_restart_kind = "soft_reset";
    }
    // The machine goes back to its initial state at once (unfreezes); events let rules react.
    s.runtime.stopped_freeze = false;
    s.runtime.runtime_paused = false;
    s.runtime.runtime_stopped = false;
    transitionTo(s.config.initial);
    return true;
}

bool runtimePaused() { return state().runtime.runtime_paused; }

bool runtimeStopped() {
    const State &s = state();
    return s.runtime.runtime_stopped || s.runtime.stopped_freeze;
}

void setRuntimePaused(bool paused) {
    State &s = state();
    if (paused) {
        s.runtime.runtime_paused = true;
        AppRuntime::characterController().clearInput();
        releaseInputMapActions();
        if (s.config.configured && liveSession()) {
            std::string ignored;
            (void)gameStatePause(ignored);
        }
    } else {
        s.runtime.runtime_paused = false;
        s.runtime.runtime_stopped = false;
        s.runtime.stopped_freeze = false;
        if (s.config.configured && liveSession()) {
            std::string ignored;
            (void)gameStateResume(ignored);
        }
    }
}

void setRuntimeStopped(bool stopped) {
    State &s = state();
    if (stopped) {
        s.runtime.runtime_stopped = true;
        s.runtime.runtime_paused = false;
        s.runtime.stopped_freeze = true;
        s.runtime.soft_reset_pending = true;
        s.runtime.last_restart_kind = "stop_reset";
        AppRuntime::characterController().clearInput();
        releaseInputMapActions();
        if (s.config.configured && liveSession()) {
            std::string ignored;
            (void)gameStateStop(ignored);
        }
    } else {
        s.runtime.runtime_stopped = false;
        s.runtime.runtime_paused = false;
        s.runtime.stopped_freeze = false;
        if (s.config.configured && liveSession()) {
            std::string ignored;
            (void)gameStateResume(ignored);
        }
    }
}

void requestRuntimeSoftRestart() {
    State &s = state();
    s.runtime.runtime_paused = false;
    s.runtime.runtime_stopped = false;
    s.runtime.stopped_freeze = false;
    s.runtime.soft_reset_pending = true;
    s.runtime.last_restart_kind = "soft_reset";
    AppRuntime::characterController().clearInput();
    releaseInputMapActions();
    if (s.config.configured && liveSession()) {
        ensureStarted();
        transitionTo(s.config.initial);
    }
}

void requestRuntimeCheckpointRespawn() {
    if (!checkpointSnapshot().active()) {
        requestRuntimeSoftRestart();
        return;
    }
    State &s = state();
    s.runtime.runtime_paused = false;
    s.runtime.runtime_stopped = false;
    s.runtime.stopped_freeze = false;
    s.runtime.checkpoint_reset_pending = true;
    s.runtime.last_restart_kind = "checkpoint_reset";
    s.runtime.was_player_dead = false;
    s.runtime.death_handled = false;
    s.runtime.death_timer_s = 0.0;
    AppRuntime::characterController().clearInput();
    releaseInputMapActions();
    if (s.config.configured && liveSession()) {
        ensureStarted();
        transitionTo(s.config.initial);
    }
}

void clearRuntimeControlState() {
    State &s = state();
    s.runtime.runtime_paused = false;
    s.runtime.runtime_stopped = false;
    s.runtime.stopped_freeze = false;
    s.runtime.soft_reset_pending = false;
    s.runtime.checkpoint_reset_pending = false;
    s.runtime.was_player_dead = false;
    s.runtime.death_handled = false;
    s.runtime.death_timer_s = 0.0;
}

const nlohmann::json &gameStateAuthored() { return state().authored; }

bool setGameStateAuthored(const nlohmann::json &section, std::string &error) {
    Config parsed;
    if (!parseConfig(section, parsed, error)) {
        return false;
    }
    State &s = state();
    s.config = std::move(parsed);
    s.authored = serializeConfig(s.config);
    s.runtime = Runtime{};
    return true;
}

void registerGameStateModule(ModuleRegistry &registry) {
    std::string error;
    for (const char *type : {"game_state.entered", "game_state.exited"}) {
        if (!registry.registerEventType(type, kModule, error)) {
            SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
        }
    }

    const auto no_fields = [](nlohmann::json &action, std::string &err) {
        return jsonOnlyKeys(action, {"type"}, err);
    };
    const auto make = [&](const char *type, auto validate,
                          std::function<bool(ActionContext &, std::string &)> execute) {
        ActionSpec spec;
        spec.type = type;
        spec.module = kModule;
        spec.validate = validate;
        spec.execute = std::move(execute);
        return spec;
    };

    std::vector<ActionSpec> specs;
    specs.push_back(make(
        "game_state.set",
        [](nlohmann::json &action, std::string &err) {
            if (!jsonOnlyKeys(action, {"type", "state"}, err)) {
                return false;
            }
            if (!action.contains("state") || !action["state"].is_string() ||
                !validStateName(action["state"].get_ref<const std::string &>())) {
                err = "game_state_action_requires_state";
                return false;
            }
            return true;
        },
        [](ActionContext &context, std::string &err) {
            return gameStateSet(actionStateName(context), err);
        }));
    specs.push_back(make("game_state.pause", no_fields,
                         [](ActionContext &, std::string &err) { return gameStatePause(err); }));
    specs.push_back(make("game_state.resume", no_fields,
                         [](ActionContext &, std::string &err) { return gameStateResume(err); }));
    specs.push_back(make("game_state.toggle_pause", no_fields, [](ActionContext &, std::string &err) {
        return gameStateTogglePause(err);
    }));
    specs.push_back(make("game_state.restart", no_fields,
                         [](ActionContext &, std::string &err) { return gameStateRestart(err); }));
    specs.push_back(make("game_state.win", no_fields,
                         [](ActionContext &, std::string &err) { return gameStateWin(err); }));
    specs.push_back(make(
        "game_state.lose",
        [](nlohmann::json &action, std::string &err) {
            if (!jsonOnlyKeys(action, {"type", "reason"}, err)) {
                return false;
            }
            if (action.contains("reason") &&
                (!action["reason"].is_string() ||
                 action["reason"].get_ref<const std::string &>().size() > 256)) {
                err = "game_state_lose_reason_invalid";
                return false;
            }
            return true;
        },
        [](ActionContext &context, std::string &err) {
            const auto &a = context.command.action;
            const std::string reason =
                a.contains("reason") ? a["reason"].get<std::string>() : std::string{};
            return gameStateLose(reason, err);
        }));
    for (auto &spec : specs) {
        if (!registry.registerAction(std::move(spec), error)) {
            SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
        }
    }

    ModuleHooks hooks;
    hooks.module = kModule;
    hooks.display_name = "Game State";
    hooks.description =
        "Authored game state machine (title / playing / paused / won / lost) with pause and restart.";
    hooks.auto_enable_design_keys = {"game_state"};
    hooks.optional = false; // generic engine capability; inert without a game_state section
    hooks.before_project_open = [] { state() = State{}; };
    hooks.design_save = [](const std::string &, const std::string &) -> nlohmann::json {
        const State &s = state();
        if (!s.config.configured) {
            return nlohmann::json();
        }
        return nlohmann::json{{"game_state", s.authored}};
    };
    hooks.design_apply = [](SceneData &, const nlohmann::json &design,
                            const std::function<void(const std::string &)> &note) {
        const auto it = design.find("game_state");
        std::string parse_error;
        if (!setGameStateAuthored(it == design.end() ? nlohmann::json(nullptr) : *it,
                                  parse_error)) {
            state() = State{};
            note("game_state: " + parse_error);
        }
    };
    hooks.design_reset = [](bool) { state() = State{}; };
    hooks.playtest_start = [](SceneData &) { state().runtime = Runtime{}; };
    hooks.playtest_stop = [](SceneData &) { state().runtime = Runtime{}; };
    hooks.playtest_status = [](SceneData &) { return gameStateStatus(); };
    if (!registry.registerHooks(std::move(hooks), error)) {
        SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
    }
}

} // namespace Game
