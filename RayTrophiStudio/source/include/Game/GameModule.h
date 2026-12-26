#pragma once
// Game module registry: the seam that keeps the game engine core free of any
// single game's concepts.
//
// The core (Game::Rules, Game runtime, IPC game.post_event) never names a
// game-specific event or action. Every rule action type and every accepted
// event type lives in this registry, tagged with the module that owns it.
// The core registers only engine-generic entries ("game.core": gestures,
// contact, zones, timer, session state, audio actions). A game module (the
// balloon paint room is the first: "paint") registers its own entries.
//
// Composition root: the registry is filled on first use by
// registerAppGameModules(), defined in an APP-layer translation unit
// (src/Core/AppGameModules.cpp). That file is the only place allowed to know
// the concrete modules; engine core files must not include a module header.
//
// Threading: registration happens once inside registry() (function-local
// static init, thread-safe). After that the registry is read-only.

#include "Game/GameEvents.h"
#include "Game/PlayerPresence.h"
#include "Vec3.h"
#include "json.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

struct SceneData;
union SDL_Event;
struct SDL_Window;
namespace Backend {
class IBackend;
}

namespace Game {

struct RuleAction;
struct InteractionTarget; // Game/GameRuntime.h

using MetricSink = std::function<void(std::string_view metric, double value)>;

// One interactable a provider offers this frame. The core scores it
// (InteractionTargetScorer), checks line of sight and keeps the best.
struct InteractionCandidate {
    int index = -1;              // provider-local id, handed back on activate
    Vec3 position{0.0f};
    float radius = 0.0f;         // reach is measured to the surface
    std::uint64_t revision = 0;  // provider data revision (stale target guard)
    Vec3 half_extent{0.0f};      // world box half size: the target's own collider never hides it
};

// A kind of interactable ("door", "balloon"). The core never names a kind; the
// kind string is what the actor, HUD and IPC report as the selection type.
struct InteractionProvider {
    std::string kind;
    std::string module;
    bool reach_animation = false; // the actor plays its reach clip before activating
    std::function<void(SceneData &, const std::function<void(const InteractionCandidate &)> &)>
        visit;
    std::function<bool(SceneData &, const InteractionTarget &)> activate;
};

// What the Player loop knows about one input event when it offers it to the
// modules (after the third-person actor and the bounded camera declined it).
struct PlayerInputContext {
    SDL_Window *window = nullptr;
    bool overlay_open = false;      // debug camera, resolution menu or operator console
    bool scene_loading = false;     // a project load is in progress
    bool ui_captures_mouse = false; // ImGui wants the mouse
    bool actor_interacts = false;   // a third-person actor with reach owns interaction
    bool window_focused = true;
};

// Per-execution context handed to an action. Metrics are the engine-generic
// channel a module uses to report game state back: every metric lands in the
// blackboard ("scene" scope) and the session's optional goal {metric, at_least}
// reads it by name.
struct ActionContext {
    SceneData &scene;
    const RuleAction &command;
    std::function<void(std::string_view metric, double value)> set_metric;
};

struct ActionSpec {
    std::string type;   // "audio.cue", "paint.dab", ...
    std::string module; // owning module id, e.g. "game.core", "paint"
    // Validates the rule's action object IN PLACE: rejects unknown fields,
    // checks types/ranges, writes defaults. Returns false with a stable
    // error code. Must never throw (JSON exceptions abort this app).
    std::function<bool(nlohmann::json &action, std::string &error)> validate;
    std::function<bool(ActionContext &context, std::string &error)> execute;
};

// Lifecycle hooks a module plugs into the shared simulation clock
// (RuntimeSimulationClock) and the project loader (RuntimeSceneViewer,
// ProjectManager). Every member is optional; the core calls modules in
// registration order. The phase order inside one clock tick is fixed:
//   reconcile -> apply_setup -> [Game::tickRuntime] -> live_tick
//   -> (simulation step) -> surface_tick -> frame_end
struct ModuleHooks {
    std::string module;
    std::string display_name;
    std::string description;
    std::vector<std::string> auto_enable_design_keys;
    bool optional = true;
    bool prefers_bounded_camera = false;

    // ---- project lifecycle ----
    // Before a project is parsed: drop every per-project module state.
    std::function<void()> before_project_open;
    // After the project data loaded, before scene preparation. May read a
    // module-owned sidecar next to `project_path`. false + error aborts open.
    std::function<bool(SceneData &, const std::string &project_path, std::string &error)>
        after_project_open;
    // Project-scoped setup still queued for the clock (the loader shows a
    // "game_design" stage while any module reports pending).
    std::function<bool()> setup_pending;
    std::function<std::string()> setup_status; // last apply report, may be empty

    // ---- simulation clock ----
    // Every tick unless a render worker owns the sim or a disk bake runs.
    // Returns true when the scene changed and must be presented.
    std::function<bool(SceneData &)> reconcile;
    // While setup_pending(), unless a render worker owns the sim.
    std::function<void(SceneData &)> apply_setup;
    // Live mode, no widget drag: gameplay-time module logic.
    std::function<void(SceneData &, float dt)> live_tick;
    // Timeless surface work (wet paint): runs with or without a simulation
    // runtime; with one, after the step and before the deferred compute
    // submit (it may record into the same command buffer). dt is clamped to
    // 1/30 s by the caller. Returns true when the surface changed.
    std::function<bool(SceneData &, float dt)> surface_tick;
    // End of a full (simulation-driven) tick: module frame-time telemetry.
    std::function<void(double tick_ms, float dt)> frame_end;

    // ---- presentation ----
    // Publish module-owned GPU results to the render backend. Appends material
    // ids whose host copy changed (the viewer re-syncs those). Returns true
    // when anything was published.
    std::function<bool(Backend::IBackend *, std::vector<std::uint16_t> &materials_to_sync)>
        publish;
    // Player runtime overlay drawn inside the ImGui frame, before the shared
    // HUDCanvas (module-owned screen widgets such as milestone banners).
    std::function<void()> draw_runtime_overlay;

    // ---- project game_design document (Game/GameDesign.h) ----
    // The document is a JSON object of top-level sections. The core owns the
    // generic sections (controller, interaction targets, audio cues, session);
    // a module owns its own keys and never touches another module's.
    // Save: an object of this module's sections, or null when it has none.
    std::function<nlohmann::json(const std::string &project_path,
                                 const std::string &source_project_path)>
        design_save;
    // After the main project file was written successfully (rebase paths).
    std::function<void(const nlohmann::json &saved_design)> design_saved;
    // Apply this module's sections of a loaded document. Problems go to
    // `note` (joined into the apply report); must not throw.
    std::function<void(SceneData &, const nlohmann::json &design,
                       const std::function<void(const std::string &)> &note)>
        design_apply;
    // A new document was queued (project_replaced false) or the project is
    // being replaced (true): drop module design state.
    std::function<void(bool project_replaced)> design_reset;

    // ---- game session ----
    // Sample module metrics (e.g. paint "coverage") while a session is configured;
    // each value goes to the blackboard and to the session goal by name.
    // The core rate-limits the call (twice a second).
    std::function<void(SceneData &, const MetricSink &)> sample_metrics;
    // React to a session event by appending actions. Runs before the authored
    // rules for the same event (e.g. paint: session end -> room.reset).
    std::function<void(const Event &, std::vector<RuleAction> &)> on_event;

    // ---- player input (Player loop) ----
    // Offered in registration order until one module consumes the event.
    std::function<bool(const SDL_Event &, const PlayerInputContext &)> route_input;
    // Once per loop iteration after the event queue is drained (coalesced
    // input). Returns true when gameplay changed (redraw).
    std::function<bool(const PlayerInputContext &)> flush_input;
    std::function<void()> cancel_input; // shutdown / focus loss
    // The module holds the pointer (e.g. carries an object): the camera must
    // not orbit with the same drag.
    std::function<bool()> input_captured;
    // Attendant key (F9): return the play space to its start state.
    std::function<bool(std::string &error)> attendant_reset;

    // ---- player game settings (operator console, game.settings.*) ----
    // The core (Core/PlayerGameSettings) owns the per-project profile store
    // and the status/apply/save/restore/preset operations; a module supplies
    // its settings. Values are a flat object whose keys the module owns.
    // Throwing is not allowed; report problems through `error`.
    std::function<bool(SceneData &)> settings_ready; // module content loaded
    std::function<nlohmann::json(SceneData &)> settings_values;
    std::function<nlohmann::json(SceneData &)> settings_limits; // merged into status
    std::function<bool(SceneData &, const nlohmann::json &patch, const nlohmann::json &current,
                       std::string &error)>
        settings_validate;
    // Apply a validated patch; the returned object is merged into the reply.
    std::function<bool(SceneData &, const nlohmann::json &patch, nlohmann::json &report,
                       std::string &error)>
        settings_apply;
    std::function<bool(SceneData &, const std::string &preset, nlohmann::json &patch,
                       std::string &error)>
        settings_preset;
    // Extra operations game.settings.<name> (e.g. "clear_paint").
    std::map<std::string,
             std::function<bool(SceneData &, const nlohmann::json &config,
                                nlohmann::json &output, std::string &error)>>
        settings_actions;

    // ---- play test (Studio Play, IPC game.playtest) ----
    // false + error refuses the start (checked before anything changes).
    std::function<bool(std::string &error)> playtest_can_start;
    std::function<void(SceneData &)> playtest_start;
    std::function<void(SceneData &)> playtest_stop;
    // Module block of game.playtest status, under modules.<module>.
    std::function<nlohmann::json(SceneData &)> playtest_status;

    // ---- player operator console (Core/PlayerOperator, player.operator) ----
    // These run whether or not the module is enabled for the open project:
    // a module answers for its own content (a balloon demo that is not
    // prepared does not set `handled`; an empty status returns null).
    // game.start / game.stop / game.reset ("start" | "stop" | "reset"). The
    // first module that sets `handled` owns the command; when none does, the
    // core drives the authored game session. Must not throw.
    std::function<bool(SceneData &, const std::string &command, nlohmann::json &output,
                       std::string &error, bool &handled)>
        session_command;
    // Module-owned operator operations game.<operator_prefix>.<op> (the core
    // strips "game.<prefix>." and passes <op>), and the module's block of the
    // operator status reply under `operator_status_key` (null = omit).
    std::string operator_prefix;
    std::string operator_status_key;
    std::function<bool(SceneData &, const std::string &op, const nlohmann::json &config,
                       nlohmann::json &output, std::string &error)>
        operator_command;
    std::function<nlohmann::json(SceneData &)> operator_status;

    // ---- player presence (tracked bodies, camera/depth card) ----
    // Keeps a player's floor anchor clear of module-owned obstacles. `owner`
    // is stable per player ("video_card", "depth_card", "body:<id>"); the
    // module may keep per-owner history. `floor` is in/out. Returns true when
    // it moved the anchor. Called through Game::constrainPlayerAnchor().
    std::function<bool(const std::string &owner, Vec3 &floor, float radius, float height)>
        constrain_player_anchor;
    // Body tracking restarted: drop per-owner anchor history.
    std::function<void()> reset_player_anchors;
};

class ModuleRegistry {
  public:
    // One hooks record per module; a second record for the same module fails.
    bool registerHooks(ModuleHooks hooks, std::string &error);
    const std::vector<ModuleHooks> &hooks() const { return hooks_; }

    // Duplicate kind fails (same rule as actions).
    bool registerInteractionProvider(InteractionProvider provider, std::string &error);
    const std::vector<InteractionProvider> &interactionProviders() const {
        return interaction_providers_;
    }
    const InteractionProvider *findInteractionProvider(std::string_view kind) const;

    // Both return false (error set) on duplicate type: two modules claiming
    // one name is a composition bug and must be loud, never last-wins.
    bool registerAction(ActionSpec spec, std::string &error);
    bool registerEventType(const std::string &type, const std::string &module,
                           std::string &error);

    const ActionSpec *findAction(std::string_view type) const;
    bool hasEventType(std::string_view type) const;

    bool isModuleEnabled(std::string_view module) const;
    bool isOptionalModule(std::string_view module) const;
    bool setModuleEnabled(std::string_view module, bool enabled, std::string &error);
    void resetEnabledModules();
    void autoEnableFromDesign(const nlohmann::json &design);
    std::vector<std::string> enabledOptionalModules() const;
    bool anyEnabledModulePrefersBoundedCamera() const;

    // {"modules": [...], "actions": [{type, module}], "events": [{type, module}]}
    nlohmann::json describe() const;

  private:
    std::map<std::string, ActionSpec, std::less<>> actions_;
    std::map<std::string, std::string, std::less<>> events_;
    std::vector<ModuleHooks> hooks_; // registration order is call order
    std::vector<InteractionProvider> interaction_providers_;
    std::set<std::string, std::less<>> enabled_modules_;
};

// Any module still applying project setup / their joined status reports.
bool modulesSetupPending();
std::string modulesSetupStatus();

// The process-wide registry, filled on first call.
ModuleRegistry &registry();

// Engine-generic entries (module "game.core"). Called by registry().
void registerCoreGameModule(ModuleRegistry &registry);

// Defined in the app layer (src/Core/AppGameModules.cpp), called by registry()
// after the core module. Registers every concrete game module.
void registerAppGameModules(ModuleRegistry &registry);

// ---- Validation helpers for module validators (no-throw) ----

inline bool jsonScalar(const nlohmann::json &value, double low, double high) {
    return value.is_number() && std::isfinite(value.get<double>()) &&
           value.get<double>() >= low && value.get<double>() <= high;
}

inline bool jsonOnlyKeys(const nlohmann::json &object,
                         std::initializer_list<std::string_view> allowed,
                         std::string &error) {
    for (const auto &item : object.items()) {
        bool known = false;
        for (const auto key : allowed) {
            if (item.key() == key) {
                known = true;
                break;
            }
        }
        if (!known) {
            error = "unknown_action_field: " + item.key();
            return false;
        }
    }
    return true;
}

// Fixed-size numeric array, every component within [low, high].
inline bool jsonVector(const nlohmann::json &value, std::size_t size, double low,
                       double high) {
    if (!value.is_array() || value.size() != size) {
        return false;
    }
    for (const auto &component : value) {
        if (!jsonScalar(component, low, high)) {
            return false;
        }
    }
    return true;
}

} // namespace Game
