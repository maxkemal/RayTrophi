// Objectives and checkpoints (module "game.objectives"). See Game/GameObjectives.h.

#include "Game/GameObjectives.h"
#include "Game/PlaytestSnapshot.h"

#include "Core/PlayerCharacterController.h"
#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameEvents.h"
#include "Game/GameModule.h"
#include "Game/GameRules.h"
#include "Game/GameRuntime.h"
#include "Matrix4x4.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "Vec3.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace Game {

// Defined in GameRuntime.cpp.
double runtimeClockSeconds();

namespace {

constexpr const char *kModule = "game.objectives";
constexpr std::size_t kMaxItems = 128;
constexpr std::size_t kMaxCheckpoints = 64;
constexpr std::size_t kMaxIdLen = 64;
constexpr std::size_t kMaxTextLen = 256;
constexpr double kMaxCount = 1000000.0;

// The Player never sets playtest().active: it is always a live game. Studio is live only
// during a playtest.
bool liveSession() {
#ifdef RT_PLAYER
    return true;
#else
    return playtestActive();
#endif
}

enum class Phase { Inactive, Active, Completed, Failed };

const char *phaseName(Phase phase) {
    switch (phase) {
    case Phase::Inactive: return "inactive";
    case Phase::Active: return "active";
    case Phase::Completed: return "completed";
    case Phase::Failed: return "failed";
    }
    return "inactive";
}

struct Item {
    // Authored.
    std::string id;
    std::string text;
    int count = 1;
    bool auto_start = false;
    std::vector<std::string> after;
    bool hidden = false;
    bool optional = false;
    // Runtime.
    Phase phase = Phase::Inactive;
    int progress = 0;
};

struct Checkpoint {
    std::string id;
    Vec3 position{0.0f};
    float yaw_deg = 0.0f;
    std::string object;
    float radius_m = 0.0f;
};

struct Model {
    std::vector<Item> items;
    std::vector<Checkpoint> checkpoints;
    std::string complete_when = "all_required";
};

struct State {
    Model model;
    std::string active_checkpoint;
    std::set<std::string> inside_checkpoints; // trigger volumes the player is currently in
    bool completed_posted = false;
    bool dirty = true;
    std::set<std::string> published_keys;
};

State &state() {
    static State value;
    return value;
}

nlohmann::json vec3Json(const Vec3 &v) {
    return nlohmann::json::array({v.x, v.y, v.z});
}

Item *findItem(const std::string &id) {
    for (auto &item : state().model.items) {
        if (item.id == id) {
            return &item;
        }
    }
    return nullptr;
}

const Checkpoint *findCheckpoint(const std::string &id) {
    for (const auto &cp : state().model.checkpoints) {
        if (cp.id == id) {
            return &cp;
        }
    }
    return nullptr;
}

// ---- Blackboard mirror -------------------------------------------------------------------

void clearPublished() {
    State &s = state();
    Blackboard &bb = blackboard();
    for (const auto &name : s.published_keys) {
        bb.remove("scene", name);
    }
    s.published_keys.clear();
}

void dropAll() {
    clearPublished();
    state() = State{};
}

void requiredCounts(const State &s, int &required, int &completed) {
    required = 0;
    completed = 0;
    for (const auto &item : s.model.items) {
        if (!item.optional) {
            ++required;
            if (item.phase == Phase::Completed) {
                ++completed;
            }
        }
    }
}

const Item *currentItem(const State &s) {
    for (const auto &item : s.model.items) {
        if (item.phase == Phase::Active && !item.hidden && !item.optional) {
            return &item;
        }
    }
    return nullptr;
}

void publish(State &s) {
    Blackboard &bb = blackboard();
    std::string err;
    std::set<std::string> now;
    const auto putString = [&](const std::string &name, const std::string &text) {
        BlackboardValue value = text;
        bb.set("scene", name, std::move(value), err);
        now.insert(name);
    };
    const auto putInt = [&](const std::string &name, std::int64_t number) {
        BlackboardValue value = number;
        bb.set("scene", name, std::move(value), err);
        now.insert(name);
    };
    for (const auto &item : s.model.items) {
        const std::string base = "objective." + item.id;
        putString(base + ".state", phaseName(item.phase));
        putInt(base + ".progress", item.progress);
        putInt(base + ".count", item.count);
        putString(base + ".text", item.text);
    }
    const Item *current = currentItem(s);
    putString("objective.current.text", current ? current->text : std::string());
    putInt("objective.current.progress", current ? current->progress : 0);
    putInt("objective.current.count", current ? current->count : 0);
    int required = 0;
    int completed = 0;
    requiredCounts(s, required, completed);
    putInt("objective.completed_count", completed);
    putInt("objective.required_count", required);
    putString("checkpoint.current", s.active_checkpoint);
    for (const auto &old : s.published_keys) {
        if (now.find(old) == now.end()) {
            bb.remove("scene", old);
        }
    }
    s.published_keys = std::move(now);
    s.dirty = false;
}

// ---- Events --------------------------------------------------------------------------------

void postObjectiveEvent(const char *type, const std::string &target, float value) {
    Event ev;
    ev.type = type;
    ev.target = target;
    ev.value = value;
    ev.time_s = runtimeClockSeconds();
    postEvent(std::move(ev));
}

// ---- State machine -------------------------------------------------------------------------

bool eligibleToActivate(const State &s, const Item &item) {
    if (!item.auto_start && item.after.empty()) {
        return false;
    }
    for (const auto &dep_id : item.after) {
        const Item *dep = nullptr;
        for (const auto &candidate : s.model.items) {
            if (candidate.id == dep_id) {
                dep = &candidate;
                break;
            }
        }
        if (!dep || dep->phase != Phase::Completed) {
            return false;
        }
    }
    return true;
}

void checkAllCompleted(State &s) {
    if (s.completed_posted) {
        return;
    }
    int required = 0;
    int completed = 0;
    requiredCounts(s, required, completed);
    if (required == 0) {
        return;
    }
    const bool done = s.model.complete_when == "any_required" ? completed > 0
                                                              : completed == required;
    if (done) {
        s.completed_posted = true;
        postObjectiveEvent("objectives.completed", std::string(), static_cast<float>(completed));
    }
}

// Activates every objective whose dependencies are met (repeats: activation never completes
// anything, but a batch of items may unlock in one pass), then evaluates the goal.
// `edited`: the caller already changed a phase or progress that must be published. The
// per-tick call passes false, so an idle frame does not republish the whole blackboard.
void settle(State &s, bool edited = true) {
    bool changed = edited;
    for (std::size_t guard = 0; guard <= s.model.items.size(); ++guard) {
        bool any = false;
        for (auto &item : s.model.items) {
            if (item.phase == Phase::Inactive && eligibleToActivate(s, item)) {
                item.phase = Phase::Active;
                postObjectiveEvent("objective.activated", item.id,
                                   static_cast<float>(item.progress));
                any = true;
                changed = true;
            }
        }
        if (!any) {
            break;
        }
    }
    const bool was_completed = s.completed_posted;
    checkAllCompleted(s);
    if (changed || s.completed_posted != was_completed) {
        s.dirty = true;
    }
}

void resetRuntime(State &s) {
    for (auto &item : s.model.items) {
        item.phase = Phase::Inactive;
        item.progress = 0;
    }
    s.active_checkpoint.clear();
    s.inside_checkpoints.clear();
    checkpointSnapshot().clear();
    s.completed_posted = false;
    s.dirty = true;
}

bool requireLive(std::string &error) {
    if (!liveSession()) {
        error = "objectives_require_live_session: start Playtest first";
        return false;
    }
    return true;
}

void completeItem(State &s, Item &item) {
    item.phase = Phase::Completed;
    item.progress = item.count;
    postObjectiveEvent("objective.completed", item.id, static_cast<float>(item.progress));
    settle(s);
}

// ---- Strict parsing (no json::get<T> before a type check: JSON_THROW aborts) ----------------

bool validObjectId(const std::string &id) {
    return !id.empty() && id.size() <= kMaxIdLen && Blackboard::isValidName(id);
}

bool integralInRange(const nlohmann::json &value, double low, double high) {
    if (!jsonScalar(value, low, high)) {
        return false;
    }
    const double v = value.get<double>();
    return v == std::floor(v);
}

bool parseItem(const nlohmann::json &entry, std::size_t index, Item &out, std::string &error) {
    const std::string prefix = "items[" + std::to_string(index) + "]";
    if (!entry.is_object()) {
        error = prefix + " must be an object";
        return false;
    }
    for (auto it = entry.begin(); it != entry.end(); ++it) {
        const std::string &key = it.key();
        if (key != "id" && key != "text" && key != "count" && key != "auto_start" &&
            key != "after" && key != "hidden" && key != "optional") {
            error = prefix + ": unknown field '" + key + "'";
            return false;
        }
    }
    const auto id_it = entry.find("id");
    if (id_it == entry.end() || !id_it->is_string()) {
        error = prefix + ": id must be a string";
        return false;
    }
    out.id = id_it->get<std::string>();
    if (!validObjectId(out.id)) {
        error = prefix + ": id must be 1.." + std::to_string(kMaxIdLen) +
                " characters of letters, digits, '_', '-' or '.'";
        return false;
    }
    if (const auto it = entry.find("text"); it != entry.end()) {
        if (!it->is_string()) {
            error = prefix + ": text must be a string";
            return false;
        }
        out.text = it->get<std::string>();
        if (out.text.size() > kMaxTextLen) {
            error = prefix + ": text is longer than " + std::to_string(kMaxTextLen);
            return false;
        }
    }
    if (const auto it = entry.find("count"); it != entry.end()) {
        if (!integralInRange(*it, 1.0, kMaxCount)) {
            error = prefix + ": count must be an integer in [1, 1000000]";
            return false;
        }
        out.count = static_cast<int>(it->get<double>());
    }
    for (const char *flag : {"auto_start", "hidden", "optional"}) {
        const auto it = entry.find(flag);
        if (it == entry.end()) {
            continue;
        }
        if (!it->is_boolean()) {
            error = prefix + ": " + flag + " must be a boolean";
            return false;
        }
        const bool v = it->get<bool>();
        if (std::string(flag) == "auto_start") {
            out.auto_start = v;
        } else if (std::string(flag) == "hidden") {
            out.hidden = v;
        } else {
            out.optional = v;
        }
    }
    if (const auto it = entry.find("after"); it != entry.end()) {
        if (!it->is_array() || it->size() > kMaxItems) {
            error = prefix + ": after must be an array of objective ids";
            return false;
        }
        for (const auto &dep : *it) {
            if (!dep.is_string()) {
                error = prefix + ": after entries must be strings";
                return false;
            }
            out.after.push_back(dep.get<std::string>());
        }
    }
    return true;
}

bool parseCheckpoint(const nlohmann::json &entry, std::size_t index, Checkpoint &out,
                     std::string &error) {
    const std::string prefix = "checkpoints[" + std::to_string(index) + "]";
    if (!entry.is_object()) {
        error = prefix + " must be an object";
        return false;
    }
    for (auto it = entry.begin(); it != entry.end(); ++it) {
        const std::string &key = it.key();
        if (key != "id" && key != "position" && key != "yaw_deg" && key != "object" &&
            key != "radius_m") {
            error = prefix + ": unknown field '" + key + "'";
            return false;
        }
    }
    const auto id_it = entry.find("id");
    if (id_it == entry.end() || !id_it->is_string()) {
        error = prefix + ": id must be a string";
        return false;
    }
    out.id = id_it->get<std::string>();
    if (!validObjectId(out.id)) {
        error = prefix + ": id must be 1.." + std::to_string(kMaxIdLen) +
                " characters of letters, digits, '_', '-' or '.'";
        return false;
    }
    const auto pos_it = entry.find("position");
    if (pos_it == entry.end() || !jsonVector(*pos_it, 3, -1e6, 1e6)) {
        error = prefix + ": position must be [x, y, z]";
        return false;
    }
    out.position = Vec3((*pos_it)[0].get<float>(), (*pos_it)[1].get<float>(),
                        (*pos_it)[2].get<float>());
    if (const auto it = entry.find("yaw_deg"); it != entry.end()) {
        if (!jsonScalar(*it, -3600.0, 3600.0)) {
            error = prefix + ": yaw_deg must be a number in [-3600, 3600]";
            return false;
        }
        out.yaw_deg = it->get<float>();
    }
    if (const auto it = entry.find("object"); it != entry.end() && !it->is_null()) {
        if (!it->is_string()) {
            error = prefix + ": object must be a string or null";
            return false;
        }
        out.object = it->get<std::string>();
    }
    if (const auto it = entry.find("radius_m"); it != entry.end()) {
        if (!jsonScalar(*it, 0.0, 1000.0)) {
            error = prefix + ": radius_m must be in [0, 1000] (0 = no trigger)";
            return false;
        }
        out.radius_m = it->get<float>();
    }
    return true;
}

bool hasCycle(const Model &model) {
    // Depth-first search with colouring: 1 = on the stack, 2 = done.
    std::vector<int> colour(model.items.size(), 0);
    const auto indexOf = [&](const std::string &id) -> int {
        for (std::size_t i = 0; i < model.items.size(); ++i) {
            if (model.items[i].id == id) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };
    std::vector<std::pair<int, std::size_t>> stack;
    for (std::size_t root = 0; root < model.items.size(); ++root) {
        if (colour[root] != 0) {
            continue;
        }
        stack.push_back({static_cast<int>(root), 0});
        colour[root] = 1;
        while (!stack.empty()) {
            auto &[node, next] = stack.back();
            const Item &item = model.items[static_cast<std::size_t>(node)];
            if (next >= item.after.size()) {
                colour[static_cast<std::size_t>(node)] = 2;
                stack.pop_back();
                continue;
            }
            const int dep = indexOf(item.after[next++]);
            if (dep < 0) {
                continue;
            }
            if (colour[static_cast<std::size_t>(dep)] == 1) {
                return true;
            }
            if (colour[static_cast<std::size_t>(dep)] == 0) {
                colour[static_cast<std::size_t>(dep)] = 1;
                stack.push_back({dep, 0});
            }
        }
    }
    return false;
}

bool parseDocument(const nlohmann::json &doc, Model &out, std::string &error) {
    out = Model{};
    if (doc.is_null()) {
        return true;
    }
    if (!doc.is_object()) {
        error = "objectives must be an object";
        return false;
    }
    for (auto it = doc.begin(); it != doc.end(); ++it) {
        if (it.key() != "items" && it.key() != "checkpoints" && it.key() != "complete_when") {
            error = "objectives: unknown field '" + it.key() + "'";
            return false;
        }
    }
    if (const auto it = doc.find("complete_when"); it != doc.end()) {
        if (!it->is_string()) {
            error = "objectives: complete_when must be a string";
            return false;
        }
        out.complete_when = it->get<std::string>();
        if (out.complete_when != "all_required" && out.complete_when != "any_required") {
            error = "objectives: complete_when must be all_required or any_required";
            return false;
        }
    }
    if (const auto it = doc.find("items"); it != doc.end() && !it->is_null()) {
        if (!it->is_array() || it->size() > kMaxItems) {
            error = "objectives: items must be an array of at most " +
                    std::to_string(kMaxItems) + " entries";
            return false;
        }
        std::set<std::string> seen;
        for (std::size_t i = 0; i < it->size(); ++i) {
            Item item;
            if (!parseItem((*it)[i], i, item, error)) {
                return false;
            }
            if (!seen.insert(item.id).second) {
                error = "objectives: duplicate item id: " + item.id;
                return false;
            }
            out.items.push_back(std::move(item));
        }
        for (const auto &item : out.items) {
            for (const auto &dep : item.after) {
                if (dep == item.id) {
                    error = "objectives: item '" + item.id + "' lists itself in after";
                    return false;
                }
                if (seen.find(dep) == seen.end()) {
                    error = "objectives: item '" + item.id + "' has unknown after id '" + dep + "'";
                    return false;
                }
            }
        }
        if (hasCycle(out)) {
            error = "objectives: after dependencies form a cycle";
            return false;
        }
    }
    if (const auto it = doc.find("checkpoints"); it != doc.end() && !it->is_null()) {
        if (!it->is_array() || it->size() > kMaxCheckpoints) {
            error = "objectives: checkpoints must be an array of at most " +
                    std::to_string(kMaxCheckpoints) + " entries";
            return false;
        }
        std::set<std::string> seen;
        for (std::size_t i = 0; i < it->size(); ++i) {
            Checkpoint cp;
            if (!parseCheckpoint((*it)[i], i, cp, error)) {
                return false;
            }
            if (!seen.insert(cp.id).second) {
                error = "objectives: duplicate checkpoint id: " + cp.id;
                return false;
            }
            out.checkpoints.push_back(std::move(cp));
        }
    }
    return true;
}

nlohmann::json serializeAuthored(const Model &model) {
    nlohmann::json items = nlohmann::json::array();
    for (const auto &item : model.items) {
        nlohmann::json j{
            {"id", item.id},
            {"text", item.text},
            {"count", item.count},
            {"auto_start", item.auto_start},
            {"after", item.after},
            {"hidden", item.hidden},
            {"optional", item.optional},
        };
        items.push_back(std::move(j));
    }
    nlohmann::json checkpoints = nlohmann::json::array();
    for (const auto &cp : model.checkpoints) {
        nlohmann::json j{
            {"id", cp.id},
            {"position", vec3Json(cp.position)},
            {"yaw_deg", cp.yaw_deg},
        };
        if (!cp.object.empty()) {
            j["object"] = cp.object;
        }
        if (cp.radius_m > 0.0f) {
            j["radius_m"] = cp.radius_m;
        }
        checkpoints.push_back(std::move(j));
    }
    return nlohmann::json{{"items", std::move(items)},
                          {"checkpoints", std::move(checkpoints)},
                          {"complete_when", model.complete_when}};
}

// ---- Checkpoints ---------------------------------------------------------------------------

bool resolveCheckpointPosition(SceneData &scene, const Checkpoint &cp, Vec3 &out) {
    if (cp.object.empty()) {
        out = cp.position;
        return true;
    }
    const auto *mesh = scene.getFlatNodeMesh(cp.object);
    if (!mesh || !mesh->transform) {
        return false;
    }
    out = mesh->transform->getFinal().transform_point(cp.position);
    return true;
}

bool setActiveCheckpoint(State &s, const std::string &id, std::string &error) {
    const Checkpoint *cp = findCheckpoint(id);
    if (!cp) {
        error = "unknown_checkpoint: " + id;
        return false;
    }
    s.active_checkpoint = cp->id;
    s.dirty = true;
    postObjectiveEvent("checkpoint.reached", cp->id, 0.0f);
    return true;
}

// A trigger volume fires on the ENTER edge only: a checkpoint set by hand while the player
// stands in another volume must not be overridden on the next tick.
void tickCheckpointTriggers(SceneData &scene, State &s) {
    bool any_trigger = false;
    for (const auto &cp : s.model.checkpoints) {
        if (cp.radius_m > 0.0f) {
            any_trigger = true;
            break;
        }
    }
    if (!any_trigger) {
        return;
    }
    const auto &controller = AppRuntime::characterController();
    if (!controller.ready()) {
        return;
    }
    const auto *player_rec = components().find("player");
    if (player_rec && player_rec->health.enabled && player_rec->health.dead) {
        return;
    }
    const Vec3 feet = controller.position();
    const Vec3 center = feet + Vec3(0.0f, controller.currentCapsuleHeight() * 0.5f, 0.0f);
    std::set<std::string> inside_now;
    const Checkpoint *entered = nullptr;
    for (const auto &cp : s.model.checkpoints) {
        if (cp.radius_m <= 0.0f) {
            continue;
        }
        Vec3 world(0.0f);
        if (!resolveCheckpointPosition(scene, cp, world)) {
            continue;
        }
        const float r2 = cp.radius_m * cp.radius_m;
        if ((feet - world).length_squared() <= r2 || (center - world).length_squared() <= r2) {
            inside_now.insert(cp.id);
            if (!entered && s.inside_checkpoints.find(cp.id) == s.inside_checkpoints.end()) {
                entered = &cp;
            }
        }
    }
    s.inside_checkpoints = std::move(inside_now);
    if (entered && entered->id != s.active_checkpoint) {
        std::string ignored;
        if (setActiveCheckpoint(s, entered->id, ignored)) {
            if (const auto pose = activeCheckpointPose(scene)) {
                constexpr float kDegToRad = 0.01745329252f;
                checkpointSnapshot().capture(scene, &pose->position,
                                             pose->yaw_deg * kDegToRad, true);
            }
        }
    }
}

void tickObjectives(SceneData &scene, float dt) {
    State &s = state();
    if (!liveSession() || !std::isfinite(dt) || dt <= 0.0f) {
        return;
    }
    if (s.model.items.empty() && s.model.checkpoints.empty()) {
        return;
    }
    settle(s, false);
    tickCheckpointTriggers(scene, s);
    // The blackboard can be cleared behind our back (scene scope clear); republish then.
    if (s.dirty || !blackboard().has("scene", "objective.required_count")) {
        publish(s);
    }
}

// ---- Rule actions --------------------------------------------------------------------------

enum class ActionKind { IdOnly, IdAmount, IdOptional, NoArgs };

bool validateObjectiveAction(nlohmann::json &action, std::string &error, ActionKind kind) {
    switch (kind) {
    case ActionKind::IdOnly:
    case ActionKind::IdOptional:
        if (!jsonOnlyKeys(action, {"type", "id"}, error)) {
            return false;
        }
        break;
    case ActionKind::IdAmount:
        if (!jsonOnlyKeys(action, {"type", "id", "amount"}, error)) {
            return false;
        }
        break;
    case ActionKind::NoArgs:
        return jsonOnlyKeys(action, {"type"}, error);
    }
    const auto id_it = action.find("id");
    if (id_it == action.end()) {
        if (kind == ActionKind::IdOptional) {
            return true;
        }
        error = "objective_action_requires_id";
        return false;
    }
    if (!id_it->is_string() || id_it->get_ref<const std::string &>().empty()) {
        error = "objective_action_invalid_id";
        return false;
    }
    if (kind == ActionKind::IdAmount) {
        if (const auto amount = action.find("amount"); amount != action.end()) {
            if (!integralInRange(*amount, 1.0, kMaxCount)) {
                error = "objective_progress_invalid_amount";
                return false;
            }
        } else {
            action["amount"] = 1;
        }
    }
    return true;
}

std::string resolveActionId(const ActionContext &context) {
    const auto &a = context.command.action;
    const auto it = a.find("id");
    if (it == a.end() || !it->is_string()) {
        return std::string();
    }
    std::string id = it->get<std::string>();
    if (id == "$target") {
        id = context.command.event.target;
    } else if (id == "$other") {
        id = context.command.event.other;
    }
    return id;
}

void registerObjectiveAction(ModuleRegistry &registry, const char *type, ActionKind kind,
                             std::function<bool(ActionContext &, std::string &)> execute) {
    ActionSpec spec;
    spec.type = type;
    spec.module = kModule;
    spec.validate = [kind](nlohmann::json &action, std::string &error) {
        return validateObjectiveAction(action, error, kind);
    };
    spec.execute = std::move(execute);
    std::string error;
    if (!registry.registerAction(std::move(spec), error)) {
        SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
    }
}

} // namespace

// ---- Public API ----------------------------------------------------------------------------

nlohmann::json objectivesStatus() {
    const State &s = state();
    nlohmann::json items = nlohmann::json::array();
    for (const auto &item : s.model.items) {
        items.push_back({
            {"id", item.id},
            {"text", item.text},
            {"state", phaseName(item.phase)},
            {"progress", item.progress},
            {"count", item.count},
            {"auto_start", item.auto_start},
            {"after", item.after},
            {"hidden", item.hidden},
            {"optional", item.optional},
        });
    }
    nlohmann::json checkpoints = nlohmann::json::array();
    for (const auto &cp : s.model.checkpoints) {
        checkpoints.push_back({
            {"id", cp.id},
            {"position", vec3Json(cp.position)},
            {"yaw_deg", cp.yaw_deg},
            {"object", cp.object},
            {"radius_m", cp.radius_m},
            {"active", cp.id == s.active_checkpoint},
        });
    }
    int required = 0;
    int completed = 0;
    requiredCounts(s, required, completed);
    nlohmann::json current;
    if (const Item *item = currentItem(s)) {
        current = {{"id", item->id}, {"text", item->text}, {"progress", item->progress},
                   {"count", item->count}};
    }
    return {
        {"count", s.model.items.size()},
        {"checkpoint_count", s.model.checkpoints.size()},
        {"session_active", liveSession()},
        {"complete_when", s.model.complete_when},
        {"completed", s.completed_posted},
        {"required_count", required},
        {"completed_count", completed},
        {"active_checkpoint", s.active_checkpoint},
        {"current", std::move(current)},
        {"items", std::move(items)},
        {"checkpoints", std::move(checkpoints)},
    };
}

nlohmann::json objectivesAuthored() {
    const State &s = state();
    if (s.model.items.empty() && s.model.checkpoints.empty()) {
        return nlohmann::json();
    }
    return serializeAuthored(s.model);
}

bool objectivesConfigure(const nlohmann::json &document, std::string &error) {
    Model staged;
    if (!parseDocument(document, staged, error)) {
        return false;
    }
    dropAll();
    state().model = std::move(staged);
    return true;
}

bool objectiveActivate(const std::string &id, bool &changed, std::string &error) {
    changed = false;
    if (!requireLive(error)) {
        return false;
    }
    Item *item = findItem(id);
    if (!item) {
        error = "unknown_objective: " + id;
        return false;
    }
    if (item->phase != Phase::Inactive) {
        return true;
    }
    State &s = state();
    item->phase = Phase::Active;
    postObjectiveEvent("objective.activated", item->id, static_cast<float>(item->progress));
    changed = true;
    settle(s);
    return true;
}

bool objectiveComplete(const std::string &id, bool &changed, std::string &error) {
    changed = false;
    if (!requireLive(error)) {
        return false;
    }
    Item *item = findItem(id);
    if (!item) {
        error = "unknown_objective: " + id;
        return false;
    }
    if (item->phase != Phase::Inactive && item->phase != Phase::Active) {
        return true;
    }
    completeItem(state(), *item);
    changed = true;
    return true;
}

bool objectiveFail(const std::string &id, bool &changed, std::string &error) {
    changed = false;
    if (!requireLive(error)) {
        return false;
    }
    Item *item = findItem(id);
    if (!item) {
        error = "unknown_objective: " + id;
        return false;
    }
    if (item->phase != Phase::Inactive && item->phase != Phase::Active) {
        return true;
    }
    item->phase = Phase::Failed;
    postObjectiveEvent("objective.failed", item->id, static_cast<float>(item->progress));
    changed = true;
    settle(state());
    return true;
}

bool objectiveProgress(const std::string &id, int amount, bool &changed, std::string &error) {
    changed = false;
    if (!requireLive(error)) {
        return false;
    }
    Item *item = findItem(id);
    if (!item) {
        error = "unknown_objective: " + id;
        return false;
    }
    if (amount < 1) {
        error = "objective_progress_invalid_amount";
        return false;
    }
    if (item->phase != Phase::Active) {
        return true; // progress is only counted while active
    }
    item->progress = static_cast<int>(
        (std::min)(static_cast<std::int64_t>(item->count),
                   static_cast<std::int64_t>(item->progress) + amount));
    changed = true;
    postObjectiveEvent("objective.progressed", item->id, static_cast<float>(item->progress));
    if (item->progress >= item->count) {
        completeItem(state(), *item);
    } else {
        state().dirty = true;
    }
    return true;
}

bool objectiveReset(const std::string &id, std::string &error) {
    if (!requireLive(error)) {
        return false;
    }
    State &s = state();
    if (id.empty()) {
        resetRuntime(s);
        settle(s);
        return true;
    }
    Item *item = findItem(id);
    if (!item) {
        error = "unknown_objective: " + id;
        return false;
    }
    item->phase = Phase::Inactive;
    item->progress = 0;
    s.completed_posted = false;
    settle(s);
    return true;
}

bool checkpointSet(const std::string &id, std::string &error) {
    if (!requireLive(error)) {
        return false;
    }
    return setActiveCheckpoint(state(), id, error);
}

std::optional<CheckpointPose> activeCheckpointPose(SceneData &scene) {
    const State &s = state();
    if (s.active_checkpoint.empty()) {
        return std::nullopt;
    }
    const Checkpoint *cp = findCheckpoint(s.active_checkpoint);
    if (!cp) {
        return std::nullopt;
    }
    Vec3 world(0.0f);
    if (!resolveCheckpointPosition(scene, *cp, world)) {
        return std::nullopt;
    }
    CheckpointPose pose;
    pose.id = cp->id;
    pose.position = world;
    pose.yaw_deg = cp->yaw_deg;
    return pose;
}

bool checkpointRespawnPlayer(SceneData &scene, std::string &error) {
    const auto pose = activeCheckpointPose(scene);
    if (!pose) {
        error = "no_active_checkpoint";
        return false;
    }
    auto &controller = AppRuntime::characterController();
    if (!controller.ready()) {
        error = "character_controller_not_ready";
        return false;
    }
    controller.teleport(pose->position);
    // Same facing convention as entity.respawn (GameCombat.cpp): yaw_deg in the controller's yaw.
    controller.setYawPitch(pose->yaw_deg * 0.01745329252f, 0.0f);
    return true;
}

void objectivesReset() {
    State &s = state();
    resetRuntime(s);
    if (liveSession()) {
        settle(s);
    }
}

void registerObjectivesGameModule(ModuleRegistry &registry) {
    std::string error;
    for (const char *type : {"objective.activated", "objective.progressed", "objective.completed",
                             "objective.failed", "objectives.completed", "checkpoint.reached"}) {
        if (!registry.registerEventType(type, kModule, error)) {
            SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
        }
    }

    registerObjectiveAction(
        registry, "objective.activate", ActionKind::IdOnly,
        [](ActionContext &context, std::string &err) {
            bool changed = false;
            return objectiveActivate(resolveActionId(context), changed, err);
        });
    registerObjectiveAction(
        registry, "objective.complete", ActionKind::IdOnly,
        [](ActionContext &context, std::string &err) {
            bool changed = false;
            return objectiveComplete(resolveActionId(context), changed, err);
        });
    registerObjectiveAction(
        registry, "objective.fail", ActionKind::IdOnly,
        [](ActionContext &context, std::string &err) {
            bool changed = false;
            return objectiveFail(resolveActionId(context), changed, err);
        });
    registerObjectiveAction(
        registry, "objective.progress", ActionKind::IdAmount,
        [](ActionContext &context, std::string &err) {
            bool changed = false;
            const auto &a = context.command.action;
            const auto amount = a.find("amount");
            const int n = (amount != a.end() && amount->is_number())
                              ? static_cast<int>(amount->get<double>())
                              : 1;
            return objectiveProgress(resolveActionId(context), n, changed, err);
        });
    registerObjectiveAction(
        registry, "objective.reset", ActionKind::IdOptional,
        [](ActionContext &context, std::string &err) {
            return objectiveReset(resolveActionId(context), err);
        });
    registerObjectiveAction(
        registry, "checkpoint.set", ActionKind::IdOnly,
        [](ActionContext &context, std::string &err) {
            return checkpointSet(resolveActionId(context), err);
        });
    registerObjectiveAction(
        registry, "checkpoint.respawn", ActionKind::NoArgs,
        [](ActionContext &context, std::string &err) {
            return checkpointRespawnPlayer(context.scene, err);
        });

    ModuleHooks hooks;
    hooks.module = kModule;
    hooks.display_name = "Objectives";
    hooks.description = "Authored objectives with dependencies and progress, and checkpoints "
                        "that move the player respawn point.";
    hooks.auto_enable_design_keys = {"objectives"};
    hooks.optional = false;
    hooks.before_project_open = [] { dropAll(); };
    hooks.live_tick = [](SceneData &scene, float dt) { tickObjectives(scene, dt); };
    hooks.design_save = [](const std::string &, const std::string &) -> nlohmann::json {
        nlohmann::json authored = objectivesAuthored();
        if (authored.is_null()) {
            return nlohmann::json();
        }
        return nlohmann::json{{"objectives", std::move(authored)}};
    };
    hooks.design_apply = [](SceneData &, const nlohmann::json &design,
                            const std::function<void(const std::string &)> &note) {
        const auto it = design.find("objectives");
        if (it == design.end() || it->is_null()) {
            dropAll();
            return;
        }
        std::string parse_error;
        if (!objectivesConfigure(*it, parse_error)) {
            dropAll();
            note("objectives: " + parse_error);
        }
    };
    hooks.design_reset = [](bool) { dropAll(); };
    hooks.playtest_start = [](SceneData &) {
        State &s = state();
        resetRuntime(s);
        settle(s);
    };
    hooks.playtest_stop = [](SceneData &) {
        State &s = state();
        resetRuntime(s);
        clearPublished();
    };
    hooks.playtest_status = [](SceneData &) { return objectivesStatus(); };
    if (!registry.registerHooks(std::move(hooks), error)) {
        SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
    }
}

} // namespace Game
