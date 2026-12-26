#include "Game/GameFlow.h"
#include "Game/InventoryHost.h"

#include "Api/RtApiProject.h"
#include "Core/RuntimeProjectHost.h"
#include "Game/GameBlackboard.h"
#include "Game/GameDesign.h"
#include "Game/GameEvents.h"
#include "Game/GameIdentity.h"
#include "Game/HudCanvas.h"
#include "../LiveWorld/LedgerIO.h"
#include "Vec3.h"

#include <SDL.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

namespace fs = std::filesystem;

namespace Game {

namespace {
constexpr std::size_t kMaxTraceFramesLimit = 20000;
constexpr std::size_t kMaxTraceEventsPerFrame = 64;
constexpr std::size_t kMaxTraceRulesPerFrame = 64;

struct FlowState {
    std::mutex mutex;
    std::optional<SceneLoadRequest> pending;
    nlohmann::json spawn_override; // null or [x,y,z], consumed by the controller setup
    bool keep_persistent = false;
    std::string resume_scene;
};

FlowState &flow() {
    static FlowState state;
    return state;
}

std::string utf8(const fs::path &path) {
    return AppRuntime::projectPathToUtf8(path);
}

fs::path fromUtf8(const std::string &text) {
    return AppRuntime::projectPathFromUtf8(text);
}

std::string utcTimestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm parts{};
#ifdef _WIN32
    gmtime_s(&parts, &now);
#else
    gmtime_r(&now, &parts);
#endif
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &parts);
    return buffer;
}

// Game identity: the project file stem reduced to a safe folder name.
std::string legacyGameIdentity() {
    std::string id = utf8(fromUtf8(rtapi::currentProjectPath()).stem());
    for (char &c : id) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) c = '_';
    }
    if (id.size() > 48) id.resize(48);
    return id.empty() ? std::string("game") : id;
}

bool savesDirectory(fs::path &out, std::string &error) {
    const auto id = progressGameId();
    const auto title = id.empty() ? legacyGameIdentity() : "game-" + id;
#ifdef RT_PLAYER
    const char *organization = "RayTrophi";
#else
    const char *organization = id.empty() ? "RayTrophi" : "RayTrophi Studio";
#endif
    char *pref = SDL_GetPrefPath(organization, title.c_str());
    if (!pref) {
        error = "progress_dir_unavailable";
        return false;
    }
    const std::string base = pref;
    SDL_free(pref);
    std::error_code ec;
    out = fromUtf8(base) / "saves";
    fs::create_directories(out, ec);
    if (ec) {
        error = "progress_dir_create_failed: " + ec.message();
        return false;
    }
    return true;
}

bool sameFile(const std::string &a, const std::string &b) {
    if (a.empty() || b.empty()) return false;
    std::error_code ec1, ec2;
    const auto ca = fs::weakly_canonical(fromUtf8(a), ec1);
    const auto cb = fs::weakly_canonical(fromUtf8(b), ec2);
    if (ec1 || ec2) return a == b;
    return ca == cb;
}

bool parseVec3Json(const nlohmann::json &value, float out[3]) {
    if (!value.is_array() || value.size() != 3) return false;
    for (int i = 0; i < 3; ++i) {
        if (!value[i].is_number()) return false;
        const double v = value[i].get<double>();
        if (!std::isfinite(v) || std::abs(v) > 1e7) return false;
        out[i] = static_cast<float>(v);
    }
    return true;
}

bool restorePersistent(const nlohmann::json &values, bool replace, std::string &error) {
    auto staged = blackboard();
    if (replace) {
        staged.clearScope("persistent");
    }
    if (!staged.configureFromJson({{"persistent", values}}, error)) {
        return false;
    }
    blackboard() = std::move(staged);
    return true;
}
} // namespace

// ---------------------------------------------------------------------------
// PlaytestTrace
// ---------------------------------------------------------------------------

PlaytestTrace &trace() {
    static PlaytestTrace instance;
    return instance;
}

bool PlaytestTrace::active_flag() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return active_;
}

bool PlaytestTrace::start(int max_frames, std::string &error) {
    if (max_frames < 1 || static_cast<std::size_t>(max_frames) > kMaxTraceFramesLimit) {
        error = "trace_max_frames_out_of_range";
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    active_ = true;
    max_frames_ = static_cast<std::size_t>(max_frames);
    frames_.clear();
    pending_ = TraceFrame{};
    next_seq_ = 0;
    dropped_total_ = 0;
    have_last_pos_ = false;
    return true;
}

void PlaytestTrace::stop() {
    std::lock_guard<std::mutex> lock(mutex_);
    active_ = false;
    pending_ = TraceFrame{};
}

nlohmann::json PlaytestTrace::status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    nlohmann::json out = nlohmann::json::object();
    out["active"] = active_;
    out["max_frames"] = max_frames_;
    out["buffered"] = frames_.size();
    out["next_cursor"] = next_seq_;
    out["first_cursor"] = frames_.empty() ? next_seq_ : frames_.front().seq;
    out["dropped_total"] = dropped_total_;
    return out;
}

nlohmann::json PlaytestTrace::read(std::uint64_t since, int limit) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::uint64_t first = frames_.empty() ? next_seq_ : frames_.front().seq;
    std::uint64_t dropped = 0;
    if (since < first) {
        dropped = first - since;
        since = first;
    }
    if (since > next_seq_) since = next_seq_;
    const std::size_t cap = static_cast<std::size_t>((std::max)(limit, 1));
    nlohmann::json records = nlohmann::json::array();
    std::uint64_t cursor = since;
    for (const auto &frame : frames_) {
        if (frame.seq < since) continue;
        if (records.size() >= cap) break;
        nlohmann::json item = nlohmann::json::object();
        item["frame"] = frame.seq;
        item["t"] = frame.time_s;
        item["dt"] = frame.dt;
        if (frame.has_player) {
            item["player"] = {
                {"pos", {frame.player_pos[0], frame.player_pos[1], frame.player_pos[2]}},
                {"vel", {frame.player_vel[0], frame.player_vel[1], frame.player_vel[2]}}};
        }
        item["input"] = {{"virtual_active", frame.virtual_input_active}};
        item["events"] = frame.events;
        item["rules"] = frame.rules;
        item["rejected"] = frame.rejected;
        if (!frame.notes.empty()) item["notes"] = frame.notes;
        records.push_back(std::move(item));
        cursor = frame.seq + 1;
    }
    nlohmann::json out = nlohmann::json::object();
    out["records"] = std::move(records);
    out["count"] = out["records"].size();
    out["cursor"] = cursor;
    out["dropped"] = dropped;
    out["active"] = active_;
    return out;
}

void PlaytestTrace::recordEvent(const Event &event) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active_ || pending_.events.size() >= kMaxTraceEventsPerFrame) return;
    pending_.events.push_back(
        {{"type", event.type}, {"target", event.target}, {"other", event.other}});
}

void PlaytestTrace::recordRule(const std::string &rule_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active_ || pending_.rules.size() >= kMaxTraceRulesPerFrame) return;
    pending_.rules.push_back(rule_id);
}

void PlaytestTrace::recordRejected(const std::string &rule_id, const std::string &reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active_ || pending_.rejected.size() >= kMaxTraceRulesPerFrame) return;
    pending_.rejected.push_back({{"rule", rule_id}, {"reason", reason}});
}

void PlaytestTrace::recordNote(const std::string &note) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active_ || pending_.notes.size() >= 16) return;
    pending_.notes.push_back(note);
}

void PlaytestTrace::endFrame(double time_s, double dt, const Vec3 *player_feet,
                             bool virtual_input_active) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active_) return;
    TraceFrame frame = std::move(pending_);
    pending_ = TraceFrame{};
    frame.seq = next_seq_++;
    frame.time_s = time_s;
    frame.dt = dt;
    frame.virtual_input_active = virtual_input_active;
    if (player_feet) {
        frame.has_player = true;
        frame.player_pos[0] = player_feet->x;
        frame.player_pos[1] = player_feet->y;
        frame.player_pos[2] = player_feet->z;
        // Velocity is the finite difference of the traced positions; the
        // controller exposes no velocity reader of its own.
        if (have_last_pos_ && dt > 1e-6) {
            for (int i = 0; i < 3; ++i) {
                frame.player_vel[i] = static_cast<float>((frame.player_pos[i] - last_pos_[i]) / dt);
            }
        }
        for (int i = 0; i < 3; ++i) last_pos_[i] = frame.player_pos[i];
        have_last_pos_ = true;
    } else {
        have_last_pos_ = false;
    }
    frames_.push_back(std::move(frame));
    while (frames_.size() > max_frames_) {
        frames_.pop_front();
        ++dropped_total_;
    }
}

// ---------------------------------------------------------------------------
// Scene load queue
// ---------------------------------------------------------------------------

static bool queueSceneLoad(const std::string &path, const nlohmann::json &spawn,
                           const nlohmann::json &progress, bool replaceProgress,
                           const nlohmann::json &world,
                           nlohmann::json &output,
                           std::string &error) {
    if (path.empty() || path.size() > 1024) {
        error = "scene_load_invalid_path";
        return false;
    }
    float spawn_position[3] = {0, 0, 0};
    if (!spawn.is_null() && !parseVec3Json(spawn, spawn_position)) {
        error = "scene_load_invalid_spawn";
        return false;
    }
    fs::path resolved = fromUtf8(path);
    if (resolved.is_relative()) {
        const std::string project = rtapi::currentProjectPath();
        if (!project.empty()) {
            resolved = fromUtf8(project).parent_path() / resolved;
        }
    }
    std::error_code ec;
    resolved = fs::absolute(resolved, ec).lexically_normal();
    if (ec || !fs::is_regular_file(resolved, ec)) {
        error = "scene_load_file_not_found: " + path;
        return false;
    }
    const std::string absolute = utf8(resolved);

#ifndef RT_PLAYER
    // Studio never replaces the scene from a game rule: the author's open,
    // possibly unsaved scene would be lost. The request stays visible instead
    // (event + toast + trace note) and the real load is a Player behaviour.
    Event event;
    event.type = "scene.load_requested";
    event.target = absolute;
    postEvent(std::move(event));
    hudCanvas().pushToast("scene.load -> " + absolute + " runs in Player", 3.0);
    trace().recordNote("scene.load_requested: " + absolute);
    output = {{"deferred_in_studio", true}, {"path", absolute}};
    return true;
#else
    SceneLoadRequest request;
    request.path = absolute;
    request.spawn = spawn;
    request.progress = progress;
    request.replace_progress = replaceProgress;
    request.world = world;
    bool replaced = false;
    {
        auto &state = flow();
        std::lock_guard<std::mutex> lock(state.mutex);
        replaced = state.pending.has_value();
        state.pending = std::move(request);
    }
    trace().recordNote("scene.load queued: " + absolute);
    output = {{"queued", true}, {"path", absolute}, {"replaced_pending", replaced}};
    return true;
#endif
}

bool requestSceneLoad(const std::string &path, const nlohmann::json &spawn,
                      nlohmann::json &output, std::string &error) {
    return queueSceneLoad(path, spawn, nullptr, false, nullptr, output, error);
}

std::optional<SceneLoadRequest> takeSceneLoadRequest() {
    auto &state = flow();
    std::lock_guard<std::mutex> lock(state.mutex);
    std::optional<SceneLoadRequest> out = std::move(state.pending);
    state.pending.reset();
    return out;
}

bool sceneLoadPending() {
    auto &state = flow();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.pending.has_value();
}

void noteSceneLoadStarted(const SceneLoadRequest &request) {
    auto &state = flow();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.keep_persistent = true;
    state.spawn_override = request.spawn;
    state.resume_scene.clear();
}

void finishSceneLoad(const SceneLoadRequest &request, bool loaded) {
    if (!loaded) {
        auto &state = flow();
        std::lock_guard<std::mutex> lock(state.mutex);
        state.keep_persistent = false;
        state.spawn_override = nullptr;
        return;
    }
    if (!gameDesignPending()) {
        noteAuthoredVariablesApplied();
    }
    if (request.progress.is_object()) {
        std::string error;
        if (request.world.is_object() &&
            ((request.world.contains("living_world") && !LiveWorld::decodeLedger(request.world, error)) ||
             !restoreInventoryProgress(request.world, gameDesignPending(), error))) {
            trace().recordNote("progress_world_restore_failed: " + error);
            hudCanvas().pushToast(error, 3.0f);
        }
        if (!restorePersistent(request.progress, request.replace_progress, error)) {
            trace().recordNote("progress_restore_failed: " + error);
            hudCanvas().pushToast(error, 3.0f);
            return;
        }
        hudCanvas().closeMenu();
        if (gameDesignPending()) {
            auto &state = flow();
            std::lock_guard<std::mutex> lock(state.mutex);
            state.resume_scene = request.path;
        }
    }
}

void filterAuthoredPersistentForLoad(nlohmann::json &variables) {
    auto &state = flow();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        // One-shot: armed by noteSceneLoadStarted, cleared by the next authored
        // variables apply (with or without a variables section). No time window.
        if (!state.keep_persistent) return;
    }
    if (!variables.is_object() || !variables.contains("persistent") ||
        !variables["persistent"].is_object()) {
        return;
    }
    auto &persistent = variables["persistent"];
    for (auto it = persistent.begin(); it != persistent.end();) {
        it = blackboard().has("persistent", it.key()) ? persistent.erase(it) : std::next(it);
    }
}

void noteAuthoredVariablesApplied() {
    auto &state = flow();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.keep_persistent = false;
}

void noteSceneDesignApplied() {
    auto &state = flow();
    std::string resumeScene;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        state.keep_persistent = false;
        resumeScene = std::exchange(state.resume_scene, std::string{});
    }
    if (sameFile(resumeScene, rtapi::currentProjectPath())) {
        hudCanvas().closeMenu();
    }
}

bool takeSpawnOverride(float out_position[3]) {
    auto &state = flow();
    std::lock_guard<std::mutex> lock(state.mutex);
    const bool ok = parseVec3Json(state.spawn_override, out_position);
    state.spawn_override = nlohmann::json();
    return ok;
}

// ---------------------------------------------------------------------------
// Progress saves
// ---------------------------------------------------------------------------

namespace {

using json = nlohmann::json;
constexpr std::uintmax_t kMaxProgressBytes = 4u * 1024u * 1024u;

json readProgress(const fs::path &path) {
    std::error_code ec;
    if (fs::file_size(path, ec) > kMaxProgressBytes || ec) {
        return nullptr;
    }
    std::ifstream stream(path, std::ios::binary);
    return stream ? json::parse(stream, nullptr, false) : json();
}

bool publishProgress(const fs::path &target, const std::string &text, std::string &error) {
    if (text.size() > kMaxProgressBytes) {
        error = "progress_too_large";
        return false;
    }
    auto temp = target;
    std::random_device random;
    temp += "." + std::to_string(random()) + "." + std::to_string(random()) + ".tmp";
    bool written = false;
    {
        std::ofstream stream(temp, std::ios::binary | std::ios::trunc);
        stream.write(text.data(), static_cast<std::streamsize>(text.size()));
        stream.close();
        written = static_cast<bool>(stream);
    }
    std::error_code ec;
    if (written) {
#ifdef _WIN32
        if (MoveFileExW(temp.c_str(), target.c_str(),
                        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0) {
            return true;
        }
#else
        fs::rename(temp, target, ec);
        if (!ec) {
            return true;
        }
#endif
    }
    fs::remove(temp, ec);
    error = written ? "progress_publish_failed" : "progress_write_failed";
    return false;
}

bool validateProgress(const json &document, std::string &scene, std::string &error) {
    if (!document.is_object()) {
        error = "progress_corrupt_json";
        return false;
    }
    const auto version = document.find("version");
    if (version == document.end() || !version->is_number_integer()) {
        error = "progress_unsupported_version";
        return false;
    }
    const auto id = progressGameId();
    if (*version == 2 && !id.empty()) {
        if (!document.contains("game_id") || document["game_id"] != id ||
            !document.contains("scene_id") || !document["scene_id"].is_string()) {
            error = "progress_game_or_scene_id_invalid";
            return false;
        }
        scene = progressScenePath(document["scene_id"].get<std::string>());
        if (scene.empty()) {
            error = "progress_scene_unavailable: " + document["scene_id"].get<std::string>();
            return false;
        }
    } else if (*version == 1 && id.empty()) {
        if (document.contains("scene") && document["scene"].is_string()) {
            scene = document["scene"].get<std::string>();
        }
    } else {
        error = "progress_unsupported_version";
        return false;
    }
    if (!document.contains("persistent") || !document["persistent"].is_object()) {
        error = "progress_corrupt_persistent";
        return false;
    }
    Blackboard validation;
    return validation.configureFromJson({{"persistent", document["persistent"]}}, error);
}

} // namespace

bool validSlotName(const std::string &slot) {
    if (slot.empty() || slot.size() > 32) return false;
    for (const char c : slot) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool saveProgress(const std::string &slot, nlohmann::json &output, std::string &error) {
    if (!validSlotName(slot)) {
        error = "progress_invalid_slot";
        return false;
    }
    const auto id = progressGameId();
    const auto scene = rtapi::currentProjectPath();
    const auto sceneId = progressSceneId();
    if (!id.empty() && sceneId.empty()) {
        error = "progress_active_scene_not_in_catalog";
        return false;
    }
    fs::path dir;
    if (!savesDirectory(dir, error)) return false;

    nlohmann::json persistent = nlohmann::json::object();
    const auto snapshot = blackboard().snapshot("persistent");
    if (snapshot.contains("scopes") && snapshot["scopes"].contains("persistent")) {
        persistent = snapshot["scopes"]["persistent"];
    }
    nlohmann::json document = nlohmann::json::object();
    document["version"] = id.empty() ? 1 : 2;
    if (id.empty()) {
        document["game"] = legacyGameIdentity();
        document["scene"] = scene;
    } else {
        document["game_id"] = id;
        document["scene_id"] = sceneId;
    }
    document["saved_at"] = utcTimestamp();
    document["persistent"] = persistent;
    LiveWorld::encodeLedger(document);
    document["inventory"] = inventoryHost().save();

    const fs::path target = dir / fromUtf8(slot + ".json");
    if (!publishProgress(target, document.dump(2), error)) {
        return false;
    }
    output = {{"slot", slot}, {"path", utf8(target)}, {"version", document["version"]},
              {"variables", persistent.size()}, {"scene", scene}};
    if (!id.empty()) {
        output["game_id"] = id;
        output["scene_id"] = sceneId;
    }
    return true;
}

bool loadProgress(const std::string &slot, nlohmann::json &output, std::string &error) {
    if (!validSlotName(slot)) {
        error = "progress_invalid_slot";
        return false;
    }
    fs::path dir;
    if (!savesDirectory(dir, error)) return false;
    const fs::path file = dir / fromUtf8(slot + ".json");
    std::error_code ec;
    if (!fs::is_regular_file(file, ec)) {
        error = "progress_slot_not_found: " + slot;
        return false;
    }
    const auto document = readProgress(file);
    std::string scene;
    if (!validateProgress(document, scene, error)) {
        return false;
    }
    const auto &values = document["persistent"];
    // A save from before the living world leaves the world as the project has it.
    json world = nullptr;
    if (document.contains("living_world")) world = {{"living_world", document["living_world"]}};
    if (document.contains("inventory")) world["inventory"] = document.at("inventory");
    json sceneLoad = nullptr;
    if (!scene.empty() && !sameFile(scene, rtapi::currentProjectPath())) {
        if (!queueSceneLoad(scene, nullptr, values, document["version"] == 2, world, sceneLoad, error)) {
            return false;
        }
    } else if ((world.contains("living_world") && !LiveWorld::decodeLedger(world, error)) ||
               !restoreInventoryProgress(world, false, error) ||
               !restorePersistent(values, document["version"] == 2, error)) {
        return false;
    }
    output = {{"slot", slot}, {"variables", values.size()},
              {"saved_at", document.value("saved_at", std::string())},
              {"scene_load", sceneLoad}};
    if (document["version"] == 2) {
        output["game_id"] = document["game_id"];
        output["scene_id"] = document["scene_id"];
    }
    return true;
}

bool listProgress(nlohmann::json &output, std::string &error) {
    fs::path dir;
    if (!savesDirectory(dir, error)) return false;
    nlohmann::json slots = nlohmann::json::array();
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec) || it->path().extension() != ".json") continue;
        const std::string slot = utf8(it->path().stem());
        if (!validSlotName(slot)) continue;
        nlohmann::json item = {{"slot", slot}, {"valid", false}};
        const auto document = readProgress(it->path());
        std::string scene;
        std::string slotError;
        if (validateProgress(document, scene, slotError)) {
            item["valid"] = true;
            item["version"] = document["version"];
            item["scene"] = scene;
            if (document["version"] == 2) {
                item["scene_id"] = document["scene_id"];
            }
            if (document.contains("saved_at") && document["saved_at"].is_string()) {
                item["saved_at"] = document["saved_at"];
            }
        } else {
            item["error"] = slotError;
        }
        slots.push_back(std::move(item));
    }
    output = {{"slots", std::move(slots)}, {"directory", utf8(dir)}};
    return true;
}

bool deleteProgress(const std::string &slot, nlohmann::json &output, std::string &error) {
    if (!validSlotName(slot)) {
        error = "progress_invalid_slot";
        return false;
    }
    fs::path dir;
    if (!savesDirectory(dir, error)) return false;
    std::error_code ec;
    const bool removed = fs::remove(dir / fromUtf8(slot + ".json"), ec);
    if (ec) {
        error = "progress_delete_failed: " + ec.message();
        return false;
    }
    if (!removed) {
        error = "progress_slot_not_found: " + slot;
        return false;
    }
    output = {{"slot", slot}, {"deleted", true}};
    return true;
}

} // namespace Game
