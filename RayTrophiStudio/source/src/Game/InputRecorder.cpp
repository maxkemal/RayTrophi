// Player input recording and replay (module "game.input_record"). See Game/InputRecorder.h.
//
// Capture point: PlayerCharacterController::tick, right after the controller resolved the
// tick's movement input (keyboard + touch + pad + virtual) and before the fixed-step motor runs.
// Replay feeds the frames back through the controller's virtual-input queue (the channel of
// game.input_inject), one frame per controller tick, replacing whatever was queued.

#include "Game/InputRecorder.h"

#include "Core/PlayerCharacterController.h"
#include "Core/PlayerInputBindings.h"
#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameEvents.h"
#include "Game/GameModule.h"
#include "Vec3.h"
#include "globals.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <utility>

namespace Game {

// Defined in GameRuntime.cpp.
double runtimeClockSeconds();

namespace {

using json = nlohmann::json;
using AppRuntime::PlayerInputAction;

constexpr const char *kModule = "game.input_record";
constexpr const char *kFormat = "rt_input_recording";
constexpr int kVersion = 1;
constexpr std::size_t kMaxReportedMismatches = 64;
constexpr std::size_t kMaxEntitiesPerCheckpoint = 64;

constexpr std::uint32_t bit(PlayerInputAction action) {
    return 1u << static_cast<unsigned>(action);
}

struct Frame {
    std::uint64_t tick = 0;
    double time_s = 0.0;
    float dt = 0.0f;
    float move[2] = {0.0f, 0.0f};
    float look[2] = {0.0f, 0.0f};
    std::uint32_t buttons = 0;
    float lean = 0.0f;
};

struct Checkpoint {
    std::uint64_t tick = 0;
    double time_s = 0.0;
    json data = json::object();
};

struct Recording {
    std::string scene;
    std::string created;
    double tick_rate_hint = 0.0;
    std::string profile_hash;
    std::vector<std::string> watch;
    int checkpoint_every = 30;
    std::vector<Frame> frames;
    std::vector<Checkpoint> checkpoints;
};

struct State {
    std::mutex mutex;
    // Recording.
    bool recording = false;
    std::uint64_t max_ticks = 0;
    Recording rec; // the in-memory recording (being written or finished)
    bool has_rec = false;
    // Replay.
    bool replaying = false;
    bool replay_finished = false;
    bool aborted = false;
    Recording replay_rec;
    InputReplayOptions replay_opts;
    std::size_t replay_idx = 0;
    std::size_t replay_cp = 0; // next unchecked checkpoint
    std::uint64_t checked = 0;
    double max_position_error_m = 0.0;
    double max_angle_error_rad = 0.0;
    std::int64_t first_divergent_tick = -1;
    std::uint64_t mismatched_total = 0;
    json mismatched = json::array();
    bool profile_hash_mismatch = false;
};

State &state() {
    static State s;
    return s;
}

std::atomic<bool> g_recording{false};
std::atomic<bool> g_replaying{false};

// Notes from look()/request*() between two controller ticks. Own mutex: those are called from
// inside the tick, never while State::mutex is held.
struct Pending {
    std::mutex mutex;
    float look[2] = {0.0f, 0.0f};
    std::uint32_t pressed = 0;
};
Pending &pending() {
    static Pending p;
    return p;
}

void clearPending() {
    auto &p = pending();
    std::lock_guard<std::mutex> lock(p.mutex);
    p.look[0] = p.look[1] = 0.0f;
    p.pressed = 0;
}

// ---------------------------------------------------------------- small helpers

bool asNumber(const json &j, double &out) {
    if (!j.is_number()) {
        return false;
    }
    out = j.get<double>();
    return std::isfinite(out);
}

bool asVec3(const json &j, double out[3]) {
    if (!j.is_array() || j.size() != 3) {
        return false;
    }
    for (std::size_t i = 0; i < 3; ++i) {
        if (!asNumber(j[i], out[i])) {
            return false;
        }
    }
    return true;
}

std::string hashHex(const std::string &text) {
    std::uint64_t h = 1469598103934665603ull;
    for (const unsigned char c : text) {
        h ^= c;
        h *= 1099511628211ull;
    }
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

std::string profileHash(const AppRuntime::PlayerCharacterController &controller) {
    return hashHex(AppRuntime::characterControllerConfigJson(controller.config()).dump());
}

std::string utcTimestamp() {
    std::time_t now = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &now);
#else
    gmtime_r(&now, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

void splitWatch(const std::string &spec, std::string &scope, std::string &name) {
    const auto colon = spec.find(':');
    if (colon == std::string::npos) {
        scope = "scene";
        name = spec;
    } else {
        scope = spec.substr(0, colon);
        name = spec.substr(colon + 1);
    }
}

void postInputEvent(const char *type, float value) {
    Event event;
    event.type = type;
    event.target = "player";
    event.value = value;
    event.time_s = runtimeClockSeconds();
    postEvent(std::move(event));
}

double sumDt(const std::vector<Frame> &frames) {
    double total = 0.0;
    for (const auto &f : frames) {
        total += f.dt;
    }
    return total;
}

// Controller + entity + Blackboard state at one tick. Read-only on every system it touches.
json captureCheckpoint(const AppRuntime::PlayerCharacterController &controller,
                       const std::vector<std::string> &watch) {
    json data = json::object();
    const json status = controller.virtualInputStatus();
    for (const char *key : {"position", "velocity", "yaw", "pitch", "on_ground"}) {
        const auto it = status.find(key);
        if (it != status.end()) {
            data[key] = *it;
        }
    }
    json entities = json::object();
    const json snap = components().snapshot();
    const auto ents = snap.find("entities");
    if (ents != snap.end() && ents->is_object()) {
        std::size_t count = 0;
        for (auto it = ents->begin(); it != ents->end() && count < kMaxEntitiesPerCheckpoint;
             ++it) {
            const EntityRecord *record = components().find(it.key());
            if (!record) {
                continue;
            }
            json e = json::object();
            if (record->health.enabled) {
                e["health"] = record->health.current;
                e["dead"] = record->health.dead;
            }
            if (!record->resources.empty()) {
                json res = json::object();
                for (const auto &r : record->resources) {
                    res[r.first] = r.second.current;
                }
                e["res"] = std::move(res);
            }
            if (!e.empty()) {
                entities[it.key()] = std::move(e);
                ++count;
            }
        }
    }
    if (!entities.empty()) {
        data["entities"] = std::move(entities);
    }
    if (!watch.empty()) {
        json bb = json::object();
        for (const auto &spec : watch) {
            std::string scope, name;
            splitWatch(spec, scope, name);
            const auto value = blackboard().get(scope, name);
            bb[spec] = value ? Blackboard::valueToJson(*value) : json(nullptr);
        }
        data["bb"] = std::move(bb);
    }
    return data;
}

// Every comparable key except the position, as "key" -> value.
void flatten(const json &data, std::map<std::string, json> &out) {
    if (!data.is_object()) {
        return;
    }
    for (const char *key : {"yaw", "pitch", "on_ground"}) {
        const auto it = data.find(key);
        if (it != data.end()) {
            out[key] = *it;
        }
    }
    const auto ents = data.find("entities");
    if (ents != data.end() && ents->is_object()) {
        for (auto e = ents->begin(); e != ents->end(); ++e) {
            if (!e->is_object()) {
                continue;
            }
            for (const char *key : {"health", "dead"}) {
                const auto it = e->find(key);
                if (it != e->end()) {
                    out["entity:" + e.key() + ":" + key] = *it;
                }
            }
            const auto res = e->find("res");
            if (res != e->end() && res->is_object()) {
                for (auto r = res->begin(); r != res->end(); ++r) {
                    out["entity:" + e.key() + ":res:" + r.key()] = *r;
                }
            }
        }
    }
    const auto bb = data.find("bb");
    if (bb != data.end() && bb->is_object()) {
        for (auto b = bb->begin(); b != bb->end(); ++b) {
            out["bb:" + b.key()] = *b;
        }
    }
}

double angleDiff(double a, double b) {
    return std::abs(std::atan2(std::sin(a - b), std::cos(a - b)));
}

void addMismatch(State &s, std::uint64_t tick, const std::string &key, const json &recorded,
                 const json &actual, double error = -1.0) {
    ++s.mismatched_total;
    if (s.first_divergent_tick < 0) {
        s.first_divergent_tick = static_cast<std::int64_t>(tick);
    }
    if (s.mismatched.size() < kMaxReportedMismatches) {
        json m = {{"tick", tick}, {"key", key}, {"recorded", recorded}, {"actual", actual}};
        if (error >= 0.0) {
            m["error"] = error;
        }
        s.mismatched.push_back(std::move(m));
    }
}

// Compares one recorded checkpoint with the live state. Caller holds the state mutex.
void compareCheckpoint(State &s, const Checkpoint &recorded, const json &actual) {
    ++s.checked;
    double rp[3] = {}, ap[3] = {};
    const auto rpos = recorded.data.find("position");
    const auto apos = actual.find("position");
    if (rpos != recorded.data.end() && asVec3(*rpos, rp)) {
        if (apos != actual.end() && asVec3(*apos, ap)) {
            const double dx = rp[0] - ap[0], dy = rp[1] - ap[1], dz = rp[2] - ap[2];
            const double err = std::sqrt(dx * dx + dy * dy + dz * dz);
            s.max_position_error_m = (std::max)(s.max_position_error_m, err);
            if (err > s.replay_opts.position_tolerance_m) {
                addMismatch(s, recorded.tick, "position", *rpos, *apos, err);
            }
        } else {
            addMismatch(s, recorded.tick, "position", *rpos, json(nullptr));
        }
    }
    std::map<std::string, json> rec_flat, act_flat;
    flatten(recorded.data, rec_flat);
    flatten(actual, act_flat);
    for (const auto &kv : rec_flat) {
        const auto found = act_flat.find(kv.first);
        const json actual_value = found == act_flat.end() ? json(nullptr) : found->second;
        double a = 0.0, b = 0.0;
        const bool numeric = asNumber(kv.second, a) && asNumber(actual_value, b);
        if (kv.first == "yaw" || kv.first == "pitch") {
            if (!numeric) {
                addMismatch(s, recorded.tick, kv.first, kv.second, actual_value);
                continue;
            }
            const double err = angleDiff(a, b);
            s.max_angle_error_rad = (std::max)(s.max_angle_error_rad, err);
            if (err > s.replay_opts.angle_tolerance_rad) {
                addMismatch(s, recorded.tick, kv.first, kv.second, actual_value, err);
            }
        } else if (numeric) {
            if (std::abs(a - b) > 1e-3 + 1e-4 * std::abs(a)) {
                addMismatch(s, recorded.tick, kv.first, kv.second, actual_value, std::abs(a - b));
            }
        } else if (kv.second != actual_value) {
            addMismatch(s, recorded.tick, kv.first, kv.second, actual_value);
        }
    }
}

json replayReport(const State &s) {
    return {
        {"active", s.replaying},
        {"finished", s.replay_finished},
        {"aborted", s.aborted},
        {"tick", s.replay_idx},
        {"frames_total", s.replay_rec.frames.size()},
        {"checked", s.checked},
        {"max_position_error_m", s.max_position_error_m},
        {"max_angle_error_rad", s.max_angle_error_rad},
        {"first_divergent_tick",
         s.first_divergent_tick < 0 ? json(nullptr) : json(s.first_divergent_tick)},
        {"mismatched_total", s.mismatched_total},
        {"mismatched", s.mismatched},
        {"position_tolerance_m", s.replay_opts.position_tolerance_m},
        {"angle_tolerance_rad", s.replay_opts.angle_tolerance_rad},
        {"use_recorded_dt", s.replay_opts.use_recorded_dt},
        {"profile_hash_mismatch", s.profile_hash_mismatch},
        {"diverged", s.mismatched_total > 0},
    };
}

// Ends the replay (caller holds the mutex). `controller` may be null.
void endReplayLocked(State &s, AppRuntime::PlayerCharacterController *controller,
                     bool aborted) {
    s.replaying = false;
    s.replay_finished = !aborted;
    s.aborted = aborted;
    g_replaying.store(false);
    if (controller) {
        controller->clearVirtualInput();
    }
}

void stopRecordingLocked(State &s, const AppRuntime::PlayerCharacterController *controller) {
    if (!s.recording) {
        return;
    }
    s.recording = false;
    g_recording.store(false);
    const double total = sumDt(s.rec.frames);
    s.rec.tick_rate_hint = total > 0.0 ? static_cast<double>(s.rec.frames.size()) / total : 0.0;
    if (controller && controller->ready()) {
        Checkpoint cp;
        cp.tick = s.rec.frames.size();
        cp.time_s = runtimeClockSeconds();
        cp.data = captureCheckpoint(*controller, s.rec.watch);
        s.rec.checkpoints.push_back(std::move(cp));
    }
    clearPending();
    postInputEvent("input_record.stopped", static_cast<float>(s.rec.frames.size()));
}

// ------------------------------------------------------------- file format

json recordingToJson(const Recording &rec) {
    json frames = json::array();
    for (const auto &f : rec.frames) {
        frames.push_back(json::array({f.tick, f.time_s, f.dt, f.move[0], f.move[1], f.look[0],
                                      f.look[1], f.buttons, f.lean}));
    }
    json cps = json::array();
    for (const auto &c : rec.checkpoints) {
        cps.push_back({{"tick", c.tick}, {"t", c.time_s}, {"data", c.data}});
    }
    json names = json::array();
    for (const char *n : AppRuntime::playerInputActionNames) {
        names.push_back(n);
    }
    return {
        {"format", kFormat},
        {"version", kVersion},
        {"scene", rec.scene},
        {"created", rec.created},
        {"tick_rate_hint", rec.tick_rate_hint},
        {"controller_profile_hash", rec.profile_hash},
        {"checkpoint_every", rec.checkpoint_every},
        {"watch", rec.watch},
        {"frame_fields",
         json::array({"tick", "time_s", "dt", "move_x", "move_y", "look_dx", "look_dy",
                      "buttons", "lean"})},
        {"button_names", std::move(names)},
        {"frames", std::move(frames)},
        {"checkpoints", std::move(cps)},
    };
}

// Strict: every field is type-checked before any get<T>() (a json type error aborts this build).
bool parseRecording(const json &doc, Recording &out, std::string &error) {
    if (!doc.is_object()) {
        error = "recording must be a JSON object";
        return false;
    }
    const auto format = doc.find("format");
    if (format == doc.end() || !format->is_string() ||
        format->get_ref<const std::string &>() != kFormat) {
        error = std::string("not an input recording (format must be \"") + kFormat + "\")";
        return false;
    }
    const auto version = doc.find("version");
    if (version == doc.end() || !version->is_number_integer()) {
        error = "recording version missing or not an integer";
        return false;
    }
    if (version->get<std::int64_t>() != kVersion) {
        error = "unsupported recording version " + std::to_string(version->get<std::int64_t>()) +
                " (this build reads version " + std::to_string(kVersion) + ")";
        return false;
    }
    Recording rec;
    const auto text = [&](const char *key, std::string &dst) {
        const auto it = doc.find(key);
        if (it != doc.end() && it->is_string()) {
            dst = it->get<std::string>();
        }
    };
    text("scene", rec.scene);
    text("created", rec.created);
    text("controller_profile_hash", rec.profile_hash);
    if (const auto it = doc.find("tick_rate_hint"); it != doc.end()) {
        double v = 0.0;
        if (asNumber(*it, v)) {
            rec.tick_rate_hint = v;
        }
    }
    if (const auto it = doc.find("checkpoint_every");
        it != doc.end() && it->is_number_integer()) {
        rec.checkpoint_every = it->get<int>();
    }
    if (const auto it = doc.find("watch"); it != doc.end()) {
        if (!it->is_array()) {
            error = "watch must be an array of strings";
            return false;
        }
        for (const auto &w : *it) {
            if (!w.is_string()) {
                error = "watch must be an array of strings";
                return false;
            }
            rec.watch.push_back(w.get<std::string>());
        }
    }
    const auto frames = doc.find("frames");
    if (frames == doc.end() || !frames->is_array()) {
        error = "recording has no frames array";
        return false;
    }
    rec.frames.reserve(frames->size());
    std::size_t index = 0;
    for (const auto &fj : *frames) {
        double v[9] = {};
        if (!fj.is_array() || fj.size() != 9) {
            error = "frame " + std::to_string(index) + " must be an array of 9 numbers";
            return false;
        }
        for (std::size_t i = 0; i < 9; ++i) {
            if (!asNumber(fj[i], v[i])) {
                error = "frame " + std::to_string(index) + " field " + std::to_string(i) +
                        " is not a finite number";
                return false;
            }
        }
        if (v[0] != static_cast<double>(index) || v[2] < 0.0 || v[7] < 0.0 ||
            v[7] > 4294967295.0) {
            error = "frame " + std::to_string(index) +
                    " has a bad tick index, dt or button mask";
            return false;
        }
        Frame f;
        f.tick = static_cast<std::uint64_t>(v[0]);
        f.time_s = v[1];
        f.dt = static_cast<float>(v[2]);
        f.move[0] = static_cast<float>(v[3]);
        f.move[1] = static_cast<float>(v[4]);
        f.look[0] = static_cast<float>(v[5]);
        f.look[1] = static_cast<float>(v[6]);
        f.buttons = static_cast<std::uint32_t>(v[7]);
        f.lean = static_cast<float>(v[8]);
        rec.frames.push_back(f);
        ++index;
    }
    const auto cps = doc.find("checkpoints");
    if (cps != doc.end()) {
        if (!cps->is_array()) {
            error = "checkpoints must be an array";
            return false;
        }
        std::uint64_t last_tick = 0;
        for (const auto &cj : *cps) {
            if (!cj.is_object()) {
                error = "checkpoint must be an object";
                return false;
            }
            const auto tick = cj.find("tick");
            const auto time = cj.find("t");
            const auto data = cj.find("data");
            double t = 0.0;
            if (tick == cj.end() || !tick->is_number_unsigned() || time == cj.end() ||
                !asNumber(*time, t) || data == cj.end() || !data->is_object()) {
                error = "checkpoint needs unsigned tick, numeric t and object data";
                return false;
            }
            Checkpoint cp;
            cp.tick = tick->get<std::uint64_t>();
            if (cp.tick < last_tick || cp.tick > rec.frames.size()) {
                error = "checkpoint ticks must be ascending and within the frame range";
                return false;
            }
            last_tick = cp.tick;
            cp.time_s = t;
            cp.data = *data;
            rec.checkpoints.push_back(std::move(cp));
        }
    }
    out = std::move(rec);
    return true;
}

bool requirePath(const std::string &path, std::string &error) {
    if (path.empty() || path.find('\0') != std::string::npos) {
        error = "path must be a non-empty string";
        return false;
    }
    return true;
}

json recordingSummary(const Recording &rec) {
    return {{"frames", rec.frames.size()},
            {"duration_s", sumDt(rec.frames)},
            {"checkpoints", rec.checkpoints.size()},
            {"scene", rec.scene},
            {"created", rec.created},
            {"controller_profile_hash", rec.profile_hash},
            {"tick_rate_hint", rec.tick_rate_hint},
            {"watch", rec.watch}};
}

} // namespace

// ---------------------------------------------------------------- controller hooks

bool inputRecorderActive() { return g_recording.load() || g_replaying.load(); }
bool inputReplayActive() { return g_replaying.load(); }

float inputRecorderBeginTick(AppRuntime::PlayerCharacterController &controller, float dt) {
    if (!g_replaying.load()) {
        return dt;
    }
    State &s = state();
    Frame frame;
    float use_dt = dt;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        if (!s.replaying) {
            return dt;
        }
        if (s.replay_idx >= s.replay_rec.frames.size()) {
            // Past the last frame: the final checkpoint (tick == frame count) is the state the
            // controller held after the last recorded tick.
            while (s.replay_cp < s.replay_rec.checkpoints.size() &&
                   s.replay_rec.checkpoints[s.replay_cp].tick <= s.replay_idx) {
                compareCheckpoint(s, s.replay_rec.checkpoints[s.replay_cp],
                                  captureCheckpoint(controller, s.replay_rec.watch));
                ++s.replay_cp;
            }
            const float error = static_cast<float>(s.max_position_error_m);
            endReplayLocked(s, &controller, false);
            postInputEvent("input_replay.finished", error);
            return dt;
        }
        frame = s.replay_rec.frames[s.replay_idx];
        if (s.replay_opts.use_recorded_dt && frame.dt > 0.0f) {
            use_dt = frame.dt;
        }
    }
    // The mutex is released: these controller calls re-enter the note hooks.
    AppRuntime::VirtualInputCommand cmd;
    cmd.move_x = frame.move[0];
    cmd.move_y = frame.move[1];
    cmd.look_dx = frame.look[0];
    cmd.look_dy = frame.look[1];
    cmd.lean = frame.lean;
    cmd.sprint = (frame.buttons & bit(PlayerInputAction::Sprint)) != 0;
    cmd.crouch = (frame.buttons & bit(PlayerInputAction::Crouch)) != 0;
    cmd.interact = (frame.buttons & bit(PlayerInputAction::Interact)) != 0;
    cmd.fire = (frame.buttons & bit(PlayerInputAction::Fire)) != 0;
    cmd.aim = (frame.buttons & bit(PlayerInputAction::Aim)) != 0;
    cmd.reload = (frame.buttons & bit(PlayerInputAction::Reload)) != 0;
    cmd.duration_s = 0.0f; // exactly one sample: consumed by this tick
    controller.injectVirtualInput(cmd, true);
    if (frame.buttons & bit(PlayerInputAction::Jump)) {
        controller.requestJump();
    }
    return use_dt;
}

void inputRecorderResolved(const AppRuntime::PlayerCharacterController &controller,
                           const ResolvedInput &input) {
    if (!g_recording.load() && !g_replaying.load()) {
        return;
    }
    State &s = state();
    float look[2] = {0.0f, 0.0f};
    std::uint32_t pressed = 0;
    {
        auto &p = pending();
        std::lock_guard<std::mutex> lock(p.mutex);
        look[0] = p.look[0];
        look[1] = p.look[1];
        pressed = p.pressed;
        p.look[0] = p.look[1] = 0.0f;
        p.pressed = 0;
    }
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.recording) {
        Frame f;
        f.tick = s.rec.frames.size();
        f.time_s = runtimeClockSeconds();
        f.dt = input.dt;
        f.move[0] = input.move_x;
        f.move[1] = input.move_z;
        f.look[0] = look[0];
        f.look[1] = look[1];
        f.lean = input.lean;
        std::uint32_t mask = input.held_mask | pressed;
        if (input.move_z > 0.01f) mask |= bit(PlayerInputAction::Forward);
        if (input.move_z < -0.01f) mask |= bit(PlayerInputAction::Back);
        if (input.move_x < -0.01f) mask |= bit(PlayerInputAction::Left);
        if (input.move_x > 0.01f) mask |= bit(PlayerInputAction::Right);
        if (input.lean < -0.01f) mask |= bit(PlayerInputAction::LeanLeft);
        if (input.lean > 0.01f) mask |= bit(PlayerInputAction::LeanRight);
        f.buttons = mask;
        const bool due = s.rec.checkpoint_every > 0 &&
                         f.tick % static_cast<std::uint64_t>(s.rec.checkpoint_every) == 0;
        if (due) {
            Checkpoint cp;
            cp.tick = f.tick;
            cp.time_s = f.time_s;
            cp.data = captureCheckpoint(controller, s.rec.watch);
            s.rec.checkpoints.push_back(std::move(cp));
        }
        s.rec.frames.push_back(f);
        if (s.max_ticks > 0 && s.rec.frames.size() >= s.max_ticks) {
            stopRecordingLocked(s, &controller);
        }
    }
    if (s.replaying) {
        // BeginTick consumed frame replay_idx this tick; its checkpoint is the state here.
        while (s.replay_cp < s.replay_rec.checkpoints.size() &&
               s.replay_rec.checkpoints[s.replay_cp].tick == s.replay_idx) {
            compareCheckpoint(s, s.replay_rec.checkpoints[s.replay_cp],
                              captureCheckpoint(controller, s.replay_rec.watch));
            ++s.replay_cp;
        }
        ++s.replay_idx;
    }
}

void inputRecorderNoteLook(float dx, float dy) {
    if (!g_recording.load()) {
        return;
    }
    auto &p = pending();
    std::lock_guard<std::mutex> lock(p.mutex);
    p.look[0] += dx;
    p.look[1] += dy;
}

void inputRecorderNotePress(int action_index) {
    if (!g_recording.load() || action_index < 0 || action_index > 31) {
        return;
    }
    auto &p = pending();
    std::lock_guard<std::mutex> lock(p.mutex);
    p.pressed |= (1u << static_cast<unsigned>(action_index));
}

// ---------------------------------------------------------------- API

bool inputRecordStart(const InputRecordStartOptions &options, std::string &error) {
    auto &controller = AppRuntime::characterController();
    if (!controller.ready()) {
        error = "character controller is not ready";
        return false;
    }
    if (options.checkpoint_every < 0) {
        error = "checkpoint_every must be >= 0";
        return false;
    }
    for (const auto &w : options.watch) {
        std::string scope, name;
        splitWatch(w, scope, name);
        if (!Blackboard::isValidScope(scope) || !Blackboard::isValidName(name)) {
            error = "watch entries must be \"scope:name\" Blackboard keys, got: " + w;
            return false;
        }
    }
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.replaying) {
        error = "a replay is running; stop it first";
        return false;
    }
    if (s.recording) {
        error = "already recording";
        return false;
    }
    clearPending();
    s.rec = Recording{};
    s.rec.scene = options.scene;
    s.rec.created = utcTimestamp();
    s.rec.profile_hash = profileHash(controller);
    s.rec.watch = options.watch;
    s.rec.checkpoint_every = options.checkpoint_every;
    s.max_ticks = options.max_ticks;
    s.has_rec = true;
    s.recording = true;
    g_recording.store(true);
    postInputEvent("input_record.started", 0.0f);
    return true;
}

bool inputRecordStop(json &output, std::string &error) {
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.recording) {
        error = "not recording";
        return false;
    }
    stopRecordingLocked(s, &AppRuntime::characterController());
    output = recordingSummary(s.rec);
    output["recording"] = false;
    return true;
}

json inputRecordStatus() {
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return {{"recording", s.recording},
            {"has_recording", s.has_rec},
            {"frames", s.rec.frames.size()},
            {"duration_s", sumDt(s.rec.frames)},
            {"checkpoints", s.rec.checkpoints.size()},
            {"checkpoint_every", s.rec.checkpoint_every},
            {"watch", s.rec.watch},
            {"replaying", s.replaying},
            {"last_replay", replayReport(s)}};
}

bool inputRecordSave(const std::string &path, json &output, std::string &error) {
    if (!requirePath(path, error)) {
        return false;
    }
    State &s = state();
    json doc;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        if (!s.has_rec || s.rec.frames.empty()) {
            error = "no recording in memory (record or load one first)";
            return false;
        }
        if (s.recording) {
            error = "stop the recording before saving it";
            return false;
        }
        doc = recordingToJson(s.rec);
        output = recordingSummary(s.rec);
    }
    std::error_code ec;
    const std::filesystem::path file(path);
    if (file.has_parent_path()) {
        std::filesystem::create_directories(file.parent_path(), ec);
    }
    std::ofstream stream(file, std::ios::binary | std::ios::trunc);
    if (!stream) {
        error = "cannot open for writing: " + path;
        return false;
    }
    stream << doc.dump();
    stream.close();
    if (!stream) {
        error = "write failed: " + path;
        return false;
    }
    output["path"] = path;
    return true;
}

bool inputRecordingValidate(const json &document, std::string &error) {
    Recording scratch;
    return parseRecording(document, scratch, error);
}

bool inputRecordLoad(const std::string &path, json &output, std::string &error) {
    if (!requirePath(path, error)) {
        return false;
    }
    std::ifstream stream(std::filesystem::path(path), std::ios::binary);
    if (!stream) {
        error = "cannot open recording: " + path;
        return false;
    }
    const std::string text((std::istreambuf_iterator<char>(stream)),
                           std::istreambuf_iterator<char>());
    const json doc = json::parse(text, nullptr, false);
    if (doc.is_discarded()) {
        error = "recording is not valid JSON: " + path;
        return false;
    }
    Recording rec;
    if (!parseRecording(doc, rec, error)) {
        return false;
    }
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.recording || s.replaying) {
        error = "stop the running recording/replay before loading";
        return false;
    }
    s.rec = std::move(rec);
    s.has_rec = true;
    output = recordingSummary(s.rec);
    output["path"] = path;
    return true;
}

bool inputReplayStart(const InputReplayOptions &options, json &output, std::string &error) {
    auto &controller = AppRuntime::characterController();
    if (!controller.ready()) {
        error = "character controller is not ready";
        return false;
    }
    if (!std::isfinite(options.position_tolerance_m) || options.position_tolerance_m < 0.0 ||
        !std::isfinite(options.angle_tolerance_rad) || options.angle_tolerance_rad < 0.0) {
        error = "tolerances must be finite and >= 0";
        return false;
    }
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.recording) {
        error = "stop the recording before replaying";
        return false;
    }
    if (s.replaying) {
        error = "a replay is already running";
        return false;
    }
    if (!s.has_rec || s.rec.frames.empty()) {
        error = "no recording in memory (record or load one first)";
        return false;
    }
    if (options.align_start) {
        double p[3] = {};
        bool found = false;
        if (!s.rec.checkpoints.empty()) {
            const auto pos = s.rec.checkpoints[0].data.find("position");
            found = pos != s.rec.checkpoints[0].data.end() && asVec3(*pos, p);
        }
        if (!found) {
            error = "align_start needs a recorded checkpoint with a position";
            return false;
        }
        if (!controller.teleport(Vec3(static_cast<float>(p[0]), static_cast<float>(p[1]),
                                      static_cast<float>(p[2])))) {
            error = "could not teleport the player to the recorded start";
            return false;
        }
    }
    s.replay_rec = s.rec;
    s.replay_opts = options;
    s.replay_idx = 0;
    s.replay_cp = 0;
    s.checked = 0;
    s.max_position_error_m = 0.0;
    s.max_angle_error_rad = 0.0;
    s.first_divergent_tick = -1;
    s.mismatched_total = 0;
    s.mismatched = json::array();
    s.replay_finished = false;
    s.aborted = false;
    s.profile_hash_mismatch =
        !s.rec.profile_hash.empty() && s.rec.profile_hash != profileHash(controller);
    s.replaying = true;
    controller.clearVirtualInput();
    g_replaying.store(true);
    output = replayReport(s);
    return true;
}

bool inputReplayStop(json &output, std::string &error) {
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.replaying) {
        error = "no replay is running";
        return false;
    }
    endReplayLocked(s, &AppRuntime::characterController(), true);
    output = replayReport(s);
    return true;
}

json inputReplayStatus() {
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return replayReport(s);
}

// ---------------------------------------------------------------- module

void registerInputRecorderGameModule(ModuleRegistry &registry) {
    std::string error;
    for (const char *type :
         {"input_record.started", "input_record.stopped", "input_replay.finished"}) {
        if (!registry.registerEventType(type, kModule, error)) {
            SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
        }
    }
    ModuleHooks hooks;
    hooks.module = kModule;
    hooks.display_name = "Input Record";
    hooks.description = "Player input recording and replay with checkpoint divergence reports.";
    hooks.optional = false;
    hooks.before_project_open = [] {
        State &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.recording) {
            s.recording = false;
            g_recording.store(false);
        }
        if (s.replaying) {
            s.replaying = false;
            s.aborted = true;
            g_replaying.store(false);
        }
    };
    hooks.playtest_stop = [](SceneData &) {
        State &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.replaying) {
            endReplayLocked(s, &AppRuntime::characterController(), true);
        }
    };
    hooks.playtest_status = [](SceneData &) { return inputRecordStatus(); };
    if (!registry.registerHooks(std::move(hooks), error)) {
        SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
    }
}

} // namespace Game
