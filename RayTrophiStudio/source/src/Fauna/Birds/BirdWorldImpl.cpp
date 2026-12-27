#include "../SpeciesRemap.h"
#include "Fauna/BirdWorld.h"
#include "../ModelSpec.h"
#include "LiveWorld/EntityKey.h"
#include "json.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace Fauna::Birds {
namespace {

using Json = nlohmann::json;

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kStepHz = 10.0f;
constexpr float kDt = 1.0f / kStepHz;
constexpr uint32_t kBirdSnapMagic = 0x44524942u; // "BIRD"
constexpr uint32_t kBirdSnapVersion = 4u;
constexpr uint32_t kFlockSize = 12u;

template <typename T>
void writePod(std::vector<uint8_t>& buf, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template <typename T>
bool readPod(std::span<const uint8_t> data, size_t& off, T& out) {
    if (off + sizeof(T) > data.size()) {
        return false;
    }
    std::memcpy(&out, data.data() + off, sizeof(T));
    off += sizeof(T);
    return true;
}

bool readFloat(const Json& obj, const char* key, float& out, float lo, float hi,
               std::string& error, const char* prefix = "") {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number()) {
        error = std::string(prefix) + key + ": expected a number";
        return false;
    }
    const double d = it->get<double>();
    if (!std::isfinite(d) || d < lo || d > hi) {
        error = std::string(prefix) + key + ": value out of range";
        return false;
    }
    out = static_cast<float>(d);
    return true;
}

bool readRgb(const Json& obj, const char* key, Vec3& out, std::string& error) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_array() || it->size() != 3) {
        error = std::string("look.") + key + ": expected 3-number RGB array";
        return false;
    }
    float c[3] = {};
    for (int i = 0; i < 3; ++i) {
        if (!(*it)[i].is_number()) {
            error = std::string("look.") + key + ": expected numbers";
            return false;
        }
        const double d = (*it)[i].get<double>();
        if (!std::isfinite(d) || d < 0.0 || d > 10.0) {
            error = std::string("look.") + key + ": color out of range";
            return false;
        }
        c[i] = static_cast<float>(d);
    }
    out = Vec3(c[0], c[1], c[2]);
    return true;
}

struct BirdSpecies {
    std::string id;
    std::string name;
    uint64_t source_id = 0;
    bool enabled = true;
    float catalogDensity = 1;
    bool solitary = false;
    bool gliders = false;
    bool nocturnal = false;
    bool waterfowl = false;
    float glide_ratio = 8.f;
    float glide_s = 0.f;
    float wind_sway = 0.f;
    unsigned beats_min = 6;
    unsigned beats_max = 12;
    unsigned group_size = kFlockSize;
    bool thermal = false;
    bool hunter = false;
    bool mob = false;
    float cruise_mps = 8.0f;
    float flap_hz = 6.0f;
    float flight_alt_m = 14.0f;
    float flee_dist_m = 12.0f;
    BirdLook look;
    ModelSpec model_spec;

    BirdSpeciesInfo toInfo() const {
        BirdSpeciesInfo info{id, name, enabled, solitary, gliders, look};
        if (model_spec.present) info.modelSpec = std::make_shared<ModelSpec>(model_spec);
        return info;
    }
};

bool parseBirdSpecies(const std::string& text, BirdSpecies& out, std::string& error) {
    const Json root = Json::parse(text, nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
        error = "json: expected object";
        return false;
    }
    if (!root.contains("id") || !root["id"].is_string() || root["id"].get<std::string>().empty()) {
        error = "id: expected non-empty string";
        return false;
    }
    if (!root.contains("name") || !root["name"].is_string()) {
        error = "name: expected string";
        return false;
    }
    BirdSpecies sp;
    sp.id = root["id"].get<std::string>();
    sp.name = root["name"].get<std::string>();
    sp.source_id = LiveWorld::sourceId(sp.id);
    if (root.contains("catalog_density") &&
        !readFloat(root, "catalog_density", sp.catalogDensity, 0.f, 10.f, error)) {
        return false;
    }
    if (root.contains("enabled")) {
        if (!root["enabled"].is_boolean()) {
            error = "enabled: expected boolean";
            return false;
        }
        sp.enabled = root["enabled"].get<bool>();
    }
    if (root.contains("solitary")) {
        if (!root["solitary"].is_boolean()) {
            error = "solitary: expected boolean";
            return false;
        }
        sp.solitary = root["solitary"].get<bool>();
    }
    if (root.contains("gliders")) {
        if (!root["gliders"].is_boolean()) {
            error = "gliders: expected boolean";
            return false;
        }
        sp.gliders = root["gliders"].get<bool>();
    }
    if (root.contains("nocturnal")) {
        if (!root["nocturnal"].is_boolean()) {
            error = "nocturnal: expected boolean";
            return false;
        }
        sp.nocturnal = root["nocturnal"].get<bool>();
    }
    if (root.contains("waterfowl")) {
        if (!root["waterfowl"].is_boolean()) {
            error = "waterfowl: expected boolean";
            return false;
        }
        sp.waterfowl = root["waterfowl"].get<bool>();
    }
    if (!readFloat(root, "cruise_mps", sp.cruise_mps, 1.0f, 50.0f, error) ||
        !readFloat(root, "flap_hz", sp.flap_hz, 0.5f, 30.0f, error) ||
        !readFloat(root, "flight_alt_m", sp.flight_alt_m, 2.0f, 200.0f, error) ||
        !readFloat(root, "flee_dist_m", sp.flee_dist_m, 1.0f, 100.0f, error)) {
        return false;
    }
    if (!root.contains("look") || !root["look"].is_object()) {
        error = "look: expected object";
        return false;
    }
    const Json& lk = root["look"];
    if (!readRgb(lk, "body_color", sp.look.body_color, error) ||
        !readRgb(lk, "wing_color", sp.look.wing_color, error) ||
        !readRgb(lk, "belly_color", sp.look.belly_color, error) ||
        !readFloat(lk, "body_length_m", sp.look.body_length_m, 0.05f, 3.0f, error, "look.") ||
        !readFloat(lk, "wingspan_m", sp.look.wingspan_m, 0.1f, 5.0f, error, "look.") ||
        !readFloat(lk, "wing_width_m", sp.look.wing_width_m, 0.02f, 2.0f, error, "look.") ||
        !readFloat(lk, "tail_length_m", sp.look.tail_length_m, 0.01f, 2.0f, error, "look.") ||
        !readFloat(lk, "beak_length_m", sp.look.beak_length_m, 0.005f, 0.5f, error, "look.")) {
        return false;
    }
    auto optional = [&](const char* key, float& value, float lo, float hi) {
        return !root.contains(key) || readFloat(root, key, value, lo, hi, error);
    };
    auto count = [&](const char* key, unsigned& value, unsigned limit) {
        if (!root.contains(key)) return true;
        if (!root[key].is_number_unsigned() || root[key] < 1 || root[key] > limit) {
            error = std::string(key) + ": invalid count";
            return false;
        }
        value = root[key].get<unsigned>();
        return true;
    };
    auto flag = [&](const char* key, bool& value) {
        if (!root.contains(key)) return true;
        if (!root[key].is_boolean()) {
            error = std::string(key) + ": expected boolean";
            return false;
        }
        value = root[key].get<bool>();
        return true;
    };
    if (!optional("glide_ratio", sp.glide_ratio, 1.f, 50.f) ||
        !optional("glide_s", sp.glide_s, 0.f, 60.f) ||
        !optional("wind_sway", sp.wind_sway, 0.f, 2.f) ||
        !count("beats_min", sp.beats_min, 60) || !count("beats_max", sp.beats_max, 60) ||
        !count("group_size", sp.group_size, kFlockSize) || !flag("thermal", sp.thermal) ||
        !flag("hunter", sp.hunter) || !flag("mob", sp.mob)) {
        return false;
    }
    if (sp.beats_min > sp.beats_max) {
        error = "beats_min exceeds beats_max";
        return false;
    }
    if (!parseOptionalModelSpec(root, sp.model_spec, error)) {
        return false;
    }
    out = std::move(sp);
    return true;
}

class BirdWorldImpl final : public BirdWorld {
  public:
    bool setSpecies(const std::string& json_text, std::string& error) override {
        BirdSpecies sp;
        if (!parseBirdSpecies(json_text, sp, error)) {
            return false;
        }
        auto it = std::find_if(species_.begin(), species_.end(),
                               [&](const BirdSpecies& s) { return s.id == sp.id; });
        if (it != species_.end()) {
            *it = std::move(sp);
        } else {
            species_.push_back(std::move(sp));
        }
        needs_rebuild_ = true;
        return true;
    }

    std::vector<BirdSpeciesInfo> species() const override {
        std::vector<BirdSpeciesInfo> out;
        out.reserve(species_.size());
        for (const auto& s : species_) {
            out.push_back(s.toInfo());
        }
        return out;
    }

    void configure(const BirdSettings& settings) override {
        if (settings.seed != settings_.seed) birds_.clear();
        settings_ = settings;
        needs_rebuild_ = true;
    }

    BirdSettings settings() const override { return settings_; }

    void advance(const BirdInput& input) override {
        stats_ = {};
        if (!settings_.enabled || species_.empty()) {
            poses_.clear();
            return;
        }
        const int64_t target_step =
            static_cast<int64_t>(std::floor(input.clock.seconds * kStepHz + 1e-9));
        alpha_ = static_cast<float>(std::clamp(input.clock.seconds * kStepHz - double(target_step), 0.0, 1.0));
        const auto& filter = input.spawnFilter;
        if (filter.revision != habitat_revision_) {
            habitat_revision_ = filter.revision;
            if (filter.allows) {
                std::erase_if(birds_, [&](const auto& body) {
                    const auto& sp = species_[body.pose.species];
                    auto allowed = [&](const Vec3& at) {
                        return filter.allows(sp.id.c_str(), at.x, at.z, filter.user);
                    };
                    const Vec3 at = body.previous.at + (body.pose.at - body.previous.at) * alpha_;
                    return !allowed(body.pose.at) || !allowed(at) || !allowed(body.home);
                });
            }
            needs_rebuild_ = true;
        }
        if (!has_step_ || needs_rebuild_ || input.clock.jumped || target_step < current_step_) {
            rebuild(input, target_step);
            return;
        }
        const int64_t due = std::min<int64_t>(target_step - current_step_, 20);
        stats_.steps = static_cast<uint32_t>(std::max<int64_t>(0, due));
        for (int64_t s = 0; s < due; ++s) {
            stepOnce(input, current_step_ + s + 1);
        }
        current_step_ = target_step;
        syncPoses();
        updateStats();
    }

    std::span<const BirdPose> poses() const override { return poses_; }
    BirdStats stats() const override { return stats_; }

    std::string settingsJson() const override {
        Json j;
        j["enabled"] = settings_.enabled;
        j["seed"] = settings_.seed;
        j["density"] = settings_.density;
        j["active_radius_m"] = settings_.active_radius_m;
        j["max_birds"] = settings_.max_birds;
        return j.dump();
    }

    bool applySettingsJson(const std::string& json_text, std::string& error) override {
        const Json root = Json::parse(json_text, nullptr, false);
        if (root.is_discarded() || !root.is_object()) {
            error = "json: expected object";
            return false;
        }
        BirdSettings next = settings_;
        for (auto it = root.begin(); it != root.end(); ++it) {
            const std::string& k = it.key();
            if (k == "enabled") {
                if (!it->is_boolean()) {
                    error = "enabled: expected boolean";
                    return false;
                }
                next.enabled = it->get<bool>();
            } else if (k == "seed") {
                if (!it->is_number_unsigned() && !it->is_number_integer()) {
                    error = "seed: expected integer";
                    return false;
                }
                const int64_t s = it->is_number_unsigned()
                                      ? static_cast<int64_t>(it->get<uint64_t>())
                                      : it->get<int64_t>();
                if (s < 0) {
                    error = "seed: must be non-negative";
                    return false;
                }
                next.seed = static_cast<uint64_t>(s);
            } else if (k == "density") {
                if (!readFloat(root, "density", next.density, 0.0f, 10.0f, error)) {
                    return false;
                }
            } else if (k == "active_radius_m") {
                if (!readFloat(root, "active_radius_m", next.active_radius_m, 10.0f, 5000.0f, error)) {
                    return false;
                }
            } else if (k == "max_birds") {
                if (!it->is_number_unsigned() && !it->is_number_integer()) {
                    error = "max_birds: expected integer";
                    return false;
                }
                const int64_t m = it->get<int64_t>();
                if (m < 0 || m > 2000) {
                    error = "max_birds: out of range [0, 2000]";
                    return false;
                }
                next.max_birds = static_cast<uint32_t>(m);
            } else {
                error = k + ": unknown field";
                return false;
            }
        }
        configure(next);
        error.clear();
        return true;
    }

    std::vector<uint8_t> saveState() const override {
        std::vector<uint8_t> buf;
        buf.reserve(64 + birds_.size() * 96);
        writePod(buf, kBirdSnapMagic);
        writePod(buf, kBirdSnapVersion);
        writePod(buf, settings_.enabled);
        writePod(buf, settings_.seed);
        writePod(buf, settings_.density);
        writePod(buf, settings_.active_radius_m);
        writePod(buf, settings_.max_birds);
        writePod(buf, has_step_);
        writePod(buf, needs_rebuild_);
        writePod(buf, current_step_);
        const uint32_t sc = static_cast<uint32_t>(species_.size());
        writePod(buf, sc);
        for (const BirdSpecies& sp : species_) {
            const uint32_t n = static_cast<uint32_t>(sp.id.size());
            writePod(buf, n);
            buf.insert(buf.end(), sp.id.begin(), sp.id.end());
        }
        const uint32_t bc = static_cast<uint32_t>(birds_.size());
        writePod(buf, bc);
        for (const Bird& b : birds_) {
            writePod(buf, b.pose.key.source);
            writePod(buf, b.pose.key.cell.x);
            writePod(buf, b.pose.key.cell.z);
            writePod(buf, b.pose.key.candidate);
            writePod(buf, b.pose.flock);
            writePod(buf, b.pose.at);
            writePod(buf, b.pose.yaw);
            writePod(buf, b.pose.pitch);
            writePod(buf, b.pose.roll);
            writePod(buf, b.pose.wing_phase);
            writePod(buf, b.pose.wing_fold);
            writePod(buf, b.pose.flap_power);
            writePod(buf, b.pose.tail_fan);
            writePod(buf, b.pose.legs_down);
            writePod(buf, b.pose.head_yaw);
            writePod(buf, b.pose.head_pitch);
            writePod(buf, b.beats);
            writePod(buf, b.launch);
            writePod(buf, b.travel);
            writePod(buf, b.cooldown);
            writePod(buf, b.chase);
            writePod(buf, b.target.source);
            writePod(buf, b.target.cell.x);
            writePod(buf, b.target.cell.z);
            writePod(buf, b.target.candidate);
            writePod(buf, b.destination);
            writePod(buf, b.alarm);
            writePod(buf, b.alarmTime);
            writePod(buf, b.pose.speed_mps);
            writePod(buf, b.pose.species);
            const uint8_t st = static_cast<uint8_t>(b.pose.state);
            writePod(buf, st);
            writePod(buf, b.perch_index);
            writePod(buf, b.timer);
            writePod(buf, b.home);
            writePod(buf, b.vel);
            writePod(buf, b.escapeTicks);
            writePod(buf, b.pose.action);
        }
        return buf;
    }

    bool loadState(std::span<const uint8_t> state) override {
        size_t off = 0;
        uint32_t magic = 0;
        uint32_t ver = 0;
        if (!readPod(state, off, magic) || !readPod(state, off, ver) ||
            magic != kBirdSnapMagic || ver != kBirdSnapVersion) {
            return false;
        }
        BirdSettings ns;
        bool nh = false;
        bool nr = false;
        int64_t nstep = 0;
        if (!readPod(state, off, ns.enabled) || !readPod(state, off, ns.seed) ||
            !readPod(state, off, ns.density) || !readPod(state, off, ns.active_radius_m) ||
            !readPod(state, off, ns.max_birds) || !readPod(state, off, nh) ||
            !readPod(state, off, nr) || !readPod(state, off, nstep)) {
            return false;
        }
        SpeciesRemap remap(species_);
        uint32_t sc = 0;
        if (!readPod(state, off, sc) || sc > 65536u) {
            return false;
        }
        for (uint32_t i = 0; i < sc; ++i) {
            uint32_t n = 0;
            if (!readPod(state, off, n) || off + n > state.size()) {
                return false;
            }
            std::string id(reinterpret_cast<const char*>(state.data() + off), n);
            off += n;
            if (!remap.append(id)) {
                return false;
            }
        }
        uint32_t bc = 0;
        if (!readPod(state, off, bc) || bc > 2000u) {
            return false;
        }
        std::vector<Bird> next_birds(bc);
        for (Bird& b : next_birds) {
            uint8_t st = 0;
            if (!readPod(state, off, b.pose.key.source) ||
                !readPod(state, off, b.pose.key.cell.x) ||
                !readPod(state, off, b.pose.key.cell.z) ||
                !readPod(state, off, b.pose.key.candidate) ||
                !readPod(state, off, b.pose.flock) || !readPod(state, off, b.pose.at) ||
                !readPod(state, off, b.pose.yaw) || !readPod(state, off, b.pose.pitch) ||
                !readPod(state, off, b.pose.roll) || !readPod(state, off, b.pose.wing_phase) ||
                !readPod(state, off, b.pose.wing_fold) ||
                !readPod(state, off, b.pose.flap_power) ||
                !readPod(state, off, b.pose.tail_fan) ||
                !readPod(state, off, b.pose.legs_down) ||
                !readPod(state, off, b.pose.head_yaw) ||
                !readPod(state, off, b.pose.head_pitch) ||
                !readPod(state, off, b.beats) ||
                !readPod(state, off, b.launch) ||
                !readPod(state, off, b.travel) ||
                !readPod(state, off, b.cooldown) ||
                !readPod(state, off, b.chase) ||
                !readPod(state, off, b.target.source) ||
                !readPod(state, off, b.target.cell.x) ||
                !readPod(state, off, b.target.cell.z) ||
                !readPod(state, off, b.target.candidate) ||
                !readPod(state, off, b.destination) ||
                !readPod(state, off, b.alarm) ||
                !readPod(state, off, b.alarmTime) ||
                !readPod(state, off, b.pose.speed_mps) ||
                !readPod(state, off, b.pose.species) || !readPod(state, off, st) ||
                !readPod(state, off, b.perch_index) || !readPod(state, off, b.timer) ||
                !readPod(state, off, b.home) || !readPod(state, off, b.vel)) {
                return false;
            }
            if (b.pose.species >= sc || st >= static_cast<uint8_t>(BirdState::Count) ||
                !std::isfinite(b.beats) || !std::isfinite(b.travel) || !std::isfinite(b.chase) ||
                !(b.pose.wing_fold >= 0.f && b.pose.wing_fold <= 1.f) ||
                !(b.pose.flap_power >= 0.f && b.pose.flap_power <= 1.f)) {
                return false;
            }
            if (!readPod(state, off, b.escapeTicks) || b.escapeTicks > 10 ||
                !readPod(state, off, b.pose.action) || b.pose.action > BirdAction::Hover) {
                return false;
            }
            b.pose.state = static_cast<BirdState>(st);
        }
        if (off != state.size()) {
            return false;
        }
        remap.apply(next_birds, [](auto& row) -> uint16_t& { return row.pose.species; });
        // Density updates merge by species, then by the original candidate order.
        std::stable_sort(next_birds.begin(), next_birds.end(), [](const auto& a, const auto& b) {
            return a.pose.species < b.pose.species;
        });
        settings_ = ns;
        has_step_ = nh;
        needs_rebuild_ = nr;
        habitat_revision_ = 0;
        current_step_ = nstep;
        birds_ = std::move(next_birds);
        for (Bird& b : birds_) hold(b);
        alpha_ = 1.0f;
        perch_owner_.clear();
        syncPoses();
        updateStats();
        return true;
    }

  private:
    struct Bird {
        BirdPose pose;
        BirdPose previous;
        float beats = 0.f; // positive strokes left, negative glide seconds
        float launch = 0.f;
        float travel = 0.f;
        float cooldown = 0.f;
        float chase = 0.f;
        float phaseDelta = 0.f;
        LiveWorld::EntityKey target;
        Vec3 destination{0.f};
        Vec3 alarm{0.f};
        float alarmTime = 0.f;
        uint8_t escapeTicks = 0;
        int32_t perch_index = -1; // -1 = none
        float timer = 0.0f;       // the flock's, on every member: until it lands or leaves
        Vec3 home{0.0f, 12.0f, 0.0f}; // centre of the flock's circle; y = height above ground
        Vec3 vel{0.0f, 0.0f, 0.0f};

    };

    static void hold(Bird& b) {
        b.previous = b.pose;
        b.phaseDelta = 0.f;
    }

    static bool grounded(const Bird& b) {
        return b.pose.state == BirdState::Perched || b.pose.state == BirdState::Landing ||
               b.pose.state == BirdState::GroundFeed;
    }
    static bool lands(const BirdSpecies& sp) { return !sp.gliders || sp.nocturnal || sp.hunter; }
    static bool roosts(const BirdSpecies& sp, const LiveWorld::ClockSample& clock) {
        const bool night = clock.day_fraction < 0.22f || clock.day_fraction > 0.80f;
        return lands(sp) && (sp.nocturnal ? !night : night);
    }

    static LiveWorld::Reading groundAt(const BirdInput& input, const Vec3& at) {
        if (!input.environment) return {};
        return input.environment->sample(at, input.clock, LiveWorld::kGround).ground_y;
    }

    // Sunflower places: no two members closer than about one and a half wingspans.
    static Vec3 slotOf(const Bird& b, const BirdSpecies& sp) {
        static const auto unit = [] {
            std::array<Vec3, kFlockSize> slots{};
            for (unsigned i = 0; i < kFlockSize; ++i) {
                const float a = float(i) * 2.39996f;
                const float d = std::sqrt(float(i) + 0.5f);
                slots[i] = Vec3(std::cos(a) * d, 0.f, std::sin(a) * d);
            }
            return slots;
        }();
        return unit[b.pose.key.candidate % kFlockSize] * (1.6f * std::max(.2f, sp.look.wingspan_m));
    }

    void clearPerchGrid() {
        perch_owner_.clear();
        owned_perches_.clear();
        perch_grid_cells_.clear();
        perch_grid_ptr_ = nullptr;
        perch_grid_size_ = 0;
        perch_grid_sig_ = 0;
    }

    static uint64_t packCell(int32_t cx, int32_t cz) {
        return (uint64_t(uint32_t(cx)) << 32) | uint32_t(cz);
    }

    static int32_t cellCoord(float v) {
        return static_cast<int32_t>(std::floor(v * (1.0f / 32.0f)));
    }

    void ensurePerchGrid(std::span<const BirdPerch> perches, uint64_t sig) const {
        if (perch_grid_ptr_ == perches.data() && perch_grid_size_ == perches.size() &&
            perch_grid_sig_ == sig) {
            return;
        }
        perch_grid_cells_.clear();
        obstacleRadius_ = 0.f;
        obstacleTop_ = -1e9f;
        perch_grid_cells_.reserve(perches.size() / 8 + 16);
        for (size_t i = 0; i < perches.size(); ++i) {
            if (perches[i].radius_m > 0.f) {
                obstacleRadius_ = std::max(obstacleRadius_, perches[i].radius_m);
                obstacleTop_ = std::max(obstacleTop_, perches[i].at.y);
            }
            const uint64_t key = packCell(cellCoord(perches[i].at.x), cellCoord(perches[i].at.z));
            perch_grid_cells_[key].push_back(static_cast<int32_t>(i));
        }
        perch_grid_ptr_ = perches.data();
        perch_grid_size_ = perches.size();
        perch_grid_sig_ = sig;
    }

    template <typename Fn>
    void queryPerches(const BirdInput& input, float cx, float cz, float radius,
                      Fn&& fn) const {
        const auto perches = input.perches;
        if (perches.empty()) return;
        ensurePerchGrid(perches, input.perch_revision);
        const int32_t x0 = cellCoord(cx - radius);
        const int32_t x1 = cellCoord(cx + radius);
        const int32_t z0 = cellCoord(cz - radius);
        const int32_t z1 = cellCoord(cz + radius);
        for (int32_t gx = x0; gx <= x1; ++gx) {
            for (int32_t gz = z0; gz <= z1; ++gz) {
                const auto it = perch_grid_cells_.find(packCell(gx, gz));
                if (it == perch_grid_cells_.end()) continue;
                for (int32_t idx : it->second) {
                    fn(static_cast<size_t>(idx), perches[size_t(idx)]);
                }
            }
        }
    }

    // A new circle for the flock around the viewer, over trees when there are any.
    static bool allowedHome(const BirdInput& input, const BirdSpecies& sp, const Vec3& at) {
        const auto& filter = input.spawnFilter;
        return !filter.allows || filter.allows(sp.id.c_str(), at.x, at.z, filter.user);
    }

    Vec3 pickHome(const BirdInput& input, uint64_t flock, const BirdSpecies& sp,
                  int64_t step, const Vec3* fallback = nullptr) const {
        const LiveWorld::EntityKey key{flock, {0, 0}, 0};
        const uint32_t salt = 1000u + static_cast<uint32_t>(step & 0xffffff) * 8u;
        const float reach = std::max(30.0f, std::min(120.0f, settings_.active_radius_m * 0.6f));
        Vec3 home = input.viewer.at;
        for (uint32_t k = 0; k < 4; ++k) {
            const float a = LiveWorld::random01(settings_.seed, key, salt + k * 2) * kTwoPi;
            const float d = 20.0f + LiveWorld::random01(settings_.seed, key, salt + k * 2 + 1) * (reach - 20.0f);
            home = Vec3(input.viewer.at.x + std::cos(a) * d, 0.0f, input.viewer.at.z + std::sin(a) * d);
            if (!lands(sp) || input.perches.empty()) {
                if (allowedHome(input, sp, home)) {
                    break;
                }
                continue;
            }
            const BirdPerch* best = nullptr;
            size_t bestIdx = SIZE_MAX;
            float near_sq = 60.0f * 60.0f;
            queryPerches(input, home.x, home.z, 60.0f,
                         [&](size_t idx, const BirdPerch& perch) {
                             if (!perch.active || !allowedHome(input, sp, perch.at)) {
                                 return;
                             }
                             const float dx = perch.at.x - home.x, dz = perch.at.z - home.z;
                             const float sq = dx * dx + dz * dz;
                             if (sq < near_sq || (sq == near_sq && idx < bestIdx)) {
                                 near_sq = sq;
                                 best = &perch;
                                 bestIdx = idx;
                             }
                         });
            if (!best) continue;
            home.x = best->at.x;
            home.z = best->at.z;
            break;
        }
        if (fallback && !allowedHome(input, sp, home)) {
            return *fallback;
        }
        // Clear the trees of the circle.
        home.y = sp.flight_alt_m;
        const LiveWorld::Reading ground = groundAt(input, home);
        if (ground.known && !input.perches.empty()) {
            queryPerches(input, home.x, home.z, 40.0f,
                         [&](size_t, const BirdPerch& perch) {
                             if (!perch.active) return;
                             const float dx = perch.at.x - home.x, dz = perch.at.z - home.z;
                             if (dx * dx + dz * dz < 40.0f * 40.0f) {
                                 home.y = std::max(home.y, std::min(45.0f, perch.at.y - ground.value + 3.0f));
                             }
                         });
        }
        return home;
    }

    float flightTime(uint64_t flock, int64_t step) const {
        const LiveWorld::EntityKey key{flock, {0, 0}, 0};
        return 15.0f + 25.0f * LiveWorld::random01(settings_.seed, key, 500u + static_cast<uint32_t>(step & 0xffffff));
    }

    void takeOff(size_t first, size_t end, const Vec3& home, float seconds) {
        for (size_t i = first; i < end; ++i) {
            Bird& b = birds_[i];
            if (grounded(b)) {
                const bool airborne = b.pose.state == BirdState::Landing;
                b.pose.state = BirdState::Takeoff;
                b.launch = airborne ? 4.f : 4.5f;
                b.travel = b.beats = 0.f;
                if (!airborne) b.vel = Vec3(0.f, 2.f, 0.f);
            }
            b.perch_index = -1;
            b.escapeTicks = 0;
            b.pose.action = BirdAction::Default;
            b.home = home;
            b.timer = seconds;
        }
    }

    // Each member gets its own tree top near the circle, or a place on the ground.
    bool land(const BirdInput& input, size_t first, size_t end, int64_t step) {
        if (species_[birds_[first].pose.species].waterfowl) homeOnWater(input, first, end);
        const Vec3 home = birds_[first].home;
        std::vector<std::pair<float, int32_t>> free;
        queryPerches(input, home.x, home.z, 45.0f,
                     [&](size_t i, const BirdPerch& perch) {
                         if (!perch.active || perch_owner_[i] >= 0 ||
                             std::abs(perch.slope_deg) > 28.f ||
                             (perch.branch && perch.thickness_m <
                                 .045f * species_[birds_[first].pose.species].look.body_length_m) ||
                             !allowedHome(input, species_[birds_[first].pose.species], perch.at)) {
                             return;
                         }
                         const float dx = perch.at.x - home.x, dz = perch.at.z - home.z;
                         const float sq = dx * dx + dz * dz;
                         if (sq < 45.0f * 45.0f) free.push_back({sq, static_cast<int32_t>(i)});
                     });
        // Scatter layers can publish distinct keys for the same physical support.
        const size_t want = std::min(free.size(), end - first);
        std::partial_sort(free.begin(), free.begin() + want, free.end());
        const LiveWorld::EntityKey key{birds_[first].pose.flock, {0, 0}, 0};
        const float rest = 12.0f + 28.0f * LiveWorld::random01(settings_.seed, key, 700u + static_cast<uint32_t>(step & 0xffffff));
        size_t nextFree = 0;
        bool any = false;
        for (size_t i = first; i < end; ++i) {
            Bird& b = birds_[i];
            const BirdSpecies& sp = species_[b.pose.species];
            b.timer = rest;
            while (nextFree < want) {
                const auto& candidate = input.perches[free[nextFree].second];
                bool taken = false;
                queryPerches(input, candidate.at.x, candidate.at.z, .1f,
                    [&](size_t index, const BirdPerch& other) {
                        if (perch_owner_[index] >= 0 && (other.at - candidate.at).length() < .1f) {
                            taken = true;
                        }
                    });
                if (!taken && obstacle(input, candidate.at, candidate.at) <= candidate.at.y) break;
                ++nextFree;
            }
            if (!sp.waterfowl && nextFree < want) {
                b.perch_index = free[nextFree++].second;
                perch_owner_[size_t(b.perch_index)] = static_cast<int32_t>(i);
                owned_perches_.push_back(b.perch_index);
            } else {
                Vec3 at = home + slotOf(b, sp);
                const float angle = float(b.pose.key.candidate) * 2.39996f;
                for (int n = 0; n < 6 && obstacle(input, at, at) > -1e8f; ++n) {
                    at = at + Vec3(std::cos(angle), 0.f, std::sin(angle)) * 4.f;
                }
                if (!allowedHome(input, sp, at) || !groundAt(input, at).known ||
                    obstacle(input, at, at) > -1e8f) continue;
                b.home = at - slotOf(b, sp);
            }
            b.launch = 0.f;
            b.pose.state = BirdState::Landing;
            any = true;
        }
        return any;
    }

    // Where a landing bird is going. False: its tree is gone.
    bool landingSpot(const BirdInput& input, const Bird& b, const BirdSpecies& sp, Vec3& out) const {
        if (b.perch_index >= 0) {
            if (size_t(b.perch_index) >= input.perches.size() || !input.perches[b.perch_index].active)
                return false;
            out = input.perches[b.perch_index].at;
            return allowedHome(input, sp, out);
        }
        out = b.home + slotOf(b, sp);
        const LiveWorld::Reading ground = groundAt(input, out);
        out.y = ground.value + (sp.model_spec.present ? 0.f : 0.35f * sp.look.body_length_m);
        if (sp.waterfowl && sp.model_spec.present && onWater(input, out)) out.y -= floatDepth(sp);
        return ground.known && allowedHome(input, sp, out);
    }

    void settle(Bird& b, const Vec3& at) {
        b.pose.at = at;
        b.pose.state = b.perch_index >= 0 ? BirdState::Perched : BirdState::GroundFeed;
        b.pose.speed_mps = b.pose.roll = 0.f;
        b.pose.legs_down = 1.f;
        b.pose.action = BirdAction::Touchdown;
        b.pose.flap_power = 0.f;
        b.vel = Vec3(0.0f, 0.0f, 0.0f);
    }

    void markOwners(const BirdInput& input) {
        if (input.perches.empty() && perch_owner_.empty()) return;
        if (perch_owner_.size() != input.perches.size()) {
            perch_owner_.assign(input.perches.size(), -1);
            owned_perches_.clear();
        } else {
            for (int32_t idx : owned_perches_) {
                if (idx >= 0 && size_t(idx) < perch_owner_.size()) {
                    perch_owner_[size_t(idx)] = -1;
                }
            }
            owned_perches_.clear();
        }
        for (size_t i = 0; i < birds_.size(); ++i) {
            const int32_t p = birds_[i].perch_index;
            if (p >= 0 && size_t(p) < perch_owner_.size()) {
                perch_owner_[size_t(p)] = static_cast<int32_t>(i);
                owned_perches_.push_back(p);
            }
        }
    }

    void rebuild(const BirdInput& input, int64_t target_step) {
        // A settings change keeps the living birds; a clock jump does not.
        std::vector<Bird> previous;
        if (needs_rebuild_ && !input.clock.jumped && target_step >= current_step_) previous.swap(birds_);
        birds_.clear();
        const uint32_t cap = std::min<uint32_t>(settings_.max_birds, 2000u);
        size_t cursor = 0;
        for (uint16_t si = 0; si < static_cast<uint16_t>(species_.size()) && birds_.size() < cap; ++si) {
            const BirdSpecies& sp = species_[si];
            while (cursor < previous.size() && previous[cursor].pose.species < si) ++cursor;
            if (!sp.enabled || !(settings_.density > 0.0f) || sp.catalogDensity == 0) {
                continue;
            }
            const uint32_t baseCount = sp.solitary
                ? std::clamp(static_cast<uint32_t>(std::ceil(4.0f * settings_.density)), 1u, 4u)
                : std::max(8u, static_cast<uint32_t>(24.0f * settings_.density));
            const auto count = static_cast<uint32_t>(std::lround(baseCount * sp.catalogDensity));
            const uint32_t size = sp.solitary ? 1u : sp.group_size;
            Vec3 home;
            for (uint32_t i = 0; i < count && birds_.size() < cap; ++i) {
                const LiveWorld::EntityKey key{sp.source_id, {static_cast<int32_t>(i % 16), 0}, i};
                const uint64_t flock = LiveWorld::mix(sp.source_id ^ settings_.seed ^ (uint64_t(i / size + 1) << 32));
                const bool joined = !birds_.empty() && birds_.back().pose.flock == flock;
                if (cursor < previous.size() && previous[cursor].pose.key == key) {
                    birds_.push_back(previous[cursor++]);
                    home = birds_.back().home;
                    continue;
                }
                if (!joined) home = pickHome(input, flock, sp, target_step);
                if (input.spawnFilter.allows &&
                    !input.spawnFilter.allows(sp.id.c_str(), home.x, home.z, input.spawnFilter.user)) {
                    continue;
                }
                Bird b;
                b.pose.key = key;
                b.pose.flock = flock;
                b.pose.species = si;
                b.home = home;
                b.timer = joined ? birds_.back().timer : flightTime(flock, target_step);
                b.pose.state = sp.gliders ? BirdState::Glide : BirdState::FlockFlight;
                b.pose.wing_fold = b.pose.legs_down = 0.f;
                b.pose.flap_power = sp.gliders ? 0.f : 1.f;
                b.pose.speed_mps = sp.cruise_mps;
                b.pose.wing_phase = sp.gliders ? 0.0f : LiveWorld::random01(settings_.seed, key, 5) * kTwoPi;
                place(input, b, sp, target_step);
                if (!allowedHome(input, sp, b.pose.at)) {
                    continue;
                }
                birds_.push_back(b);
            }
        }
        markOwners(input);
        // Those that rest at this hour are already home.
        eachFlock([&](size_t first, size_t end) {
            const BirdSpecies& sp = species_[birds_[first].pose.species];
            if (!roosts(sp, input.clock) || grounded(birds_[first]) || !land(input, first, end, target_step)) return;
            for (size_t i = first; i < end; ++i) {
                Vec3 spot;
                if (birds_[i].pose.state != BirdState::Landing) continue;
                if (landingSpot(input, birds_[i], sp, spot)) {
                    settle(birds_[i], spot);
                    birds_[i].pose.wing_fold = 1.f;
                }
                hold(birds_[i]);
            }
        });
        syncPoses();
        current_step_ = target_step;
        has_step_ = true;
        needs_rebuild_ = false;
        updateStats();
    }

    template <class Fn>
    void eachFlock(Fn&& fn) {
        for (size_t first = 0; first < birds_.size();) {
            size_t end = first + 1;
            while (end < birds_.size() && birds_[end].pose.flock == birds_[first].pose.flock) ++end;
            fn(first, end);
            first = end;
        }
    }

    // The point the flock follows: a circle around its home.
    Vec3 guideOf(const Bird& b, const BirdSpecies& sp, int64_t step, Vec3& velocity) const {
        const LiveWorld::EntityKey key{b.pose.flock, {0, 0}, 0};
        const float radius = (sp.gliders ? 30.0f : 18.0f) + 14.0f * LiveWorld::random01(settings_.seed, key, 11);
        const float side = LiveWorld::random01(settings_.seed, key, 12) < 0.5f ? -1.0f : 1.0f;
        const double turn = std::fmod(double(step) * kDt * sp.cruise_mps / radius, double(kTwoPi));
        const float a = LiveWorld::random01(settings_.seed, key, 13) * kTwoPi + side * static_cast<float>(turn);
        velocity = Vec3(-std::sin(a), 0.0f, std::cos(a)) * (side * sp.cruise_mps);
        return Vec3(b.home.x + std::cos(a) * radius, 0.0f, b.home.z + std::sin(a) * radius);
    }

    float layerOf(const Bird& b, const BirdSpecies& sp) const {
        return b.home.y + (LiveWorld::random01(settings_.seed, b.pose.key, 3) - 0.5f) * 3.0f * sp.look.wingspan_m;
    }

    void place(const BirdInput& input, Bird& b, const BirdSpecies& sp, int64_t step) const {
        b.pose.at = guideOf(b, sp, step, b.vel) + slotOf(b, sp);
        b.pose.at.y = groundAt(input, b.pose.at).valueOr(0.0f) + layerOf(b, sp);
        b.pose.at.y = std::max(b.pose.at.y, obstacle(input, b.pose.at, b.pose.at) + 1.f);
        b.pose.yaw = std::atan2(b.vel.x, b.vel.z);
        hold(b);
        if (b.pose.state == BirdState::FlockFlight) b.phaseDelta = kTwoPi * sp.flap_hz * kDt;
    }

    void stepOnce(const BirdInput& input, int64_t step) {
        if (!input.perches.empty()) ensurePerchGrid(input.perches, input.perch_revision);
        predators_.clear();
        if (std::any_of(species_.begin(), species_.end(), [](const auto& s) {
                return s.hunter && s.enabled;
            })) {
            for (const Bird& b : birds_) {
                if (species_[b.pose.species].hunter && !grounded(b)) {
                    predators_.push_back(b.pose.at);
                }
            }
        }
        markOwners(input);
        eachFlock([&](size_t first, size_t end) {
            const BirdSpecies& sp = species_[birds_[first].pose.species];
            const uint64_t flock = birds_[first].pose.flock;
            const bool roost = roosts(sp, input.clock);
            bool down = false;
            for (size_t i = first; i < end; ++i) {
                hold(birds_[i]);
                birds_[i].timer -= kDt;
                down |= grounded(birds_[i]);
            }
            const float away = std::hypot(birds_[first].pose.at.x - input.viewer.at.x,
                                          birds_[first].pose.at.z - input.viewer.at.z);
            bool startled = false;
            Vec3 danger(0.f);
            for (const Threat& t : input.threats) {
                const float reach = sp.flee_dist_m + t.radius;
                for (size_t i = first; down && !startled && i < end; ++i) {
                    startled = grounded(birds_[i]) && (birds_[i].pose.at - t.at).length() < reach;
                    if (startled) danger = t.at;
                }
            }
            // Keep the flock together. A ground threat triggers a short look, two
            // escape hops, then takeoff, even if the threat is no longer sampled.
            if (startled && sp.model_spec.runStride > 0 && !birds_[first].escapeTicks) {
                for (size_t i = first; i < end; ++i) {
                    auto& b = birds_[i];
                    b.escapeTicks = 10;
                    const auto delta = b.pose.at - danger;
                    if (b.pose.state == BirdState::GroundFeed) {
                        b.pose.yaw = std::atan2(delta.x, delta.z);
                    }
                }
            }
            const bool departing = birds_[first].escapeTicks == 1;
            if (birds_[first].escapeTicks > 1) {
                startled = false;
                for (size_t i = first; i < end; ++i) --birds_[i].escapeTicks;
            }
            if (away > std::max(80.0f, settings_.active_radius_m)) {
                // The viewer moved on: follow, or start again near it when too far to be seen.
                const Vec3 home = pickHome(input, flock, sp, step, &birds_[first].home);
                takeOff(first, end, home, flightTime(flock, step));
                if (away > 1.5f * std::max(80.0f, settings_.active_radius_m))
                    for (size_t i = first; i < end; ++i) place(input, birds_[i], sp, step);
            } else if (startled || departing ||
                       (down && !roost && !birds_[first].escapeTicks && birds_[first].timer <= 0.0f)) {
                const Vec3 home = pickHome(input, flock, sp, step, &birds_[first].home);
                takeOff(first, end, home, flightTime(flock, step));
            } else if (!down && birds_[first].timer <= 0.0f && !(lands(sp) && land(input, first, end, step))) {
                const Vec3 home = pickHome(input, flock, sp, step, &birds_[first].home);
                takeOff(first, end, home, flightTime(flock, step));
            } else if (!down && roost) {
                // Bedtime: finish the circle soon.
                for (size_t i = first; i < end; ++i) birds_[i].timer = std::min(birds_[i].timer, 5.0f);
            }
            Vec3 drift;
            const Vec3 guide = guideOf(birds_[first], sp, step, drift);
            const auto* prey = sp.hunter ? targetOf(input, birds_[first], step) : nullptr;
            if (prey && grounded(birds_[first])) {
                takeOff(first, end, birds_[first].home, flightTime(flock, step));
            }
            if (!sp.hunter && !predators_.empty()) {
                for (const auto& at : predators_) {
                    if ((at - birds_[first].pose.at).length() > sp.flee_dist_m + 25.f) continue;
                    if (grounded(birds_[first])) {
                        takeOff(first, end, birds_[first].home, flightTime(flock, step));
                    }
                    for (size_t i = first; i < end; ++i) {
                        auto& member = birds_[i];
                        member.alarm = at;
                        member.alarmTime = 2.f;
                        member.timer = std::max(member.timer, 3.f);
                    }
                    break;
                }
            }
            // Distant, settled formations can share the guide's tangent and bank.
            // Rejoin individually after a disturbance, never snap back to a slot.
            const bool cheap = away > 35.f && sp.glide_s == 0.f && !sp.gliders &&
                               !down && !prey && predators_.empty();
            const float tangent = cheap ? std::atan2(drift.x, drift.z) : 0.f;
            for (size_t i = first; i < end; ++i) {
                if (cheap && cruise(input, birds_[i], sp, guide, drift, tangent)) continue;
                stepBird(input, birds_[i], sp, guide, drift, prey, step, i - first,
                         birds_[first].previous.at);
            }
        });
    }

    float obstacle(const BirdInput& input, const Vec3& a, const Vec3& b) const {
        if (input.perches.empty()) return -1e9f;
        ensurePerchGrid(input.perches, input.perch_revision);
        if (obstacleRadius_ <= 0.f || std::min(a.y, b.y) > obstacleTop_ + 1.f) {
            return -1e9f;
        }
        const float dx = b.x - a.x, dz = b.z - a.z;
        const float length2 = std::max(1e-6f, dx * dx + dz * dz);
        float top = -1e9f;
        queryPerches(input, a.x, a.z, obstacleRadius_ + std::sqrt(length2),
                     [&](size_t, const BirdPerch& p) {
            if (!p.active || p.radius_m <= 0.f || p.at.y <= top) return;
            const float x = p.at.x - a.x, z = p.at.z - a.z;
            const float t = std::clamp((x * dx + z * dz) / length2, 0.f, 1.f);
            const float u = x - dx * t, v = z - dz * t;
            if (u * u + v * v <= p.radius_m * p.radius_m) top = p.at.y;
        });
        return top;
    }

    static float approach(float value, float goal, float limit) {
        return value + std::clamp(goal - value, -limit, limit);
    }

    void restPose(Bird& b, int64_t step) const {
        auto& p = b.pose;
        p.wing_fold = approach(p.wing_fold, 1.f, .2f);
        p.tail_fan = approach(p.tail_fan, .12f, .18f);
        p.pitch = approach(p.pitch, 0.f, .16f);
        const auto offset = static_cast<uint32_t>(step) + p.key.candidate * 47u;
        const auto look = offset / 17u;
        const float side = LiveWorld::random01(settings_.seed, p.key, look);
        p.head_yaw = approach(p.head_yaw, 1.8f * side - .9f, .48f);
        p.head_pitch = approach(p.head_pitch, .45f * side - .25f, .18f);
        if (p.action != BirdAction::Default || p.wing_fold < .99f) return;
        if (offset % 163u < 7u) p.action = BirdAction::Ruffle;
        else if (offset % 233u < 11u) p.action = BirdAction::Preen;
    }

    const BirdPrey* targetOf(const BirdInput& input, Bird& b, int64_t step) const {
        b.cooldown = std::max(0.f, b.cooldown - kDt);
        if (b.cooldown > 0.f || roosts(species_[b.pose.species], input.clock)) return nullptr;
        if (b.target.valid()) {
            b.chase -= kDt;
            for (const auto& prey : input.prey) {
                if (prey.key == b.target && b.chase > 0.f) return &prey;
            }
            b.target = {};
            b.cooldown = 12.f;
            return nullptr;
        }
        if ((step + b.pose.key.candidate) % 20 || b.pose.state == BirdState::Landing) {
            return nullptr;
        }
        const BirdPrey* best = nullptr;
        float nearest = 65.f;
        for (const auto& prey : input.prey) {
            const float d = (prey.at - b.pose.at).length();
            if (prey.key.valid() && d < nearest && b.pose.at.y > prey.at.y + 1.f) {
                nearest = d;
                best = &prey;
            }
        }
        if (best) {
            b.target = best->key;
            b.chase = 8.f;
        }
        return best;
    }

    // Hold a local circle in rising air. Leave along a straight leg before
    // acquiring a different column. Field strength controls both lift and radius.
    bool soar(const BirdInput& input, Bird& b, const BirdSpecies& sp,
              const LiveWorld::EnvironmentSample& air, float altitude, Vec3& want) const {
        auto& p = b.pose;
        const float slope = air.slope_deg.valueOr(0.f);
        const float wind = air.wind_mps.valueOr(0.f);
        if (slope > 12.f && wind > .65f * sp.cruise_mps && input.environment) {
            const auto ahead = groundAt(input, p.at + air.wind * .5f);
            if (ahead.known && ahead.value > air.ground_y.valueOr(ahead.value) + .3f) {
                want = (b.home - p.at) * .12f;
                want.y = std::clamp((b.home.y - altitude) * .3f, -1.f, 1.f);
                p.action = BirdAction::Hover;
                p.yaw = std::atan2(-air.wind.x, -air.wind.z);
                return true;
            }
        }
        if (b.travel > 0.f) {
            b.travel -= kDt;
            want = b.destination;
            want.y = -sp.cruise_mps / sp.glide_ratio;
            if (b.travel <= 0.f) {
                b.home.x = p.at.x;
                b.home.z = p.at.z;
            }
            return true;
        }
        const float sun = air.daylight.valueOr(0.f);
        if (sun < .35f || air.rain_mm_per_h.valueOr(0.f) > .5f) return false;
        const float heat = std::clamp(sun * (.65f + slope / 55.f +
            (air.temperature_k.valueOr(293.f) - 293.f) * .02f), .15f, 1.6f);
        if (altitude >= b.home.y + 10.f) {
            Vec3 route = input.viewer.at - p.at;
            route.y = 0.f;
            if (input.habitat) {
                const auto gap = input.habitat->find(LiveWorld::Resource::Pasture,
                                                     p.at + route * .6f, 50.f, input.clock);
                if (gap.found) route = Vec3(gap.at.x - p.at.x, 0.f, gap.at.z - p.at.z);
            }
            if (route.length() < 1.f) route = Vec3(1.f, 0.f, 0.f);
            b.destination = route * (sp.cruise_mps / route.length());
            b.travel = 6.f;
            want = b.destination;
            return true;
        }
        const float radius = 18.f + 16.f * heat;
        Vec3 radial(p.at.x - b.home.x, 0.f, p.at.z - b.home.z);
        const float distance = radial.length();
        radial = distance < .1f ? Vec3(1.f, 0.f, 0.f) : radial * (1.f / distance);
        const float side = (p.flock & 1u) ? 1.f : -1.f;
        want = Vec3(-radial.z, 0.f, radial.x) * (side * sp.cruise_mps) +
               radial * std::clamp((radius - distance) * .6f, -8.f, 8.f);
        want.y = .8f + 2.f * heat;
        p.action = BirdAction::Thermal;
        return true;
    }

    static bool onWater(const BirdInput& input, const Vec3& at) {
        if (!input.environment) return false;
        const auto d = input.environment->sample(at, input.clock, LiveWorld::kWaterDistance)
                           .water_distance_m;
        return d.known && d.value <= 0.0f;
    }

    // The body floats: the feet hang below the surface.
    static float floatDepth(const BirdSpecies& sp) { return 0.22f * sp.look.body_length_m; }

    // Waterfowl rest on water when there is some near the circle; the middle beats the bank.
    void homeOnWater(const BirdInput& input, size_t first, size_t end) {
        if (!input.habitat) return;
        const Vec3 home = birds_[first].home;
        const LiveWorld::Place pond =
            input.habitat->find(LiveWorld::Resource::Water, home, 80.0f, input.clock);
        if (!pond.found) return;
        Vec3 way(pond.at.x - home.x, 0.0f, pond.at.z - home.z);
        const float len = way.length();
        way = len > 0.1f ? way * (1.0f / len) : Vec3(0.0f, 0.0f, 0.0f);
        for (const float further : {8.0f, 4.0f, 0.0f}) {
            const Vec3 spot = pond.at + way * further;
            if (!onWater(input, spot) ||
                !allowedHome(input, species_[birds_[first].pose.species], spot)) {
                continue;
            }
            for (size_t i = first; i < end; ++i) {
                birds_[i].home.x = spot.x;
                birds_[i].home.z = spot.z;
            }
            return;
        }
    }

    // Slow paddling. The bank turns the bird; it never leaves the water this way.
    void swim(const BirdInput& input, Bird& b, const BirdSpecies& sp) {
        auto& p = b.pose;
        const float speed = 0.35f;
        const float side = LiveWorld::random01(settings_.seed, p.key, 15) < 0.5f ? -1.0f : 1.0f;
        const auto ahead = [&](float metres) {
            return p.at + Vec3(std::sin(p.yaw), 0.0f, std::cos(p.yaw)) * metres;
        };
        const bool clear = onWater(input, ahead(1.0f));
        p.yaw = std::remainder(p.yaw + side * (clear ? 0.12f : 1.5f) * kDt, kTwoPi);
        const Vec3 next = ahead(speed * kDt);
        const LiveWorld::Reading surface = groundAt(input, next);
        if (!clear || !surface.known || !onWater(input, next)) return;
        p.at = Vec3(next.x, surface.value - floatDepth(sp), next.z);
        p.speed_mps = speed;
    }

    void forage(const BirdInput& input, Bird& b, const BirdSpecies& sp) {
        auto& p = b.pose;
        p.speed_mps = 0;
        const bool perched = p.state == BirdState::Perched;
        if (b.escapeTicks && (perched || b.escapeTicks > 6)) {
            p.action = BirdAction::Alert;
            return;
        }
        if (roosts(sp, input.clock) && !b.escapeTicks) {
            p.action = BirdAction::Rest;
            return;
        }
        if (perched) return;
        if (sp.waterfowl && onWater(input, p.at)) {
            if (!b.escapeTicks) swim(input, b, sp);
            return;
        }
        const auto& model = sp.model_spec;
        const float cycle = std::fmod(std::abs(b.timer), 5.f);
        if (!b.escapeTicks && cycle > 1.2f) return;
        const float stride = b.escapeTicks ? model.runStride : model.walkStride;
        if (stride <= 0) return;
        const float speed = stride / .3f;
        const auto next = p.at + Vec3(std::sin(p.yaw), 0, std::cos(p.yaw)) * (speed * kDt);
        const auto ground = groundAt(input, next);
        if (!ground.known || std::abs(ground.value - p.at.y) > .1f) return;
        if (obstacle(input, p.at, next) > ground.value) return;
        p.at = Vec3(next.x, ground.value, next.z);
        p.speed_mps = speed;
        if (b.escapeTicks) p.action = BirdAction::Escape;
    }

    bool cruise(const BirdInput& input, Bird& b, const BirdSpecies& sp, const Vec3& guide,
                const Vec3& drift, float tangent) const {
        auto& p = b.pose;
        if (p.state != BirdState::FlockFlight || b.alarmTime > 0.f || b.launch > 0.f) {
            return false;
        }
        if (!input.perches.empty() && p.at.y < obstacleTop_ + 2.f) return false;
        const auto slot = slotOf(b, sp);
        Vec3 next(guide.x + slot.x, p.at.y, guide.z + slot.z);
        const float dx = next.x - p.at.x, dz = next.z - p.at.z;
        const float ex = dx - drift.x * kDt, ez = dz - drift.z * kDt;
        if (ex * ex + ez * ez > .012f) return false;
        const float ground = groundAt(input, next).valueOr(0.f);
        const float dy = ground + layerOf(b, sp) - p.at.y;
        if (std::abs(dy) > .4f) return false;
        next.y += dy * .1f;
        float turn = tangent - p.yaw;
        if (turn > .5f * kTwoPi) turn -= kTwoPi;
        if (turn < -.5f * kTwoPi) turn += kTwoPi;
        p.at = next;
        p.action = BirdAction::Default;
        p.yaw = tangent;
        p.pitch = approach(p.pitch, dy / sp.cruise_mps, .19f);
        p.roll = approach(p.roll, -std::atan(sp.cruise_mps * turn / (9.81f * kDt)), .22f);
        p.speed_mps = sp.cruise_mps;
        p.flap_power = .8f;
        p.tail_fan = .15f;
        p.wing_fold = p.legs_down = 0.f;
        p.head_yaw = -.25f * p.roll;
        p.head_pitch = -.4f * p.pitch;
        b.vel = drift;
        b.vel.y = dy;
        b.phaseDelta = kTwoPi * sp.flap_hz * kDt;
        p.wing_phase = std::fmod(p.wing_phase + b.phaseDelta, kTwoPi);
        return true;
    }

    void stepBird(const BirdInput& input, Bird& b, const BirdSpecies& sp, const Vec3& guide,
                  const Vec3& drift, const BirdPrey* prey, int64_t step, size_t slot,
                  const Vec3& leader) {
        auto& p = b.pose;
        p.action = BirdAction::Default;
        if (p.state == BirdState::Perched || p.state == BirdState::GroundFeed) {
            const bool gone = p.state == BirdState::Perched &&
                (b.perch_index < 0 || size_t(b.perch_index) >= input.perches.size() ||
                 !input.perches[b.perch_index].active ||
                 (input.perches[b.perch_index].at - p.at).length() > 0.1f);
            if (!gone) {
                if (sp.model_spec.present) forage(input, b, sp);
                restPose(b, step);
                return;
            }
            b.perch_index = -1;
            p.state = BirdState::Takeoff;
            b.launch = 4.5f;
        }
        Vec3 spot;
        if (p.state == BirdState::Landing && !landingSpot(input, b, sp, spot)) {
            b.perch_index = -1;
            p.state = BirdState::Takeoff;
            b.launch = 4.5f;
        }
        const bool landing = p.state == BirdState::Landing;
        const bool launch = b.launch > 0.f;
        const bool detailed = sp.glide_s > 0.f;
        const Vec3 incoming = b.vel;
        if (launch && b.launch > 4.f) {
            b.launch = 4.f;
            p.pitch = -.18f;
            p.legs_down = .65f;
            p.wing_fold = approach(p.wing_fold, .65f, .35f);
            b.vel = Vec3(0.f, 3.5f, 0.f);
            return;
        }
        bool flap = true;
        float fold = 0.f, legs = launch ? std::min(1.f, b.launch * .4f) : 0.f;
        float fan = .15f, flare = 0.f;
        if (landing) {
            Vec3 to = spot - p.at;
            const float d = to.length();
            if (d < .015f && p.speed_mps < 1.f) {
                settle(b, spot);
                return;
            }
            const float horizontal = std::sqrt(to.x * to.x + to.z * to.z);
            flare = std::clamp(1.f - d * .65f, 0.f, 1.f);
            if (d < 1.f) p.action = BirdAction::Touchdown;
            legs = std::clamp(2.f - d, 0.f, 1.f);
            fan = std::clamp(1.5f - .4f * d, .25f, 1.f);
            // Descend early. Approach elevated supports from below and flare
            // outside the crown. Never pull a ground approach below terrain.
            const float radius = b.perch_index < 0 ? 0.f : input.perches[b.perch_index].radius_m;
            const float outside = horizontal - radius;
            if (b.perch_index >= 0 && outside > 0.f) {
                to.y -= .36f * std::clamp(outside, 0.f, 1.f);
                if (outside < 1.f) to.y += .25f * outside;
            }
            const float speed = std::min(sp.cruise_mps, 1.65f * d);
            Vec3 want = to * (speed / std::max(.001f, d));
            want.y = std::clamp(to.y * 2.1f, -sp.cruise_mps, sp.cruise_mps);
            b.vel = b.vel + (want - b.vel) * (d < 3.f ? .62f : .32f);
        } else {
            const Vec3 err = guide + slotOf(b, sp) - p.at;
            Vec3 want(drift.x + err.x * .6f, 0.f, drift.z + err.z * .6f);
            const float len = std::max(1e-4f, std::sqrt(want.x * want.x + want.z * want.z));
            want = want * (std::clamp(len, .6f * sp.cruise_mps, 1.5f * sp.cruise_mps) / len);
            LiveWorld::EnvironmentSample air;
            if (input.environment) {
                const uint32_t fields = detailed ? LiveWorld::kGround | LiveWorld::kWind |
                    LiveWorld::kTemperature | LiveWorld::kRain | LiveWorld::kSlope |
                    LiveWorld::kDaylight : LiveWorld::kGround;
                air = input.environment->sample(p.at, input.clock, fields);
            }
            const float altitude = p.at.y - air.ground_y.valueOr(0.f);
            const float rise = layerOf(b, sp) - altitude;
            want.y = std::clamp(rise * .6f, -.35f * sp.cruise_mps, .5f * sp.cruise_mps);
            flap = !sp.gliders || rise > 4.f || launch;
            if (detailed) {
                if (b.beats == 0.f) {
                    const auto n = LiveWorld::mix(p.flock ^ uint64_t(step) ^ p.key.candidate);
                    b.beats = float(sp.beats_min + n % (sp.beats_max - sp.beats_min + 1));
                }
                flap = b.beats > 0.f || launch;
                if (b.beats < 0.f) b.beats = std::min(0.f, b.beats + kDt);
                const float gust = air.wind_mps.valueOr(0.f) * sp.wind_sway *
                    std::sin(float(step % 100000) * .37f + float(slot));
                want.x += gust;
                want.z -= gust * .5f;
                if (sp.thermal && !launch && !prey &&
                    soar(input, b, sp, air, altitude, want)) {
                    if (b.travel > 0.f || p.action == BirdAction::Hover) flap = false;
                }
            }
            if (err.x * err.x + err.z * err.z >= 95.f * 95.f) b.alarmTime = 0.f;
            if (b.alarmTime > 0.f) {
                b.alarmTime = std::max(0.f, b.alarmTime - kDt);
                const bool mob = sp.mob && slot < 2 && (step + int64_t(p.flock % 120)) % 120 < 22;
                p.action = mob ? BirdAction::Mob : BirdAction::Escape;
                Vec3 away = leader - b.alarm;
                if (mob) away = b.alarm + Vec3(0.f, 2.f, 0.f) - p.at;
                want = away * (1.4f * sp.cruise_mps / std::max(.1f, away.length()));
                want.y = std::max(want.y, 1.5f);
                flap = true;
            }
            if (prey && !launch) {
                Vec3 to = prey->at - p.at;
                const float distance = to.length();
                p.action = BirdAction::Dive;
                flap = false;
                fold = .6f * std::clamp((distance - 2.f) / 4.f, 0.f, 1.f);
                legs = std::clamp(2.f - .45f * distance, 0.f, 1.f);
                fan = .1f + legs * .8f;
                want = to * std::min(4.f, 1.8f * sp.cruise_mps / std::max(.1f, distance));
                if (distance < .55f) {
                    p.action = BirdAction::Strike;
                    if (input.strike) input.strike(*prey, double(step) * kDt);
                    b.target = {};
                    b.cooldown = 18.f;
                    b.launch = 4.f;
                    want.y = 6.f;
                }
            }
            if (launch) want.y = std::max(want.y, 3.f);
            const float response = prey && !launch ? .55f : .25f;
            b.vel = b.vel + (want - b.vel) * response;
            if (!flap && detailed && !prey && p.action == BirdAction::Default) {
                const float forward = std::sqrt(b.vel.x * b.vel.x + b.vel.z * b.vel.z);
                b.vel.y = -forward / sp.glide_ratio;
            }
            p.state = launch ? BirdState::Takeoff :
                      (flap ? BirdState::FlockFlight : BirdState::Glide);
        }
        if (!prey && detailed && (!landing || flare < .01f)) {
            // Bound acceleration when the flock changes course or aborts an approach.
            const Vec3 delta = b.vel - incoming;
            const float magnitude = delta.length();
            if (magnitude > 3.f) b.vel = incoming + delta * (3.f / magnitude);
        }
        if (!prey && (detailed || sp.cruise_mps > 12.f)) {
            b.vel.y = std::clamp(b.vel.y, -7.4f, 7.4f);
            const float speed = b.vel.length();
            if (speed > 19.f) b.vel = b.vel * (19.f / speed);
        }
        if (!input.perches.empty() && obstacleRadius_ > 0.f) {
            const float ahead = obstacle(input, p.at, p.at + b.vel * 1.4f);
            if (ahead > p.at.y + .05f) {
                const float climb = std::min(7.f, (ahead + .6f - p.at.y) * 2.f);
                b.vel.y = std::max(b.vel.y, climb);
                const float brake = ahead - p.at.y > 1.f ? .72f : .92f;
                b.vel.x *= brake;
                b.vel.z *= brake;
            } else if (ahead > p.at.y + b.vel.y * .5f) {
                // Arrest descent before the leading edge, including a shallow
                // approach that starts above the roof and would cross below it.
                b.vel.y = std::max(b.vel.y, (ahead - p.at.y) * 1.5f);
            }
        }
        Vec3 next = p.at + b.vel * kDt;
        float floor = groundAt(input, next).valueOr(-1e9f);
        const float top = obstacle(input, p.at, next);
        floor = std::max(floor, top);
        if (floor > p.at.y + .01f && next.y < floor && floor - p.at.y <= .7f) {
            // Reach a low lip while carrying the horizontal component through.
            next.y = floor;
            b.vel.y = (floor - p.at.y) * kStepHz;
        }
        if (floor > p.at.y + .01f && next.y < floor) {
            // Never interpolate through a vertical wall or snap to its roof.
            next = p.at + Vec3(0.f, std::min(.7f, floor - p.at.y + .01f), 0.f);
            b.vel = (next - p.at) * kStepHz;
            floor = p.at.y;
        }
        const float gap = landing || launch || prey ? 0.f :
            std::clamp(p.at.y - floor + .25f, 0.f, 1.5f);
        p.at = next;
        if (next.y < floor + gap) {
            p.at.y = floor + gap;
            b.vel.y = (p.at.y - b.previous.at.y) / kDt;
        }
        const float flat = std::sqrt(b.vel.x * b.vel.x + b.vel.z * b.vel.z);
        p.speed_mps = std::sqrt(flat * flat + b.vel.y * b.vel.y);
        float bank = 0.f;
        if (flat > .2f && p.action != BirdAction::Hover) {
            const float yaw = std::atan2(b.vel.x, b.vel.z);
            float turn = yaw - p.yaw;
            if (turn > .5f * kTwoPi) turn -= kTwoPi;
            if (turn < -.5f * kTwoPi) turn += kTwoPi;
            p.yaw = yaw;
            bank = -std::atan(flat * turn / (9.81f * kDt));
        }
        p.roll = approach(p.roll, std::clamp(bank, -1.15f, 1.15f), .22f);
        const float climb = std::atan2(b.vel.y, std::max(.5f, flat));
        p.pitch = approach(p.pitch, std::clamp(climb, -.95f, .85f) * (1.f - flare) +
                           .78f * flare, .19f);
        p.legs_down = approach(p.legs_down, legs, .35f);
        p.tail_fan = approach(p.tail_fan, fan, .23f);
        p.wing_fold = approach(p.wing_fold, fold, .34f);
        p.head_yaw = approach(p.head_yaw, -.25f * p.roll, .2f);
        p.head_pitch = approach(p.head_pitch, prey ? -.45f : -.4f * p.pitch, .2f);
        const float power = launch || landing ? 1.f : (sp.gliders ? .94f : .8f);
        p.flap_power = approach(p.flap_power, flap ? power : 0.f, .4f);
        if (flap) {
            float hz = sp.flap_hz;
            if (detailed || launch) {
                const float size = std::clamp(std::sqrt(.45f / sp.look.body_length_m), .7f, 1.3f);
                hz *= size * (1.f + .24f * std::max(0.f, climb) + .14f * std::abs(p.roll) +
                              (launch ? .3f : 0.f));
            }
            float strokes = hz * kDt;
            if (launch) {
                strokes = std::min(strokes, b.launch);
                b.launch -= strokes;
            } else if (detailed && !landing && b.beats > 0.f) {
                strokes = std::min(strokes, b.beats);
                b.beats -= strokes;
                if (b.beats <= 0.f) b.beats = -sp.glide_s;
            }
            b.phaseDelta = kTwoPi * strokes;
            p.wing_phase = std::fmod(p.wing_phase + b.phaseDelta, kTwoPi);
        }
    }

    // Ten steps a second, drawn at the frame rate: the picture runs one step behind.
    void syncPoses() {
        poses_.resize(birds_.size());
        for (size_t i = 0; i < birds_.size(); ++i) {
            const Bird& b = birds_[i];
            BirdPose& p = poses_[i];
            const auto& old = b.previous;
            if (alpha_ <= 1e-6f) {
                p = old;
                p.state = b.pose.state;
                p.action = b.pose.action;
                continue;
            }
            p = b.pose;
            if (alpha_ >= 1.f) continue;
            p.at = old.at + (p.at - old.at) * alpha_;
            p.yaw = old.yaw + std::remainder(p.yaw - old.yaw, kTwoPi) * alpha_;
            p.wing_phase = std::fmod(old.wing_phase + b.phaseDelta * alpha_, kTwoPi);
            auto blend = [&](float from, float to) { return from + (to - from) * alpha_; };
            p.roll = blend(old.roll, p.roll);
            p.pitch = blend(old.pitch, p.pitch);
            p.speed_mps = blend(old.speed_mps, p.speed_mps);
            p.flap_power = blend(old.flap_power, p.flap_power);
            p.wing_fold = blend(old.wing_fold, p.wing_fold);
            p.tail_fan = blend(old.tail_fan, p.tail_fan);
            p.legs_down = blend(old.legs_down, p.legs_down);
            p.head_yaw = blend(old.head_yaw, p.head_yaw);
            p.head_pitch = blend(old.head_pitch, p.head_pitch);
        }
    }

    void updateStats() {
        stats_.total = static_cast<uint32_t>(birds_.size());
        stats_.perched = 0;
        stats_.flying = 0;
        stats_.gliding = 0;
        for (const Bird& b : birds_) {
            if (b.pose.state == BirdState::Perched) {
                ++stats_.perched;
            } else if (b.pose.state == BirdState::Glide) {
                ++stats_.gliding;
            } else {
                ++stats_.flying;
            }
        }
    }

    BirdSettings settings_;
    mutable float obstacleRadius_ = 0.f;
    mutable float obstacleTop_ = -1e9f;
    std::vector<Vec3> predators_;
    std::vector<BirdSpecies> species_;
    std::vector<Bird> birds_;
    std::vector<int32_t> perch_owner_;
    std::vector<int32_t> owned_perches_;
    mutable std::unordered_map<uint64_t, std::vector<int32_t>> perch_grid_cells_;
    mutable const BirdPerch* perch_grid_ptr_ = nullptr;
    mutable size_t perch_grid_size_ = 0;
    mutable uint64_t perch_grid_sig_ = 0;
    std::vector<BirdPose> poses_;
    BirdStats stats_;
    bool has_step_ = false;
    uint64_t habitat_revision_ = 0;
    bool needs_rebuild_ = true;
    int64_t current_step_ = 0;
    float alpha_ = 1.0f; // where the picture is between the last two steps
};

} // namespace
} // namespace Fauna::Birds

namespace Fauna {

std::unique_ptr<BirdWorld> makeBirdWorld() {
    return std::make_unique<Birds::BirdWorldImpl>();
}

} // namespace Fauna
