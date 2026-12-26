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
constexpr uint32_t kBirdSnapVersion = 3u;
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
                    const Vec3 at = body.prev_at + (body.pose.at - body.prev_at) * alpha_;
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
            writePod(buf, b.pose.wing_spread);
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
            magic != kBirdSnapMagic || (ver != 2u && ver != kBirdSnapVersion)) {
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
                !readPod(state, off, b.pose.wing_spread) ||
                !readPod(state, off, b.pose.speed_mps) ||
                !readPod(state, off, b.pose.species) || !readPod(state, off, st) ||
                !readPod(state, off, b.perch_index) || !readPod(state, off, b.timer) ||
                !readPod(state, off, b.home) || !readPod(state, off, b.vel)) {
                return false;
            }
            if (b.pose.species >= sc || st >= static_cast<uint8_t>(BirdState::Count)) {
                return false;
            }
            if (ver >= 3 && (!readPod(state, off, b.escapeTicks) || b.escapeTicks > 10 ||
                !readPod(state, off, b.pose.action) || b.pose.action > BirdAction::Touchdown)) {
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
        uint8_t escapeTicks = 0;
        int32_t perch_index = -1; // -1 = none
        float timer = 0.0f;       // the flock's, on every member: until it lands or leaves
        Vec3 home{0.0f, 12.0f, 0.0f}; // centre of the flock's circle; y = height above ground
        Vec3 vel{0.0f, 0.0f, 0.0f};
        Vec3 prev_at{0.0f, 0.0f, 0.0f}; // the pose drawn between two steps, not saved
        float prev_yaw = 0.0f;
        float prev_phase = 0.0f;
    };

    static void hold(Bird& b) {
        b.prev_at = b.pose.at;
        b.prev_yaw = b.pose.yaw;
        b.prev_phase = b.pose.wing_phase;
    }

    static bool grounded(const Bird& b) {
        return b.pose.state == BirdState::Perched || b.pose.state == BirdState::Landing ||
               b.pose.state == BirdState::GroundFeed;
    }
    static bool lands(const BirdSpecies& sp) { return !sp.gliders || sp.nocturnal; }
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
        perch_grid_cells_.reserve(perches.size() / 8 + 16);
        for (size_t i = 0; i < perches.size(); ++i) {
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
                b.pose.state = BirdState::Takeoff;
                b.pose.wing_spread = 1.0f;
                b.vel = Vec3(0.0f, 2.0f, 0.0f);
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
                             !allowedHome(input, species_[birds_[first].pose.species], perch.at)) {
                             return;
                         }
                         const float dx = perch.at.x - home.x, dz = perch.at.z - home.z;
                         const float sq = dx * dx + dz * dz;
                         if (sq < 45.0f * 45.0f) free.push_back({sq, static_cast<int32_t>(i)});
                     });
        const size_t want = std::min(free.size(), end - first);
        std::partial_sort(free.begin(), free.begin() + want, free.end());
        const LiveWorld::EntityKey key{birds_[first].pose.flock, {0, 0}, 0};
        const float rest = 12.0f + 28.0f * LiveWorld::random01(settings_.seed, key, 700u + static_cast<uint32_t>(step & 0xffffff));
        bool any = false;
        for (size_t i = first; i < end; ++i) {
            Bird& b = birds_[i];
            const BirdSpecies& sp = species_[b.pose.species];
            b.timer = rest;
            if (!sp.waterfowl && i - first < want) {
                b.perch_index = free[i - first].second;
                perch_owner_[size_t(b.perch_index)] = static_cast<int32_t>(i);
                owned_perches_.push_back(b.perch_index);
            } else if (!allowedHome(input, sp, home + slotOf(b, sp)) ||
                       !groundAt(input, home + slotOf(b, sp)).known) {
                continue;
            }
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
        b.pose.wing_spread = b.pose.speed_mps = b.pose.pitch = b.pose.roll = 0.0f;
        b.vel = Vec3(0.0f, 0.0f, 0.0f);
    }

    void markOwners(const BirdInput& input) {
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
            const uint32_t size = sp.solitary ? 1u : kFlockSize;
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
                b.pose.wing_spread = 1.0f;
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
                if (landingSpot(input, birds_[i], sp, spot)) settle(birds_[i], spot);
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
        b.pose.yaw = std::atan2(b.vel.x, b.vel.z);
        hold(b);
    }

    void stepOnce(const BirdInput& input, int64_t step) {
        for (Bird& b : birds_) hold(b);
        markOwners(input);
        eachFlock([&](size_t first, size_t end) {
            const BirdSpecies& sp = species_[birds_[first].pose.species];
            const uint64_t flock = birds_[first].pose.flock;
            const bool roost = roosts(sp, input.clock);
            bool down = false;
            for (size_t i = first; i < end; ++i) {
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
            Vec3 stoop;
            const bool hunting = stoopSpot(input, birds_[first], sp, step, stoop);
            for (size_t i = first; i < end; ++i) {
                stepBird(input, birds_[i], sp, guide, drift, hunting ? &stoop : nullptr);
            }
        });
    }

    // A day raptor leaves its circle for a few seconds and stoops at open ground below it.
    // It only gets another point to steer to, so its path stays continuous.
    bool stoopSpot(const BirdInput& input, const Bird& b, const BirdSpecies& sp, int64_t step,
                   Vec3& out) const {
        if (!input.habitat || !sp.solitary || !sp.gliders || sp.nocturnal) return false;
        const LiveWorld::EntityKey key{b.pose.flock, {0, 0}, 0};
        const double phase = 40.0 * LiveWorld::random01(settings_.seed, key, 14);
        if (std::fmod(double(step) * kDt + phase, 40.0) >= 7.0) return false;
        const LiveWorld::Place open =
            input.habitat->find(LiveWorld::Resource::Pasture, b.home, 60.0f, input.clock);
        out = open.at;
        return open.found;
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
        p.at = Vec3(next.x, ground.value, next.z);
        p.speed_mps = speed;
        if (b.escapeTicks) p.action = BirdAction::Escape;
    }

    void stepBird(const BirdInput& input, Bird& b, const BirdSpecies& sp, const Vec3& guide,
                  const Vec3& drift, const Vec3* stoop) {
        b.pose.action = BirdAction::Default;
        if (b.pose.state == BirdState::Perched || b.pose.state == BirdState::GroundFeed) {
            const bool gone = b.pose.state == BirdState::Perched &&
                (b.perch_index < 0 || size_t(b.perch_index) >= input.perches.size() ||
                 !input.perches[b.perch_index].active ||
                 (input.perches[b.perch_index].at - b.pose.at).length() > 0.1f);
            if (!gone) {
                if (sp.model_spec.present) forage(input, b, sp);
                return;
            }
            b.perch_index = -1;
            b.pose.state = BirdState::Takeoff;
            b.pose.wing_spread = 1.0f;
            b.vel = Vec3(0.0f, 2.0f, 0.0f);
        }
        Vec3 spot;
        if (b.pose.state == BirdState::Landing && !landingSpot(input, b, sp, spot)) {
            b.perch_index = -1;
            b.pose.state = BirdState::Takeoff;
        }
        if (b.pose.state == BirdState::Landing) {
            const Vec3 to = spot - b.pose.at;
            const float d = to.length();
            if (sp.model_spec.present && d < 0.55f) b.pose.action = BirdAction::Touchdown;
            const float speed = std::clamp(d * 0.8f, 1.5f, sp.cruise_mps);
            if (d <= speed * kDt + 0.05f) {
                settle(b, spot);
                return;
            }
            b.vel = b.vel + (to * (speed / d) - b.vel) * (d < 4.0f ? 0.8f : 0.3f);
            b.pose.at = b.pose.at + b.vel * kDt;
        } else {
            const Vec3 err = (stoop ? *stoop : guide + slotOf(b, sp)) - b.pose.at;
            const Vec3 along = stoop ? Vec3(0.0f, 0.0f, 0.0f) : drift;
            Vec3 want(along.x + err.x * 0.6f, 0.0f, along.z + err.z * 0.6f);
            const float len = std::max(1e-4f, std::sqrt(want.x * want.x + want.z * want.z));
            want = want * (std::clamp(len, 0.6f * sp.cruise_mps, 1.5f * sp.cruise_mps) / len);
            const LiveWorld::Reading ground = groundAt(input, b.pose.at);
            const float rise = ground.valueOr(0.0f) + (stoop ? 3.0f : layerOf(b, sp)) - b.pose.at.y;
            want.y = std::clamp(rise * 0.6f, (stoop ? -0.9f : -0.35f) * sp.cruise_mps,
                                0.5f * sp.cruise_mps);
            b.vel = b.vel + (want - b.vel) * 0.25f;
            b.pose.at = b.pose.at + b.vel * kDt;
            if (ground.known) {
                const float clearance = sp.model_spec.present && b.pose.state == BirdState::Takeoff
                    ? 0.f : 1.5f;
                b.pose.at.y = std::max(b.pose.at.y, ground.value + clearance);
            }
            b.pose.state = rise > 4.0f ? BirdState::Takeoff
                         : (sp.gliders ? BirdState::Glide : BirdState::FlockFlight);
        }
        b.pose.wing_spread = 1.0f;
        const float flat = std::sqrt(b.vel.x * b.vel.x + b.vel.z * b.vel.z);
        b.pose.speed_mps = b.vel.length();
        if (flat > 0.2f) {
            const float yaw = std::atan2(b.vel.x, b.vel.z);
            float turn = yaw - b.pose.yaw;
            if (turn > .5f * kTwoPi) turn -= kTwoPi;
            if (turn < -.5f * kTwoPi) turn += kTwoPi;
            b.pose.yaw = yaw;
            b.pose.roll = std::clamp(-turn / kDt * 0.5f, -0.6f, 0.6f);
        }
        b.pose.pitch = std::clamp(std::atan2(b.vel.y, std::max(0.5f, flat)), -0.5f, 0.5f);
        if (b.pose.state != BirdState::Glide)
            b.pose.wing_phase = std::fmod(b.pose.wing_phase + kTwoPi * sp.flap_hz * kDt, kTwoPi);
    }

    // Ten steps a second, drawn at the frame rate: the picture runs one step behind.
    void syncPoses() {
        poses_.resize(birds_.size());
        for (size_t i = 0; i < birds_.size(); ++i) {
            const Bird& b = birds_[i];
            BirdPose& p = poses_[i];
            p = b.pose;
            if (alpha_ >= 1.0f) continue;
            if (alpha_ <= 1e-6f) {
                p.at = b.prev_at;
                p.yaw = b.prev_yaw;
                p.wing_phase = b.prev_phase;
                continue;
            }
            p.at = b.prev_at + (b.pose.at - b.prev_at) * alpha_;
            p.yaw = b.prev_yaw + std::remainder(b.pose.yaw - b.prev_yaw, kTwoPi) * alpha_;
            const auto& sp = species_[p.species];
            if (sp.model_spec.present && b.pose.wing_spread > 0 && p.state != BirdState::Glide) {
                // Preserve complete cycles even when flap_hz exceeds the 10 Hz simulation.
                const float advance = kTwoPi * sp.flap_hz * kDt * alpha_;
                p.wing_phase = std::fmod(b.prev_phase + advance, kTwoPi);
                continue;
            }
            const float beat = b.pose.wing_phase - b.prev_phase;
            p.wing_phase = std::fmod(b.prev_phase + (beat < 0.0f ? beat + kTwoPi : beat) * alpha_, kTwoPi);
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
