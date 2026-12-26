#include "../SpeciesRemap.h"
#include "Fauna/FishWorld.h"
#include "../ModelSpec.h"
#include "LiveWorld/EntityKey.h"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace Fauna::Fish {
namespace {

using Json = nlohmann::json;

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kStepHz = 10.0f;
constexpr float kDt = 1.0f / kStepHz;
constexpr uint32_t kFishSnapMagic = 0x48534946u; // "FISH"
constexpr uint32_t kFishSnapVersion = 2u;
constexpr uint32_t kSchoolSize = 24u;
constexpr float kFullArea = 1600.0f; // m2 of water that holds the whole `density`
constexpr float kMinDepth = 0.35f;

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

struct FishSpecies {
    std::string id;
    std::string name;
    uint64_t source_id = 0;
    bool enabled = true;
    float catalogDensity = 1;
    float cruise_mps = 0.8f;
    float flee_mps = 2.6f;
    float tail_hz = 4.0f;
    float flee_dist_m = 4.5f;
    FishLook look;
    ModelSpec model_spec;

    FishSpeciesInfo toInfo() const {
        FishSpeciesInfo info{id, name, enabled, look};
        if (model_spec.present) info.modelSpec = std::make_shared<ModelSpec>(model_spec);
        return info;
    }
};

bool parseFishSpecies(const std::string& text, FishSpecies& out, std::string& error) {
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
    FishSpecies sp;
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
    if (!readFloat(root, "cruise_mps", sp.cruise_mps, 0.1f, 10.0f, error) ||
        !readFloat(root, "flee_mps", sp.flee_mps, 0.2f, 20.0f, error) ||
        !readFloat(root, "tail_hz", sp.tail_hz, 0.5f, 20.0f, error) ||
        !readFloat(root, "flee_dist_m", sp.flee_dist_m, 0.5f, 30.0f, error)) {
        return false;
    }
    if (!root.contains("look") || !root["look"].is_object()) {
        error = "look: expected object";
        return false;
    }
    const Json& lk = root["look"];
    if (!readRgb(lk, "body_color", sp.look.body_color, error) ||
        !readRgb(lk, "belly_color", sp.look.belly_color, error) ||
        !readRgb(lk, "fin_color", sp.look.fin_color, error) ||
        !readFloat(lk, "length_m", sp.look.length_m, 0.03f, 3.0f, error, "look.") ||
        !readFloat(lk, "height_m", sp.look.height_m, 0.01f, 1.5f, error, "look.") ||
        !readFloat(lk, "width_m", sp.look.width_m, 0.005f, 1.0f, error, "look.")) {
        return false;
    }
    if (!parseOptionalModelSpec(root, sp.model_spec, error)) {
        return false;
    }
    out = std::move(sp);
    return true;
}

class FishWorldImpl final : public FishWorld {
  public:
    bool setSpecies(const std::string& json_text, std::string& error) override {
        FishSpecies sp;
        if (!parseFishSpecies(json_text, sp, error)) {
            return false;
        }
        auto it = std::find_if(species_.begin(), species_.end(),
                               [&](const FishSpecies& s) { return s.id == sp.id; });
        if (it != species_.end()) {
            *it = std::move(sp);
        } else {
            species_.push_back(std::move(sp));
        }
        needs_rebuild_ = true;
        return true;
    }

    std::vector<FishSpeciesInfo> species() const override {
        std::vector<FishSpeciesInfo> out;
        out.reserve(species_.size());
        for (const auto& s : species_) {
            out.push_back(s.toInfo());
        }
        return out;
    }

    void configure(const FishSettings& settings) override {
        if (settings.seed != settings_.seed) fish_.clear();
        needs_rebuild_ |= settings.seed != settings_.seed || settings.enabled != settings_.enabled ||
                          settings.max_fish != settings_.max_fish || settings.density != settings_.density;
        settings_ = settings;
    }

    FishSettings settings() const override { return settings_; }

    void advance(const FishInput& input) override {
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
                std::erase_if(fish_, [&](const auto& body) {
                    const auto& sp = species_[body.pose.species];
                    auto allowed = [&](const Vec3& at) {
                        return filter.allows(sp.id.c_str(), at.x, at.z, filter.user);
                    };
                    const Vec3 at = body.prev_at + (body.pose.at - body.prev_at) * alpha_;
                    return !allowed(body.pose.at) || !allowed(at);
                });
            }
            needs_rebuild_ = true;
        }
        if (!has_step_ || needs_rebuild_ || input.clock.jumped || target_step < current_step_) {
            rebuild(input, target_step);
            return;
        }
        if (input.relocate) {
            const int64_t step = current_step_;
            rebuild(input, step);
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

    std::span<const FishPose> poses() const override { return poses_; }
    FishStats stats() const override { return stats_; }

    std::string settingsJson() const override {
        Json j;
        j["enabled"] = settings_.enabled;
        j["seed"] = settings_.seed;
        j["density"] = settings_.density;
        j["max_fish"] = settings_.max_fish;
        return j.dump();
    }

    bool applySettingsJson(const std::string& json_text, std::string& error) override {
        const Json root = Json::parse(json_text, nullptr, false);
        if (root.is_discarded() || !root.is_object()) {
            error = "json: expected object";
            return false;
        }
        FishSettings next = settings_;
        for (auto it = root.begin(); it != root.end(); ++it) {
            const std::string& k = it.key();
            if (k == "enabled") {
                if (!it->is_boolean()) { error = "enabled: expected boolean"; return false; }
                next.enabled = it->get<bool>();
            } else if (k == "seed") {
                if (!it->is_number_unsigned() && !it->is_number_integer()) {
                    error = "seed: expected integer";
                    return false;
                }
                const int64_t s = it->is_number_unsigned()
                                      ? static_cast<int64_t>(it->get<uint64_t>())
                                      : it->get<int64_t>();
                if (s < 0) { error = "seed: must be non-negative"; return false; }
                next.seed = static_cast<uint64_t>(s);
            } else if (k == "density") {
                if (!readFloat(root, "density", next.density, 0.0f, 50.0f, error)) return false;
            } else if (k == "max_fish") {
                if (!it->is_number_unsigned() && !it->is_number_integer()) {
                    error = "max_fish: expected integer";
                    return false;
                }
                const int64_t m = it->get<int64_t>();
                if (m < 0 || m > 2000) { error = "max_fish: out of range [0, 2000]"; return false; }
                next.max_fish = static_cast<uint32_t>(m);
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
        buf.reserve(64 + fish_.size() * 88);
        writePod(buf, kFishSnapMagic);
        writePod(buf, kFishSnapVersion);
        writePod(buf, settings_.enabled);
        writePod(buf, settings_.seed);
        writePod(buf, settings_.density);
        writePod(buf, settings_.max_fish);
        writePod(buf, has_step_);
        writePod(buf, needs_rebuild_);
        writePod(buf, current_step_);
        const uint32_t sc = static_cast<uint32_t>(species_.size());
        writePod(buf, sc);
        for (const FishSpecies& sp : species_) {
            const uint32_t n = static_cast<uint32_t>(sp.id.size());
            writePod(buf, n);
            buf.insert(buf.end(), sp.id.begin(), sp.id.end());
        }
        const uint32_t fc = static_cast<uint32_t>(fish_.size());
        writePod(buf, fc);
        for (const FishBody& fb : fish_) {
            writePod(buf, fb.pose.key.source);
            writePod(buf, fb.pose.key.cell.x);
            writePod(buf, fb.pose.key.cell.z);
            writePod(buf, fb.pose.key.candidate);
            writePod(buf, fb.pose.school);
            writePod(buf, fb.pose.at);
            writePod(buf, fb.pose.yaw);
            writePod(buf, fb.pose.pitch);
            writePod(buf, fb.pose.tail_phase);
            writePod(buf, fb.pose.speed_mps);
            writePod(buf, fb.pose.species);
            const uint8_t st = static_cast<uint8_t>(fb.pose.state);
            writePod(buf, st);
            writePod(buf, fb.vel);
            writePod(buf, fb.flee_timer);
            writePod(buf, fb.rest_phase);
            writePod(buf, fb.volume_index);
            writePod(buf, fb.safe_pos);
        }
        return buf;
    }

    bool loadState(std::span<const uint8_t> state) override {
        size_t off = 0;
        uint32_t magic = 0;
        uint32_t ver = 0;
        if (!readPod(state, off, magic) || !readPod(state, off, ver) ||
            magic != kFishSnapMagic || ver != kFishSnapVersion) {
            return false;
        }
        FishSettings ns;
        bool nh = false;
        bool nr = false;
        int64_t nstep = 0;
        if (!readPod(state, off, ns.enabled) || !readPod(state, off, ns.seed) ||
            !readPod(state, off, ns.density) || !readPod(state, off, ns.max_fish) ||
            !readPod(state, off, nh) || !readPod(state, off, nr) || !readPod(state, off, nstep)) {
            return false;
        }
        SpeciesRemap remap(species_);
        uint32_t sc = 0;
        if (!readPod(state, off, sc) || sc > 65536u) return false;
        for (uint32_t i = 0; i < sc; ++i) {
            uint32_t n = 0;
            if (!readPod(state, off, n) || off + n > state.size()) return false;
            std::string id(reinterpret_cast<const char*>(state.data() + off), n);
            off += n;
            if (!remap.append(id)) return false;
        }
        uint32_t fc = 0;
        if (!readPod(state, off, fc) || fc > 2000u) return false;
        std::vector<FishBody> next(fc);
        for (FishBody& fb : next) {
            uint8_t st = 0;
            if (!readPod(state, off, fb.pose.key.source) ||
                !readPod(state, off, fb.pose.key.cell.x) ||
                !readPod(state, off, fb.pose.key.cell.z) ||
                !readPod(state, off, fb.pose.key.candidate) ||
                !readPod(state, off, fb.pose.school) || !readPod(state, off, fb.pose.at) ||
                !readPod(state, off, fb.pose.yaw) || !readPod(state, off, fb.pose.pitch) ||
                !readPod(state, off, fb.pose.tail_phase) ||
                !readPod(state, off, fb.pose.speed_mps) ||
                !readPod(state, off, fb.pose.species) || !readPod(state, off, st) ||
                !readPod(state, off, fb.vel) || !readPod(state, off, fb.flee_timer) ||
                !readPod(state, off, fb.rest_phase) || !readPod(state, off, fb.volume_index) ||
                !readPod(state, off, fb.safe_pos)) {
                return false;
            }
            if (fb.pose.species >= sc || st >= static_cast<uint8_t>(FishState::Count)) {
                return false;
            }
            fb.pose.state = static_cast<FishState>(st);
        }
        if (off != state.size()) return false;
        remap.apply(next, [](auto& row) -> uint16_t& { return row.pose.species; });
        // Density updates merge by species, then by the original candidate order.
        std::stable_sort(next.begin(), next.end(), [](const auto& a, const auto& b) {
            return a.pose.species < b.pose.species;
        });
        settings_ = ns;
        has_step_ = nh;
        needs_rebuild_ = nr;
        habitat_revision_ = 0;
        current_step_ = nstep;
        fish_ = std::move(next);
        for (FishBody& fb : fish_) {
            settle(fb);
            hold(fb);
        }
        alpha_ = 1.0f;
        syncPoses();
        updateStats();
        return true;
    }

  private:
    struct FishBody {
        FishPose pose;
        Vec3 vel{0.0f, 0.0f, 0.0f};
        Vec3 safe_pos{0.0f, 0.0f, 0.0f};
        float flee_timer = 0.0f;
        float rest_phase = 0.0f;
        uint32_t volume_index = 0;
        // Fixed by seed and key, so not saved: place in the school, layer, own height.
        Vec3 slot{0.0f, 0.0f, 0.0f};
        float depth = 0.5f;
        float own = 0.0f;
        Vec3 prev_at{0.0f, 0.0f, 0.0f}; // for the picture between two steps
        float prev_yaw = 0.0f;
        float prev_phase = 0.0f;
    };

    static void hold(FishBody& fb) {
        fb.prev_at = fb.pose.at;
        fb.prev_yaw = fb.pose.yaw;
        fb.prev_phase = fb.pose.tail_phase;
    }

    static WaterVolume volumeFor(const FishInput& input, uint32_t idx) {
        if (!input.volumes.empty()) {
            return input.volumes[idx % input.volumes.size()];
        }
        return input.volume;
    }

    // The water column at a point of a volume; without a query the volume is a box.
    static WaterSample column(const FishInput& input, const WaterVolume& v, float x, float z) {
        if (input.water) {
            return input.water->sample(x, z);
        }
        WaterSample ws;
        ws.in_water = std::fabs(x - v.center.x) <= v.half_extent.x &&
                      std::fabs(z - v.center.z) <= v.half_extent.z;
        ws.surface_y = v.surface_y;
        ws.bed_y = v.bed_y;
        ws.current_mps = v.current_mps;
        return ws;
    }

    static bool swimmable(const WaterSample& ws) {
        return ws.in_water && ws.surface_y - ws.bed_y >= kMinDepth;
    }

    static bool inside(const WaterVolume& v, const Vec3& p) {
        return std::fabs(p.x - v.center.x) <= v.half_extent.x &&
               std::fabs(p.z - v.center.z) <= v.half_extent.z;
    }

    // Height of a fish in its column: schools keep to one layer, members differ a little.
    static float layer(const FishBody& fb, const WaterSample& ws) {
        const float lo = ws.bed_y + 0.15f;
        const float hi = std::max(lo + 0.05f, ws.surface_y - 0.15f);
        return std::clamp(lo + fb.depth * (hi - lo) + fb.own, lo, hi);
    }

    static float radiusOf(const FishSpecies& sp) {
        return 1.2f * sp.look.length_m * std::sqrt(static_cast<float>(kSchoolSize));
    }

    void settle(FishBody& fb) const {
        const LiveWorld::EntityKey school{fb.pose.school, {0, 0}, 0};
        const float radius = radiusOf(species_[fb.pose.species]);
        fb.depth = 0.2f + 0.6f * LiveWorld::random01(settings_.seed, school, 6);
        fb.own = (LiveWorld::random01(settings_.seed, fb.pose.key, 7) - 0.5f) * radius;
        // Sunflower places: no two members of a school in the same spot.
        const float i = static_cast<float>(fb.pose.key.candidate % kSchoolSize);
        const float a = i * 2.39996f;
        const float d = radius * std::sqrt((i + 0.5f) / static_cast<float>(kSchoolSize));
        fb.slot = Vec3(std::sin(a) * d, 0.0f, std::cos(a) * d);
    }

    // A place for a whole school. False: this volume has no water deep enough.
    bool findPlace(const FishInput& input, const LiveWorld::EntityKey& school, uint32_t vi,
                   Vec3& out) const {
        const WaterVolume v = volumeFor(input, vi);
        const uint32_t salt = input.relocate ? 1000u + static_cast<uint32_t>(current_step_ & 0xffff) : 20u;
        bool found = false;
        for (uint32_t k = 0; k < 48; ++k) {
            const float x = v.center.x + (LiveWorld::random01(settings_.seed, school, salt + k * 2) * 2.0f - 1.0f) *
                                             v.half_extent.x * 0.9f;
            const float z = v.center.z + (LiveWorld::random01(settings_.seed, school, salt + k * 2 + 1) * 2.0f - 1.0f) *
                                             v.half_extent.z * 0.9f;
            if (!swimmable(column(input, v, x, z))) continue;
            const bool far = !input.relocate ||
                             std::hypot(x - input.viewer.x, z - input.viewer.z) >= 40.0f;
            if (far || !found) out = Vec3(x, 0.0f, z);
            found = true;
            if (far) break;
        }
        return found;
    }

    void rebuild(const FishInput& input, int64_t target_step) {
        // A population edit or a moved volume keeps the living; a clock jump does not.
        std::vector<FishBody> previous; // ordered by species, then candidate
        if ((needs_rebuild_ || input.relocate) && !input.clock.jumped && target_step >= current_step_) {
            previous.swap(fish_);
        }
        fish_.clear();
        const uint32_t cap = std::min<uint32_t>(settings_.max_fish, 2000u);
        const uint32_t vol_count = input.volumes.empty() ? 1u : static_cast<uint32_t>(input.volumes.size());
        std::vector<float> area(vol_count);
        float total_area = 0.0f;
        for (uint32_t i = 0; i < vol_count; ++i) {
            const WaterVolume v = volumeFor(input, i);
            total_area += 4.0f * std::max(0.0f, v.half_extent.x) * std::max(0.0f, v.half_extent.z);
            area[i] = total_area;
        }
        const float full = settings_.density > 0.0f ? 200.0f * settings_.density : 0.0f;
        const uint32_t baseShare = full > 0.0f && total_area > 0.0f
            ? std::max(1u, static_cast<uint32_t>(full * std::min(1.0f, total_area / kFullArea)))
            : 0u;

        size_t cursor = 0;
        for (uint16_t si = 0; si < static_cast<uint16_t>(species_.size()) && fish_.size() < cap; ++si) {
            const FishSpecies& sp = species_[si];
            while (cursor < previous.size() && previous[cursor].pose.species < si) ++cursor;
            size_t last = cursor;
            while (last < previous.size() && previous[last].pose.species == si) ++last;
            const auto share = static_cast<uint32_t>(std::lround(baseShare * sp.catalogDensity));
            if (!sp.enabled || share == 0) {
                continue;
            }
            // A moving view clips the same lake differently: that alone removes nobody.
            const uint32_t known = input.relocate && last > cursor
                ? previous[last - 1].pose.key.candidate + 1 : 0u;
            for (uint32_t first = 0; first < std::max(share, known) && fish_.size() < cap;
                 first += kSchoolSize) {
                const uint64_t school_id = LiveWorld::mix(
                    sp.source_id ^ settings_.seed ^ (uint64_t(first / kSchoolSize + 1) << 32));
                const LiveWorld::EntityKey skey{school_id, {0, 0}, 0};
                size_t from = cursor;
                while (from < last && previous[from].pose.key.candidate < first) ++from;
                size_t to = from;
                Vec3 center(0.0f, 0.0f, 0.0f);
                while (to < last && previous[to].pose.key.candidate < first + kSchoolSize) {
                    center = center + previous[to].pose.at;
                    ++to;
                }
                uint32_t vi = 0;
                bool keep = to > from;
                if (keep) {
                    center = center * (1.0f / static_cast<float>(to - from));
                    vi = previous[from].volume_index % vol_count;
                    if (input.relocate) {
                        for (vi = 0; vi < vol_count; ++vi) {
                            const WaterVolume v = volumeFor(input, vi);
                            if (inside(v, center) && swimmable(column(input, v, center.x, center.z))) break;
                        }
                        keep = vi < vol_count;
                    }
                }
                if (!keep) {
                    if (first >= share) continue;
                    const float pick = LiveWorld::random01(settings_.seed, skey, 10) * total_area;
                    vi = 0;
                    while (vi + 1 < vol_count && area[vi] < pick) ++vi;
                    bool placed = false;
                    for (uint32_t n = 0; n < vol_count && !placed; ++n) {
                        placed = findPlace(input, skey, (vi + n) % vol_count, center);
                        if (placed) vi = (vi + n) % vol_count;
                    }
                    if (!placed) continue;
                }
                const float ang = LiveWorld::random01(settings_.seed, skey, 4) * kTwoPi;
                const uint32_t end = std::min(first + kSchoolSize, std::max(share, keep ? known : 0u));
                for (uint32_t i = first; i < end && fish_.size() < cap; ++i) {
                    const LiveWorld::EntityKey key{sp.source_id, {static_cast<int32_t>(i % 16), 0}, i};
                    while (from < to && previous[from].pose.key.candidate < i) ++from;
                    if (keep && from < to && previous[from].pose.key == key) {
                        fish_.push_back(previous[from]);
                        fish_.back().volume_index = vi;
                        continue;
                    }
                    if (i >= share) continue;
                    const WaterVolume v = volumeFor(input, vi);
                    FishBody fb;
                    fb.pose.key = key;
                    fb.pose.school = school_id;
                    fb.pose.species = si;
                    settle(fb);
                    Vec3 at = center + fb.slot;
                    WaterSample ws = column(input, v, at.x, at.z);
                    if (!inside(v, at) || !swimmable(ws)) {
                        at = center;
                        ws = column(input, v, at.x, at.z);
                        if (!swimmable(ws)) continue;
                    }
                    if (input.spawnFilter.allows &&
                        !input.spawnFilter.allows(sp.id.c_str(), at.x, at.z, input.spawnFilter.user)) {
                        continue;
                    }
                    at.y = layer(fb, ws);
                    fb.pose.at = at;
                    fb.safe_pos = at;
                    fb.pose.yaw = ang;
                    fb.pose.state = FishState::School;
                    fb.vel = Vec3(std::sin(ang) * sp.cruise_mps, 0.0f, std::cos(ang) * sp.cruise_mps);
                    fb.rest_phase = LiveWorld::random01(settings_.seed, skey, 5);
                    fb.volume_index = vi;
                    hold(fb);
                    fish_.push_back(fb);
                }
            }
        }
        syncPoses();
        current_step_ = target_step;
        has_step_ = true;
        needs_rebuild_ = false;
        updateStats();
    }

    // The school has no state of its own: its centre and heading are those of its members, so a
    // saved flock continues and a startled one regroups where it fled to.
    void stepOnce(const FishInput& input, int64_t step) {
        const bool is_night = (input.clock.day_fraction < 0.22f || input.clock.day_fraction > 0.80f);
        for (size_t first = 0; first < fish_.size();) {
            size_t end = first;
            Vec3 center(0.0f, 0.0f, 0.0f), drift(0.0f, 0.0f, 0.0f);
            while (end < fish_.size() && fish_[end].pose.school == fish_[first].pose.school) {
                center = center + fish_[end].pose.at;
                drift = drift + fish_[end].vel;
                ++end;
            }
            const float inv = 1.0f / static_cast<float>(end - first);
            stepSchool(input, step, first, end, center * inv, drift * inv, is_night);
            first = end;
        }
    }

    void stepSchool(const FishInput& input, int64_t step, size_t first, size_t end,
                    const Vec3& center, const Vec3& drift, bool is_night) {
        const WaterVolume v = volumeFor(input, fish_[first].volume_index);
        const FishSpecies& sp = species_[fish_[first].pose.species];
        const LiveWorld::EntityKey skey{fish_[first].pose.school, {0, 0}, 0};
        const WaterSample here = column(input, v, center.x, center.z);
        const Vec3 current = here.in_water ? here.current_mps : v.current_mps;

        const Vec3 own = drift - current;
        float heading = own.x * own.x + own.z * own.z > 1e-4f
            ? std::atan2(own.x, own.z) : LiveWorld::random01(settings_.seed, skey, 4) * kTwoPi;
        // Wander: a slow turn that changes every few seconds.
        heading += (LiveWorld::random01(settings_.seed, skey, 100u + static_cast<uint32_t>((step / 40) & 0xffff)) -
                    0.5f) * kDt;
        const float ahead = radiusOf(sp) + 1.5f;
        const auto open = [&](float h) {
            const Vec3 p(center.x + std::sin(h) * ahead, 0.0f, center.z + std::cos(h) * ahead);
            return inside(v, p) && swimmable(column(input, v, p.x, p.z));
        };
        if (!inside(v, center)) {
            heading = std::atan2(v.center.x - center.x, v.center.z - center.z);
        } else if (!open(heading)) {
            const float side = LiveWorld::random01(settings_.seed, skey, 11) < 0.5f ? -1.0f : 1.0f;
            float turn = side * 3.1f;
            for (float a : {0.5f, 1.0f, 1.6f, 2.3f}) {
                if (open(heading + side * a)) { turn = side * a; break; }
                if (open(heading - side * a)) { turn = -side * a; break; }
            }
            heading += std::clamp(turn, -0.5f, 0.5f);
        }
        const Vec3 dir(std::sin(heading), 0.0f, std::cos(heading));

        for (size_t i = first; i < end; ++i) {
            FishBody& fb = fish_[i];
            hold(fb);
            Vec3 push(0.0f, 0.0f, 0.0f);
            bool startled = false;
            for (const Threat& t : input.threats) {
                const float dx = fb.pose.at.x - t.at.x;
                const float dz = fb.pose.at.z - t.at.z;
                const float rad = sp.flee_dist_m + t.radius;
                const float d_sq = dx * dx + dz * dz;
                if (d_sq <= rad * rad) {
                    const float len = std::max(1e-4f, std::sqrt(d_sq));
                    push.x += dx / len;
                    push.z += dz / len;
                    startled = true;
                }
            }
            if (startled) {
                fb.flee_timer = 2.5f;
            } else {
                fb.flee_timer = std::max(0.0f, fb.flee_timer - kDt);
            }
            fb.pose.state = fb.flee_timer > 0.0f ? FishState::Flee
                : (is_night && fb.rest_phase > 0.35f ? FishState::Rest : FishState::School);

            float tail = 1.0f;
            if (startled) {
                const float len = std::max(1e-4f, std::sqrt(push.x * push.x + push.z * push.z));
                fb.vel = Vec3(push.x / len * sp.flee_mps, 0.0f, push.z / len * sp.flee_mps) + current;
                tail = 2.0f;
            } else {
                Vec3 pull = (center + fb.slot - fb.pose.at) * 0.8f;
                pull.y = 0.0f;
                const float limit = 1.2f * sp.cruise_mps;
                const float len = std::sqrt(pull.x * pull.x + pull.z * pull.z);
                if (len > limit) pull = pull * (limit / len);
                float pace = sp.cruise_mps;
                if (fb.pose.state == FishState::Rest) {
                    pace *= 0.1f;
                    pull = pull * 0.2f;
                    tail = 0.2f;
                }
                fb.vel = fb.vel * 0.85f + (dir * pace + pull + current) * 0.15f;
            }
            fb.pose.tail_phase = std::fmod(fb.pose.tail_phase + kTwoPi * sp.tail_hz * tail * kDt, kTwoPi);

            Vec3 cand = fb.pose.at + fb.vel * kDt;
            const auto keep = [](float to, float from, float mid, float half) {
                return std::clamp(to, std::min(from, mid - half), std::max(from, mid + half));
            };
            cand.x = keep(cand.x, fb.pose.at.x, v.center.x, v.half_extent.x);
            cand.z = keep(cand.z, fb.pose.at.z, v.center.z, v.half_extent.z);
            const WaterSample ws = column(input, v, cand.x, cand.z);
            if (input.water ? swimmable(ws) : true) {
                const float lo = ws.bed_y + 0.15f;
                const float hi = std::max(lo + 0.05f, ws.surface_y - 0.15f);
                const float rise = std::clamp(layer(fb, ws) - fb.pose.at.y, -0.3f * kDt, 0.3f * kDt);
                cand.y = std::clamp(fb.pose.at.y + rise, lo, hi);
                fb.pose.at = cand;
                fb.safe_pos = cand;
            } else {
                // The shore: stay, and turn back to the school.
                Vec3 back(center.x - fb.pose.at.x, 0.0f, center.z - fb.pose.at.z);
                const float len = std::sqrt(back.x * back.x + back.z * back.z);
                fb.vel = len > 0.1f ? back * (0.5f * sp.cruise_mps / len) : dir * (0.5f * sp.cruise_mps);
                fb.pose.at = fb.safe_pos;
            }
            const Vec3 swim = fb.vel - current; // it faces where it swims, not where it drifts
            fb.pose.speed_mps = std::sqrt(fb.vel.x * fb.vel.x + fb.vel.z * fb.vel.z);
            if (swim.x * swim.x + swim.z * swim.z > 1e-4f) {
                fb.pose.yaw = std::atan2(swim.x, swim.z);
            }
            fb.pose.pitch = 0.0f;
        }
    }

    void syncPoses() {
        poses_.resize(fish_.size());
        for (size_t i = 0; i < fish_.size(); ++i) {
            const FishBody& fb = fish_[i];
            FishPose& p = poses_[i];
            p = fb.pose;
            if (alpha_ >= 1.0f) continue;
            p.at = fb.prev_at + (fb.pose.at - fb.prev_at) * alpha_;
            p.yaw = fb.prev_yaw + std::remainder(fb.pose.yaw - fb.prev_yaw, kTwoPi) * alpha_;
            const float beat = fb.pose.tail_phase - fb.prev_phase;
            p.tail_phase = std::fmod(fb.prev_phase + (beat < 0.0f ? beat + kTwoPi : beat) * alpha_, kTwoPi);
        }
    }

    void updateStats() {
        stats_.total = static_cast<uint32_t>(fish_.size());
        stats_.schooling = 0;
        stats_.fleeing = 0;
        stats_.resting = 0;
        for (const FishBody& fb : fish_) {
            if (fb.pose.state == FishState::Flee) ++stats_.fleeing;
            else if (fb.pose.state == FishState::Rest) ++stats_.resting;
            else ++stats_.schooling;
        }
    }

    FishSettings settings_;
    std::vector<FishSpecies> species_;
    std::vector<FishBody> fish_;
    std::vector<FishPose> poses_;
    FishStats stats_;
    bool has_step_ = false;
    uint64_t habitat_revision_ = 0;
    bool needs_rebuild_ = true;
    int64_t current_step_ = 0;
    float alpha_ = 1.0f; // where the picture is between the last two steps
};

} // namespace
} // namespace Fauna::Fish

namespace Fauna {

std::unique_ptr<FishWorld> makeFishWorld() {
    return std::make_unique<Fish::FishWorldImpl>();
}

} // namespace Fauna
