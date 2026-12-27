#include "../SpeciesRemap.h"
#include "AnimalWorldImpl.h"
#include "../FaunaBehaviors.h"

#include "LiveWorld/EntityKey.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>

namespace Fauna::Animals {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kFastDt = 0.1f;      // 10 Hz
constexpr float kRecordDt = 5.0f;    // 0.2 Hz
constexpr float kFormMargin = 1.15f; // 15% hysteresis margin
constexpr int kMaxCatchUpHops = 12;  // bounded wake-up work
constexpr float kHerdMaxRadiusM = 25.0f;

constexpr uint32_t kSnapMagic = 0x4D494E41u; // "ANIM"
constexpr uint32_t kSnapVersion = 4u;

constexpr uint32_t kStreamPosX = 10;
constexpr uint32_t kStreamPosZ = 11;
constexpr uint32_t kStreamYaw = 12;
constexpr uint32_t kStreamScale = 13;
constexpr uint32_t kStreamHunger = 14;
constexpr uint32_t kStreamThirst = 15;
constexpr uint32_t kStreamTired = 16;

float clamp01(float v) {
    return std::clamp(v, 0.0f, 1.0f);
}

float lerpF(float a, float b, float t) {
    return a + (b - a) * t;
}

float distXZ(const Vec3& a, const Vec3& b) {
    const float dx = a.x - b.x;
    const float dz = a.z - b.z;
    return std::sqrt(dx * dx + dz * dz);
}

bool isFiniteVec(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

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

void writeStr(std::vector<uint8_t>& buf, const std::string& s) {
    const uint32_t n = static_cast<uint32_t>(s.size());
    writePod(buf, n);
    buf.insert(buf.end(), s.begin(), s.end());
}

bool readStr(std::span<const uint8_t> data, size_t& off, std::string& out) {
    uint32_t n = 0;
    if (!readPod(data, off, n) || off + n > data.size()) {
        return false;
    }
    out.assign(reinterpret_cast<const char*>(data.data() + off), n);
    off += n;
    return true;
}

void writeKey(std::vector<uint8_t>& buf, const LiveWorld::EntityKey& k) {
    writePod(buf, k.source);
    writePod(buf, k.cell.x);
    writePod(buf, k.cell.z);
    writePod(buf, k.candidate);
}

bool readKey(std::span<const uint8_t> data, size_t& off, LiveWorld::EntityKey& k) {
    return readPod(data, off, k.source) && readPod(data, off, k.cell.x) &&
           readPod(data, off, k.cell.z) && readPod(data, off, k.candidate);
}

} // namespace

int64_t AnimalWorldImpl::fastStepFor(double seconds) {
    return static_cast<int64_t>(std::floor(seconds * 10.0 + 1e-9));
}

int64_t AnimalWorldImpl::recordStepFor(double seconds) {
    return static_cast<int64_t>(std::floor(seconds / 5.0 + 1e-9));
}

bool AnimalWorldImpl::keyLess(const LiveWorld::EntityKey& a, const LiveWorld::EntityKey& b) {
    return std::tie(a.source, a.cell.x, a.cell.z, a.candidate) <
           std::tie(b.source, b.cell.x, b.cell.z, b.candidate);
}

float AnimalWorldImpl::wrapAngle(float a) {
    float r = std::fmod(a, kTwoPi);
    if (r < 0.0f) {
        r += kTwoPi;
    }
    return r;
}

float AnimalWorldImpl::angleDiff(float from, float to) {
    float d = std::fmod(to - from, kTwoPi);
    if (d > kPi) {
        d -= kTwoPi;
    } else if (d < -kPi) {
        d += kTwoPi;
    }
    return d;
}

AnimalWorldImpl::AnimalWorldImpl() {
    records_.reserve(256);
    near_indices_.reserve(128);
    scratch_order_.reserve(256);
    herd_centers_.reserve(64);
    pending_disturbs_.reserve(16);
    poses_.reserve(128);
    intakes_.reserve(64);
}

bool AnimalWorldImpl::setSpecies(const std::string& json_text, std::string& error) {
    AnimalSpecies parsed;
    if (!parseAnimalSpecies(json_text, parsed, error)) {
        return false;
    }
    const auto it = std::find_if(species_.begin(), species_.end(),
                                 [&](const AnimalSpecies& s) { return s.id == parsed.id; });
    if (it != species_.end()) {
        *it = std::move(parsed);
    } else {
        species_.push_back(std::move(parsed));
    }
    if (has_step_) {
        density_changed_ = true;
    } else {
        needs_rebuild_ = true;
    }
    return true;
}

bool AnimalWorldImpl::enableSpecies(const std::string& id, bool enabled) {
    const auto it = std::find_if(species_.begin(), species_.end(),
                                 [&](const AnimalSpecies& s) { return s.id == id; });
    if (it == species_.end()) {
        return false;
    }
    if (it->enabled != enabled) {
        it->enabled = enabled;
        density_changed_ = true;
    }
    return true;
}

std::vector<AnimalSpeciesInfo> AnimalWorldImpl::species() const {
    std::vector<AnimalSpeciesInfo> out;
    out.reserve(species_.size());
    for (const AnimalSpecies& s : species_) {
        out.push_back(s.toInfo());
    }
    return out;
}

void AnimalWorldImpl::configure(const AnimalSettings& settings) {
    if (settings_.attack_player != settings.attack_player ||
        settings_.enabled != settings.enabled || settings_.seed != settings.seed ||
        settings_.density != settings.density || settings_.light_m != settings.light_m ||
        settings_.full_m != settings.full_m || settings_.max_light != settings.max_light ||
        settings_.max_full != settings.max_full || settings_.region_m != settings.region_m ||
        !(settings_.region_centre == settings.region_centre)) {
        const bool pop_changed =
            settings_.enabled != settings.enabled || settings_.seed != settings.seed ||
            settings_.region_m != settings.region_m ||
            !(settings_.region_centre == settings.region_centre);
        density_changed_ |= settings_.density != settings.density;
        settings_ = settings;
        if (pop_changed) {
            needs_rebuild_ = true;
        }
    }
}

AnimalSettings AnimalWorldImpl::settings() const {
    return settings_;
}

void AnimalWorldImpl::rebuild(const AnimalInput& input, int64_t fast_step, int64_t record_step,
                              bool keep_living) {
    // Keys are drawn in a fixed order, so another density is a longer or shorter prefix of
    // the same animals. With keep_living those that stay keep their place and state.
    std::vector<Record> living; // sorted by key, like records_
    if (keep_living) living.swap(records_);
    std::vector<uint8_t> kept(living.size(), 0);
    records_.clear();
    near_indices_.clear();
    herd_centers_.clear();
    pending_disturbs_.clear();
    intakes_.clear();
    poses_.clear();
    record_cursor_ = 0;

    if (settings_.enabled && settings_.density > 0.0f && settings_.region_m > 0.0f) {
        const float side_km = (settings_.region_m * 2.0f) / 1000.0f;
        const float area_km2 = std::max(0.01f, side_km * side_km);

        for (uint16_t si = 0; si < static_cast<uint16_t>(species_.size()); ++si) {
            const AnimalSpecies& sp = species_[si];
            if (!sp.enabled || sp.density_per_km2 <= 0.0f) {
                continue;
            }
            const uint32_t target = std::clamp(
                static_cast<uint32_t>(std::lround(sp.density_per_km2 * area_km2 * settings_.density)),
                1u, 10000u);
            const uint32_t avg_herd =
                static_cast<uint32_t>(std::max(1, (sp.herd_min + sp.herd_max) / 2));

            uint32_t created = 0;
            uint32_t herd_idx = 0;
            while (created < target) {
                const uint32_t count_in_herd = std::min(avg_herd, target - created);
                const uint64_t herd_id = LiveWorld::mix(sp.source_id ^ (uint64_t(herd_idx) << 16) ^
                                                        settings_.seed);
                const LiveWorld::EntityKey hkey{sp.source_id, {int32_t(herd_idx), 0}, 0};
                const float hx = settings_.region_centre.x +
                                 (LiveWorld::random01(settings_.seed, hkey, kStreamPosX) * 2.0f - 1.0f) *
                                     settings_.region_m * 0.9f;
                const float hz = settings_.region_centre.z +
                                 (LiveWorld::random01(settings_.seed, hkey, kStreamPosZ) * 2.0f - 1.0f) *
                                     settings_.region_m * 0.9f;

                for (uint32_t m = 0; m < count_in_herd; ++m) {
                    const float ox = (LiveWorld::random01(settings_.seed,
                                                          {sp.source_id, {int32_t(herd_idx), 0}, m + 1},
                                                          kStreamPosX) -
                                      0.5f) *
                                     16.0f;
                    const float oz = (LiveWorld::random01(settings_.seed,
                                                          {sp.source_id, {int32_t(herd_idx), 0}, m + 1},
                                                          kStreamPosZ) -
                                      0.5f) *
                                     16.0f;
                    const float px = hx + ox;
                    const float pz = hz + oz;
                    if (input.spawnFilter.allows &&
                        !input.spawnFilter.allows(sp.id.c_str(), px, pz, input.spawnFilter.user)) {
                        ++created;
                        continue;
                    }
                    const LiveWorld::EntityKey key{sp.source_id, LiveWorld::cellAt(px, pz),
                                                   created + 1};
                    if (input.ledger &&
                        input.ledger->holds(key, LiveWorld::ChangeKind::Removed,
                                            input.clock.seconds)) {
                        ++created;
                        continue;
                    }
                    if (keep_living) {
                        const auto old = std::lower_bound(
                            living.begin(), living.end(), key,
                            [](const Record& a, const LiveWorld::EntityKey& k) { return keyLess(a.key, k); });
                        if (old != living.end() && old->key == key) {
                            kept[size_t(old - living.begin())] = 1;
                            records_.push_back(*old);
                            ++created;
                            continue;
                        }
                        // Nobody appears out of nothing in front of the viewer.
                        if (distXZ(Vec3(px, 0.0f, pz), input.viewer.at) < settings_.light_m) {
                            ++created;
                            continue;
                        }
                    }

                    float ground_y = settings_.region_centre.y;
                    if (input.environment) {
                        const auto es = input.environment->sample(
                            Vec3(px, ground_y, pz), input.clock, LiveWorld::kGround | LiveWorld::kSlope);
                        if (es.slope_deg.known && es.slope_deg.value > sp.max_slope_deg) {
                            ++created;
                            continue;
                        }
                        if (es.ground_y.known) {
                            ground_y = es.ground_y.value;
                        }
                    }

                    Record r;
                    r.key = key;
                    r.herd = herd_id;
                    r.species = si;
                    r.form = AnimalForm::Record;
                    r.act = AnimalAct::Rest;
                    r.pos = Vec3(px, ground_y, pz);
                    r.prev_pos = r.pos;
                    r.ground_y = ground_y;
                    r.yaw = LiveWorld::random01(settings_.seed, key, kStreamYaw) * kTwoPi;
                    r.prev_yaw = r.yaw;
                    r.scale = lerpF(0.92f, 1.08f,
                                    LiveWorld::random01(settings_.seed, key, kStreamScale));
                    const auto& variation = sp.model_spec.variation;
                    if (variation.active) {
                        r.scale = variation.scale(settings_.seed, key);
                    }
                    r.needs.hunger =
                        LiveWorld::random01(settings_.seed, key, kStreamHunger) * 0.4f;
                    r.needs.thirst =
                        LiveWorld::random01(settings_.seed, key, kStreamThirst) * 0.4f;
                    r.needs.tiredness =
                        LiveWorld::random01(settings_.seed, key, kStreamTired) * 0.3f;
                    r.last_record_step = record_step;
                    records_.push_back(r);
                    ++created;
                }
                ++herd_idx;
            }
        }
    }

    // Nor does anybody vanish there: the surplus leaves at a later change, out of sight.
    for (size_t i = 0; i < living.size(); ++i) {
        if (!kept[i] && !living[i].dead && living[i].form != AnimalForm::Record &&
            species_[living[i].species].enabled) {
            records_.push_back(living[i]);
        }
    }

    std::sort(records_.begin(), records_.end(),
              [](const Record& a, const Record& b) { return keyLess(a.key, b.key); });

    current_fast_step_ = fast_step;
    current_record_step_ = record_step;
    last_seconds_ = input.clock.seconds;
    has_step_ = true;
    needs_rebuild_ = false;
    density_changed_ = false;
    ++stats_.rebuilds;
    stats_.steps = 0;
    stats_.record_steps = 0;

    updateForms(input, record_step);
    rebuildPoses(input.clock.seconds);
}

void AnimalWorldImpl::updateForms(const AnimalInput& input, int64_t record_step) {
    near_indices_.clear();
    scratch_order_.clear();
    const Vec3 vat = input.viewer.at;
    const float full_enter = settings_.full_m;
    const float full_exit = settings_.full_m * kFormMargin;
    const float light_enter = settings_.light_m;
    const float light_exit = settings_.light_m * kFormMargin;

    for (size_t i = 0; i < records_.size(); ++i) {
        Record& r = records_[i];
        if (r.dead) {
            r.form = AnimalForm::Record;
            continue;
        }
        const float d = distXZ(r.pos, vat);
        const bool want_light =
            (r.form == AnimalForm::Record) ? (d <= light_enter) : (d <= light_exit);
        if (want_light) {
            scratch_order_.push_back(i);
        } else {
            r.form = AnimalForm::Record;
        }
    }

    // Sort candidates nearest-first to enforce max_full and max_light cleanly.
    std::sort(scratch_order_.begin(), scratch_order_.end(), [&](size_t a, size_t b) {
        const float da = distXZ(records_[a].pos, vat);
        const float db = distXZ(records_[b].pos, vat);
        if (da != db) {
            return da < db;
        }
        return keyLess(records_[a].key, records_[b].key);
    });

    uint32_t full_used = 0;
    uint32_t light_used = 0;
    for (size_t idx : scratch_order_) {
        Record& r = records_[idx];
        const float d = distXZ(r.pos, vat);
        const AnimalForm prev_form = r.form;
        const bool want_full =
            (r.form == AnimalForm::Full) ? (d <= full_exit) : (d <= full_enter);

        if (want_full && full_used < settings_.max_full) {
            r.form = AnimalForm::Full;
            ++full_used;
            near_indices_.push_back(idx);
        } else if (light_used < settings_.max_light) {
            r.form = AnimalForm::Light;
            ++light_used;
            near_indices_.push_back(idx);
        } else {
            r.form = AnimalForm::Record;
        }

        // Catch up any waking Record cleanly without jumping!
        if (prev_form == AnimalForm::Record && r.form != AnimalForm::Record &&
            record_step > r.last_record_step) {
            catchUpRecord(r, input, record_step);
        }
    }

    stats_.records = static_cast<uint32_t>(records_.size());
    stats_.light = light_used;
    stats_.full = full_used;
}

void AnimalWorldImpl::catchUpRecord(Record& r, const AnimalInput& input,
                                    int64_t target_record_step) {
    const int64_t gap = target_record_step - r.last_record_step;
    if (gap <= 0) {
        return;
    }
    const int hops = static_cast<int>(std::min<int64_t>(gap, kMaxCatchUpHops));
    const float hop_dt = (static_cast<float>(gap) * kRecordDt) / static_cast<float>(hops);
    for (int h = 0; h < hops; ++h) {
        stepRecordCoarse(r, input, input.clock, hop_dt);
    }
    r.last_record_step = target_record_step;
    r.prev_pos = r.pos;
    r.prev_yaw = r.yaw;
    r.prev_stride = r.stride;
}

// Heading of a calm walk: another one every 48 s cycle, shared by the herd, and back inside
// when the region ends. A fixed heading would carry everybody off the land within hours.
float AnimalWorldImpl::strollYaw(const Record& r, double seconds) const {
    const Vec3& c = settings_.region_centre;
    const float edge = settings_.region_m * 0.95f;
    if (std::fabs(r.pos.x - c.x) > edge || std::fabs(r.pos.z - c.z) > edge) {
        return std::atan2(c.x - r.pos.x, c.z - r.pos.z);
    }
    const LiveWorld::EntityKey herd{r.herd, {0, 0}, 0};
    const auto cycle = static_cast<uint32_t>(static_cast<int64_t>(std::floor(seconds / 48.0)) & 0xffffff);
    return wrapAngle(LiveWorld::random01(settings_.seed, herd, 1000u + cycle) * kTwoPi);
}

void AnimalWorldImpl::stepRecordCoarse(Record& r, const AnimalInput& input,
                                       const LiveWorld::ClockSample& clock, float dt) {
    const AnimalSpecies& sp = species_[r.species];
    if (r.climb.height > 0) {
        // Off-screen records have no bark contact. Resume on the last known ground.
        r.climb = {};
        r.pos.y = r.ground_y;
        r.prev_pos = r.pos;
        r.up = Vec3(0, 1, 0);
    }
    r.decision = {};
    r.memory = Cue::None;
    // Needs follow the whole gap; a walk never turns into a leap.
    const float move_dt = std::min(dt, 60.0f);
    r.needs.hunger = clamp01(r.needs.hunger + sp.hunger_rate_per_s * dt);
    r.needs.thirst = clamp01(r.needs.thirst + sp.thirst_rate_per_s * dt);
    r.needs.tiredness = clamp01(r.needs.tiredness + sp.tire_rate_per_s * dt);

    const bool is_night = (clock.day_fraction < 0.22f || clock.day_fraction > 0.80f);
    if (sp.diurnal && is_night) {
        r.act = AnimalAct::Sleep;
        r.needs.tiredness = clamp01(r.needs.tiredness - dt * 0.0002f);
        r.speed_mps = 0.0f;
        return;
    }

    // Thirsty: seek water via Habitat (at least once per day).
    if (r.needs.thirst > 0.35f && input.habitat) {
        const LiveWorld::Place wp =
            input.habitat->find(LiveWorld::Resource::Water, r.pos, 250.0f, clock);
        if (wp.known && wp.found) {
            r.leaving_dry = 0;
            const float d = distXZ(r.pos, wp.at);
            if (d <= 2.5f) {
                r.act = AnimalAct::Drink;
                r.needs.thirst = clamp01(r.needs.thirst - dt * 0.05f);
                r.speed_mps = 0.0f;
                return;
            }
            const Vec3 dir(wp.at.x - r.pos.x, 0.0f, wp.at.z - r.pos.z);
            const float len = std::max(1e-4f, std::sqrt(dir.x * dir.x + dir.z * dir.z));
            const float step = std::min(d, sp.walk_mps * move_dt);
            r.pos.x += (dir.x / len) * step;
            r.pos.z += (dir.z / len) * step;
            r.yaw = std::atan2(dir.x, dir.z);
            r.act = AnimalAct::Walk;
            r.speed_mps = sp.walk_mps;
            return;
        }
        if (wp.known && !wp.found) {
            // Known dry region: leave gradually along heading.
            r.leaving_dry = 1;
            const float home = strollYaw(r, clock.seconds);
            if (std::fabs(r.pos.x - settings_.region_centre.x) > settings_.region_m * 0.95f ||
                std::fabs(r.pos.z - settings_.region_centre.z) > settings_.region_m * 0.95f) r.yaw = home;
            const float step = sp.walk_mps * move_dt;
            r.pos.x += std::sin(r.yaw) * step;
            r.pos.z += std::cos(r.yaw) * step;
            r.act = AnimalAct::Walk;
            r.speed_mps = sp.walk_mps;
            return;
        }
        // unknown: stay put (do NOT abandon region!)
        r.leaving_dry = 0;
    }

    // Hungry: graze if habitat has food.
    if (r.needs.hunger > 0.45f) {
        if (input.habitat) {
            const LiveWorld::Place fp = input.habitat->find(sp.food_kind, r.pos, 100.0f, clock);
            if (fp.known && fp.found) {
                const float d = distXZ(r.pos, fp.at);
                if (d <= 2.0f) {
                    r.act = AnimalAct::Graze;
                    const float ate = std::min(fp.amount, (sp.daily_intake_kg / 86400.0f) * dt * 6.0f);
                    r.needs.hunger = clamp01(r.needs.hunger - dt * 0.02f);
                    r.speed_mps = 0.0f;
                    if (ate > 0.0f) {
                        intakes_.push_back({r.key, r.pos, sp.food_kind, ate});
                    }
                    return;
                }
                const Vec3 dir(fp.at.x - r.pos.x, 0.0f, fp.at.z - r.pos.z);
                const float len = std::max(1e-4f, std::sqrt(dir.x * dir.x + dir.z * dir.z));
                const float step = std::min(d, sp.walk_mps * move_dt);
                r.pos.x += (dir.x / len) * step;
                r.pos.z += (dir.z / len) * step;
                r.yaw = std::atan2(dir.x, dir.z);
                r.act = AnimalAct::Walk;
                r.speed_mps = sp.walk_mps;
                return;
            }
        }
        r.act = AnimalAct::Graze;
        r.needs.hunger = clamp01(r.needs.hunger - dt * 0.01f);
        r.speed_mps = 0.0f;
        return;
    }

    // Calm 48s cycle in Record form too (H6): active ~66% of the day.
    {
        const float phase = LiveWorld::random01(settings_.seed, r.key, 41);
        const double cycle = std::fmod(clock.seconds + phase * 48.0, 48.0);
        if (cycle < 17.0) {
            r.act = AnimalAct::Walk;
            r.speed_mps = sp.walk_mps * 0.65f;
            const float step = r.speed_mps * move_dt;
            r.yaw = strollYaw(r, clock.seconds);
            const float nx = r.pos.x + std::sin(r.yaw) * step;
            const float nz = r.pos.z + std::cos(r.yaw) * step;
            if (!input.environment) {
                r.pos.x = nx;
                r.pos.z = nz;
            } else {
                const auto es = input.environment->sample(
                    Vec3(nx, r.ground_y, nz), clock, LiveWorld::kGround | LiveWorld::kSlope);
                if (!es.slope_deg.known || es.slope_deg.value <= sp.max_slope_deg) {
                    r.pos.x = nx;
                    r.pos.z = nz;
                    if (es.ground_y.known) {
                        r.ground_y = es.ground_y.value;
                        r.pos.y = r.ground_y;
                    }
                }
            }
            return;
        }
        if (!sp.predator && cycle < 32.0) {
            r.act = AnimalAct::Graze;
            r.speed_mps = 0.0f;
            return;
        }
    }

    r.act = AnimalAct::Rest;
    r.speed_mps = 0.0f;
}

void AnimalWorldImpl::buildHerdCenters(const AnimalInput& input) {
    herd_centers_.clear();
    for (size_t idx : near_indices_) {
        const Record& r = records_[idx];
        auto it = std::find_if(herd_centers_.begin(), herd_centers_.end(),
                               [&](const HerdCenter& h) { return h.herd == r.herd; });
        if (it == herd_centers_.end()) {
            herd_centers_.push_back({r.herd, r.pos, 1, 0, Vec3(0.0f, 0.0f, 1.0f)});
        } else {
            it->sum = it->sum + r.pos;
            ++it->count;
        }
    }

    // Mark herds startled by threats/disturbs/nearby predators so all members flee together.
    for (HerdCenter& h : herd_centers_) {
        if (h.count == 0) {
            continue;
        }
        const Vec3 center = h.sum * (1.0f / static_cast<float>(h.count));
        const bool is_night_herd =
            (input.clock.day_fraction < 0.22f || input.clock.day_fraction > 0.80f);
        const float moon = std::clamp(input.moon_light, 0.0f, 1.0f);
        // The darker the night, the closer they let someone come. Unknown moon: always 25 m.
        const float base_detect_m =
            (input.moon_light >= 0.0f && is_night_herd) ? (25.0f * (0.65f + 0.70f * moon)) : 25.0f;
        for (const Threat& t : input.threats) {
            if (t.audible) {
                h.heard |= (center - t.at).length() <= t.radius;
                continue;
            }
            if (distXZ(center, t.at) <= base_detect_m + t.radius) {
                if (Behaviors::sightBlocked(input, center, t.at)) {
                    h.blocked = true;
                    continue;
                }
                const float dx = center.x - t.at.x;
                const float dz = center.z - t.at.z;
                const float len = std::max(1e-4f, std::sqrt(dx * dx + dz * dz));
                h.startled = 1;
                h.flee_dir = Vec3(dx / len, 0.0f, dz / len);
                break;
            }
        }
        if (!h.startled) {
            for (const PendingDisturb& d : pending_disturbs_) {
                if (distXZ(center, d.at) <= d.radius + 20.0f) {
                    const float dx = center.x - d.at.x;
                    const float dz = center.z - d.at.z;
                    const float len = std::max(1e-4f, std::sqrt(dx * dx + dz * dz));
                    h.startled = 1;
                    h.flee_dir = Vec3(dx / len, 0.0f, dz / len);
                    break;
                }
            }
        }
        if (!h.startled) {
            for (size_t oi : near_indices_) {
                const Record& pred = records_[oi];
                if (pred.dead || pred.herd == h.herd || !species_[pred.species].predator) {
                    continue;
                }
                if (distXZ(center, pred.pos) <= 22.0f &&
                    !Behaviors::sightBlocked(input, center, pred.pos)) {
                    const float dx = center.x - pred.pos.x;
                    const float dz = center.z - pred.pos.z;
                    const float len = std::max(1e-4f, std::sqrt(dx * dx + dz * dz));
                    h.startled = 1;
                    h.flee_dir = Vec3(dx / len, 0.0f, dz / len);
                    break;
                }
            }
        }
    }
}

const AnimalWorldImpl::HerdCenter* AnimalWorldImpl::findHerdCenter(uint64_t herd) const {
    for (const HerdCenter& h : herd_centers_) {
        if (h.herd == herd) {
            return &h;
        }
    }
    return nullptr;
}

bool AnimalWorldImpl::attack(Record& r, const AnimalInput& input, double now, float dt,
                             float& speed, float& yaw) {
    const auto& sp = species_[r.species];
    auto phase = [&](HuntPhase p) { r.hunt_phase = static_cast<uint8_t>(p); };
    auto finish = [&] {
        r.attacking = false;
        r.attack_player_target = false;
        r.prey_key = {};
        r.pursuit_s = 0.f;
        r.lunge_s = 0.f;
        r.hunt_timer = sp.cooldown_s;
        phase(HuntPhase::Retreat);
    };
    r.act = AnimalAct::Alert;
    if (r.hunt_timer > 0.f) {
        r.hunt_timer = std::max(0.f, r.hunt_timer - dt);
        if (r.hunt_timer > sp.cooldown_s - 0.4f) {
            phase(HuntPhase::Retreat);
            speed = -sp.walk_mps;
            return true;
        }
        phase(HuntPhase::Rest);
        r.act = AnimalAct::Rest;
        return false;
    }
    if (!input.combat || !(input.bite_seconds > 0.f)) {
        finish();
        return false;
    }

    // Keep the same target throughout a strike, even if another crosses its path.
    Record* prey = nullptr;
    float distance = sp.detect_m;
    bool player = false;
    int busy = 0;
    if (settings_.attack_player && sp.attack_player && input.player_present &&
        (!r.attacking || r.attack_player_target)) {
        const float d = (input.player_at - r.pos).length();
        if (d <= distance && input.combat(true, 0.f, 0.f) > 0.f &&
            !Behaviors::sightBlocked(input, r.pos, input.player_at)) {
            distance = d;
            player = true;
        }
    }
    for (size_t i : near_indices_) {
        auto& other = records_[i];
        if (&other == &r || other.dead) {
            continue;
        }
        if (other.herd == r.herd && other.attacking) {
            ++busy;
        }
        if (r.attacking && (r.attack_player_target || !(other.key == r.prey_key))) {
            continue;
        }
        const float d = (other.pos - r.pos).length();
        if (d > distance || std::find(sp.targets.begin(), sp.targets.end(),
                                     species_[other.species].id) == sp.targets.end() ||
            Behaviors::sightBlocked(input, r.pos, other.pos)) {
            continue;
        }
        distance = d;
        prey = &other;
        player = false;
    }
    if (!prey && !player) {
        if (r.attacking) {
            finish();
        } else {
            phase(HuntPhase::Idle);
            r.act = AnimalAct::Walk;
            yaw = strollYaw(r, now);
            speed = sp.walk_mps;
        }
        return true;
    }
    const Vec3 delta = (player ? input.player_at : prey->pos) - r.pos;
    yaw = std::atan2(delta.x, delta.z);
    if (!r.attacking && busy >= 2) {
        phase(HuntPhase::Circle);
        yaw += (r.key.candidate % 2 ? 1.f : -1.f) * (distance > 5.f ? 1.f : 1.8f);
        r.act = AnimalAct::Walk;
        speed = sp.walk_mps;
        return true;
    }
    if (!r.attacking) {
        r.attacking = true;
        r.attack_player_target = player;
        if (prey) {
            r.prey_key = prey->key;
        }
        phase(HuntPhase::Track);
        return true;
    }
    r.pursuit_s += dt;
    if (r.pursuit_s > 15.f) {
        finish();
        return true;
    }
    const bool facing = std::abs(angleDiff(r.yaw, yaw)) <= 0.65f;
    if (r.lunge_s == 0.f && (distance > sp.reach_m * 1.6f || !facing)) {
        const bool stalk = distance > sp.detect_m * 0.6f;
        phase(stalk ? HuntPhase::Stalk : HuntPhase::Chase);
        r.act = stalk ? AnimalAct::Walk : AnimalAct::Trot;
        if (facing) {
            speed = std::min(stalk ? sp.walk_mps : sp.flee_mps, distance / dt);
        }
        return true;
    }
    phase(HuntPhase::Lunge);
    r.lunge_s += dt;
    if (r.lunge_s < input.bite_seconds) {
        if (facing) {
            speed = std::clamp((distance - sp.reach_m * 0.7f) / dt, 0.f, sp.flee_mps);
        }
        return true;
    }

    // Crossing the event consumes it even on a miss. No damage during recovery.
    finish();
    if (distance > sp.reach_m || !facing) {
        return true;
    }
    phase(HuntPhase::Bite);
    const float hp = input.combat(player, player ? 0.f : prey->hp, sp.damage);
    if (prey) {
        applyHit(*prey, hp, delta * (1.f / std::max(.001f, distance)), input.huntLedger, now);
        if (prey->dead) {
            intakes_.push_back({r.key, prey->pos, sp.food_kind, species_[prey->species].mass_kg});
            r.needs.hunger = clamp01(r.needs.hunger - 0.6f);
        }
    }
    return true;
}

void AnimalWorldImpl::applyHit(Record& prey, float hp, const Vec3& away,
                               LiveWorld::ChangeLedger* ledger, double now) {
    prey.hp = std::max(0.f, hp);
    prey.attacking = false;
    prey.attack_player_target = false;
    if (prey.hp <= 0.f) {
        prey.dead = 1;
        prey.form = AnimalForm::Record;
        if (ledger && prey.key.valid()) {
            ledger->record({prey.key, LiveWorld::ChangeKind::Removed, now, -1.0});
        }
        return;
    }
    prey.pursuit_s = prey.lunge_s = 0.f;
    prey.fleeing = 1;
    prey.flee_timer = 5.f;
    prey.needs.fear = 1.f;
    prey.flee_dir = away;
}

bool AnimalWorldImpl::birdStrike(const LiveWorld::EntityKey& key, float damage,
                                 LiveWorld::ChangeLedger& ledger, double now) {
    if (!(damage > 0.f) || !std::isfinite(damage)) return false;
    auto it = std::lower_bound(records_.begin(), records_.end(), key,
        [](const Record& record, const auto& id) { return keyLess(record.key, id); });
    if (it == records_.end() || it->key != key || it->dead) return false;
    applyHit(*it, it->hp - damage, Vec3(std::sin(it->yaw), 0.f, std::cos(it->yaw)), &ledger, now);
    return true;
}

void AnimalWorldImpl::stepFastAnimal(Record& r, const AnimalInput& input,
                                     const LiveWorld::ClockSample& clock, float dt) {
    if (r.dead) {
        r.speed_mps = 0.0f;
        return;
    }
    if (input.ledger &&
        input.ledger->holds(r.key, LiveWorld::ChangeKind::Removed, clock.seconds)) {
        r.dead = 1;
        r.speed_mps = 0.0f;
        return;
    }
    const AnimalSpecies& sp = species_[r.species];
    r.prev_pos = r.pos;
    r.prev_yaw = r.yaw;
    r.prev_stride = r.stride;
    r.act_seconds += dt;

    r.needs.hunger = clamp01(r.needs.hunger + sp.hunger_rate_per_s * dt);
    r.needs.thirst = clamp01(r.needs.thirst + sp.thirst_rate_per_s * dt);
    r.needs.tiredness = clamp01(r.needs.tiredness + sp.tire_rate_per_s * dt);

    const HerdCenter* hc = findHerdCenter(r.herd);
    r.decision = {};
    const int64_t step = fastStepFor(clock.seconds);
    const auto* cue = Behaviors::perceive(input, r.pos, double(step - 1) / 10, r.decision);
    const bool danger = cue && cue->kind == Cue::Threat;
    if (hc && hc->blocked) {
        r.decision.blocked_by_los = true;
        if (!cue) {
            r.decision.reason = DecisionReason::Occluded;
            r.decision.stimulus = Cue::Threat;
        }
    }
    if (danger || (cue && cue->kind == Cue::Sound) || (hc && (hc->startled || hc->heard))) {
        r.memory = danger || (hc && hc->startled) ? Cue::Threat : Cue::Sound;
        r.sensed_step = step;
        r.decision.memory_age_s = 0;
        if (hc && hc->heard && !danger) {
            r.decision.stimulus = Cue::Sound;
            r.decision.reason = DecisionReason::Heard;
        }
        if (hc && hc->startled && !danger) {
            r.decision.stimulus = Cue::Threat;
            r.decision.reason = DecisionReason::Seen;
        }
    } else if (r.memory != Cue::None && step - r.sensed_step <= 20) {
        r.decision.memory_age_s = float(step - r.sensed_step) * 0.1f;
        r.decision.stimulus = r.memory;
        r.decision.reason = DecisionReason::Memory;
    } else {
        r.memory = Cue::None;
    }
    if (danger && !sp.predator && !r.fleeing && r.flee_delay <= 0.0f) {
        const Vec3 delta = r.pos - cue->at;
        r.flee_dir = delta * (1.f / std::max(0.001f, delta.length()));
        r.flee_delay = 0.2f + 0.8f * LiveWorld::random01(settings_.seed, r.key, 99u);
    }
    if (!sp.predator && hc && hc->startled && !r.fleeing && r.flee_delay <= 0.0f) {
        r.flee_delay = 0.2f + 0.8f * LiveWorld::random01(settings_.seed, r.key, 99u);
        r.flee_dir = hc->flee_dir;
    }
    if (r.flee_delay > 0.0f) {
        r.flee_delay = std::max(0.0f, r.flee_delay - dt);
        if (r.flee_delay <= 0.0f) {
            r.fleeing = 1;
            r.flee_timer = 5.0f;
            r.needs.fear = 1.0f;
        }
    }

    float desired_speed = 0.0f;
    float desired_yaw = r.yaw;
    bool has_move_dir = false;

    if (sp.predator && !sp.targets.empty() && !r.fleeing) {
        has_move_dir = attack(r, input, clock.seconds, dt, desired_speed, desired_yaw);
    } else if (!r.fleeing && r.memory != Cue::None) {
        r.act = AnimalAct::Alert;
    } else if (!r.fleeing && cue && cue->kind == Cue::Food) {
        if (distXZ(r.pos, cue->at) <= 2.f) {
            r.act = AnimalAct::Graze;
            r.needs.hunger = clamp01(r.needs.hunger - dt * 0.03f);
        } else {
            r.act = AnimalAct::Walk;
            desired_speed = sp.walk_mps;
            desired_yaw = std::atan2(cue->at.x - r.pos.x, cue->at.z - r.pos.z);
            has_move_dir = true;
        }
    } else if (sp.predator && sp.targets.empty()) {
        // Predator hunt state machine (P5b). attack_player is OFF by default.
        constexpr HuntSettings kHunt{};
        if (r.hunt_timer > 0.0f) {
            r.hunt_timer = std::max(0.0f, r.hunt_timer - dt);
            r.hunt_phase = static_cast<uint8_t>(HuntPhase::Rest);
            r.act = AnimalAct::Rest;
        } else {
            Record* best_prey = nullptr;
            float best_d = kHunt.stalk_dist_m;
            for (size_t oi : near_indices_) {
                Record& o = records_[oi];
                if (o.dead || o.key == r.key || species_[o.species].predator) {
                    continue;
                }
                const float d = distXZ(r.pos, o.pos);
                if (d < best_d && !Behaviors::sightBlocked(input, r.pos, o.pos)) {
                    best_d = d;
                    best_prey = &o;
                }
            }
            if (best_prey) {
                r.prey_key = best_prey->key;
                desired_yaw = std::atan2(best_prey->pos.x - r.pos.x, best_prey->pos.z - r.pos.z);
                has_move_dir = true;
                if (best_d <= kHunt.catch_dist_m) {
                    HuntSettings hs = kHunt;
                    hs.attack_player = sp.attack_player;
                    const bool caught = simulateChase(
                        settings_.seed, r.chase_seq++, sp.flee_mps,
                        species_[best_prey->species].flee_mps, best_prey->key,
                        input.huntLedger, clock.seconds, hs);
                    if (caught) {
                        best_prey->dead = 1;
                        best_prey->form = AnimalForm::Record;
                        intakes_.push_back(
                            {r.key, best_prey->pos, sp.food_kind,
                             species_[best_prey->species].mass_kg});
                        r.needs.hunger = clamp01(r.needs.hunger - 0.6f);
                        r.hunt_phase = static_cast<uint8_t>(HuntPhase::Rest);
                        r.hunt_timer = hs.rest_seconds;
                        r.act = AnimalAct::Rest;
                        has_move_dir = false;
                    } else {
                        r.hunt_phase = static_cast<uint8_t>(HuntPhase::Rest);
                        r.hunt_timer = 12.0f;
                        r.act = AnimalAct::Rest;
                        has_move_dir = false;
                    }
                } else if (best_d <= kHunt.chase_dist_m) {
                    r.hunt_phase = static_cast<uint8_t>(HuntPhase::Chase);
                    r.act = AnimalAct::Trot;
                    desired_speed = sp.flee_mps * 0.9f;
                    // Startle the prey directly so it flees away.
                    const float dx = best_prey->pos.x - r.pos.x;
                    const float dz = best_prey->pos.z - r.pos.z;
                    const float len = std::max(1e-4f, std::sqrt(dx * dx + dz * dz));
                    best_prey->fleeing = 1;
                    best_prey->flee_timer = 5.0f;
                    best_prey->flee_dir = Vec3(dx / len, 0.0f, dz / len);
                    best_prey->needs.fear = 1.0f;
                } else {
                    r.hunt_phase = static_cast<uint8_t>(HuntPhase::Stalk);
                    r.act = AnimalAct::Walk;
                    desired_speed = sp.walk_mps;
                }
            } else {
                r.hunt_phase = static_cast<uint8_t>(HuntPhase::Idle);
                r.prey_key = {};
                r.act = AnimalAct::Rest;
            }
        }
    } else if (r.fleeing) {
        r.decision.reason = DecisionReason::Escape;
        r.decision.stimulus = Cue::Threat;
        r.flee_timer -= dt;
        r.needs.fear = clamp01(r.flee_timer / 5.0f);
        r.act = AnimalAct::Flee;
        desired_speed = sp.flee_mps;
        desired_yaw = std::atan2(r.flee_dir.x, r.flee_dir.z);
        has_move_dir = true;
        if (r.flee_timer <= 0.0f) {
            r.fleeing = 0;
            r.needs.fear = 0.0f;
        }
    } else {
        const bool is_night = (clock.day_fraction < 0.22f || clock.day_fraction > 0.80f);
        if (sp.diurnal && is_night) {
            r.act = AnimalAct::Sleep;
            r.needs.tiredness = clamp01(r.needs.tiredness - dt * 0.0005f);
        } else if (r.needs.thirst > 0.5f && input.habitat) {
            const LiveWorld::Place wp =
                input.habitat->find(LiveWorld::Resource::Water, r.pos, 250.0f, clock);
            if (wp.known && wp.found) {
                r.leaving_dry = 0;
                const float d = distXZ(r.pos, wp.at);
                if (d <= 2.5f) {
                    r.act = AnimalAct::Drink;
                    r.needs.thirst = clamp01(r.needs.thirst - dt * 0.08f);
                } else {
                    r.act = AnimalAct::Walk;
                    desired_speed = sp.walk_mps;
                    desired_yaw = std::atan2(wp.at.x - r.pos.x, wp.at.z - r.pos.z);
                    has_move_dir = true;
                }
            } else if (wp.known && !wp.found) {
                r.leaving_dry = 1;
                r.act = AnimalAct::Walk;
                desired_speed = sp.walk_mps;
                desired_yaw = r.yaw;
                has_move_dir = true;
            } else {
                r.leaving_dry = 0;
                r.act = AnimalAct::Rest;
            }
        } else if (r.needs.hunger > 0.45f) {
            if (input.habitat) {
                const LiveWorld::Place fp =
                    input.habitat->find(sp.food_kind, r.pos, 80.0f, clock);
                if (fp.known && fp.found && distXZ(r.pos, fp.at) > 2.0f) {
                    r.act = AnimalAct::Walk;
                    desired_speed = sp.walk_mps;
                    desired_yaw = std::atan2(fp.at.x - r.pos.x, fp.at.z - r.pos.z);
                    has_move_dir = true;
                } else {
                    r.act = AnimalAct::Graze;
                    const float ate =
                        fp.known ? std::min(fp.amount, (sp.daily_intake_kg / 86400.0f) * dt * 8.0f)
                                 : 0.0f;
                    r.needs.hunger = clamp01(r.needs.hunger - dt * 0.03f);
                    if (ate > 0.0f) {
                        intakes_.push_back({r.key, r.pos, sp.food_kind, ate});
                    }
                }
            } else {
                r.act = AnimalAct::Graze;
                r.needs.hunger = clamp01(r.needs.hunger - dt * 0.02f);
            }
        } else {
            r.act = AnimalAct::Rest;
        }
    }

    // Stagger feeding and short walks instead of idling until the first hunger threshold.
    if (r.act == AnimalAct::Rest && !has_move_dir && !r.fleeing && r.hunt_timer <= 0) {
        const float phase = LiveWorld::random01(settings_.seed, r.key, 41);
        const double cycle = std::fmod(clock.seconds + phase * 48.0, 48.0);
        if (cycle < 17.0) {
            r.act = AnimalAct::Walk;
            desired_speed = sp.walk_mps * 0.65f;
            desired_yaw = strollYaw(r, clock.seconds) + 0.05f * std::sin(float(cycle) * 0.5f + phase * kTwoPi);
            has_move_dir = true;
        } else if (!sp.predator && cycle < 32.0) {
            r.act = AnimalAct::Graze;
        }
    }

    // Herd cohesion & body separation (prevent overlapping & keep within 40 m).
    Vec3 steer(0.0f, 0.0f, 0.0f);
    if (hc && hc->count > 1 && !r.fleeing) {
        const Vec3 center = hc->sum * (1.0f / static_cast<float>(hc->count));
        const float cd = distXZ(r.pos, center);
        if (cd > kHerdMaxRadiusM * 0.6f) {
            steer.x += (center.x - r.pos.x) / std::max(1e-4f, cd);
            steer.z += (center.z - r.pos.z) / std::max(1e-4f, cd);
            if (!has_move_dir) {
                desired_yaw = std::atan2(steer.x, steer.z);
                desired_speed = sp.walk_mps;
                has_move_dir = true;
                r.act = AnimalAct::Walk;
            }
        }
    }
    const float size = sp.model_spec.variation.active ? r.scale : 1.f;
    const float min_sep = size * std::max(sp.length_m, sp.length_m * 0.8f + sp.shoulder_m * 0.5f);
    for (size_t oi : near_indices_) {
        const Record& o = records_[oi];
        if (o.key == r.key) {
            continue;
        }
        const float dx = r.pos.x - o.pos.x;
        const float dz = r.pos.z - o.pos.z;
        const float d = std::sqrt(dx * dx + dz * dz);
        if (d > 1e-4f && d < min_sep) {
            const float push = (min_sep - d) / min_sep;
            steer.x += (dx / d) * push * 2.0f;
            steer.z += (dz / d) * push * 2.0f;
        }
    }

    if (has_move_dir) {
        const float max_turn = sp.max_turn_rad_per_s * dt;
        const float diff = angleDiff(r.yaw, desired_yaw);
        r.yaw = wrapAngle(r.yaw + std::clamp(diff, -max_turn, max_turn));
    }

    // Forward motion strictly along heading (zero lateral sliding!).
    const float move_dist = desired_speed * dt;
    if (move_dist != 0.0f) {
        r.pos.x += std::sin(r.yaw) * move_dist;
        r.pos.z += std::cos(r.yaw) * move_dist;
    }
    // Tiny separation offset (clamped so it never explodes).
    if (steer.x != 0.0f || steer.z != 0.0f) {
        const float slen = std::sqrt(steer.x * steer.x + steer.z * steer.z);
        const float sstep = std::min(0.05f, slen * dt * 0.5f);
        r.pos.x += (steer.x / slen) * sstep;
        r.pos.z += (steer.z / slen) * sstep;
    }

    bool onTrunk = false;
    bool climbingMotion = false;
    if (sp.id == "animal.squirrel") {
        Behaviors::SurfaceSample sample;
        auto trunks = input.trunks;
        if (input.trunks_sorted_x && !trunks.empty()) {
            const float x = r.climb.height > 0 ? r.climb.base.x : r.prev_pos.x;
            const auto first = std::lower_bound(trunks.begin(), trunks.end(), x - 6.f,
                [](const auto& tree, float bound) { return tree.base.x < bound; });
            const auto last = std::upper_bound(first, trunks.end(), x + 6.f,
                [](float bound, const auto& tree) { return bound < tree.base.x; });
            trunks = {first, last};
        }
        climbingMotion = Behaviors::stepClimb(r.climb, trunks, r.prev_pos, r.ground_y,
                                               r.fleeing || danger, dt, sample);
        if (climbingMotion) {
            r.pos = sample.position;
            r.up = sample.up;
            r.yaw = sample.yaw;
            r.act = AnimalAct::Walk;
            onTrunk = sample.active || r.climb.height > 0;
            r.decision.reason = DecisionReason::Climb;
        }
    }
    if (!onTrunk && input.environment) {
        auto es = input.environment->sample(r.pos, clock, LiveWorld::kGround | LiveWorld::kSlope);
        if (es.slope_deg.known && es.slope_deg.value > sp.max_slope_deg) {
            r.pos = r.prev_pos;
            r.yaw = wrapAngle(r.yaw + kPi * 0.75f);
            es = input.environment->sample(r.pos, clock, LiveWorld::kGround);
        }
        if (es.ground_y.known) {
            r.ground_y = es.ground_y.value;
            r.pos.y = r.ground_y;
            const float step = (std::max)(0.08f, sp.length_m * 0.18f);
            const auto height = [&](float dx, float dz) {
                return input.environment->sample(r.pos + Vec3(dx, 0, dz), clock,
                    LiveWorld::kGround).ground_y.valueOr(r.pos.y);
            };
            Vec3 normal(height(-step, 0) - height(step, 0), 2 * step,
                        height(0, -step) - height(0, step));
            r.up = normal * (1.0f / normal.length());
        }
    }
    if (!isFiniteVec(r.pos)) {
        r.pos = r.prev_pos;
    }

    const float real_moved = climbingMotion ? (r.pos - r.prev_pos).length()
                                            : distXZ(r.prev_pos, r.pos);
    r.speed_mps = real_moved / dt;
    const float ratio = (sp.flee_mps > sp.walk_mps)
                            ? std::clamp((r.speed_mps - sp.walk_mps) / (sp.flee_mps - sp.walk_mps),
                                         0.0f, 1.0f)
                            : 0.0f;
    float s_len = sp.stride_length_m * (1.0f + 2.5f * ratio);
    const float max_cadence = (r.speed_mps <= sp.walk_mps * 1.15f)
                                  ? 1.5f
                                  : (sp.look.bounds ? 5.0f : 3.5f);
    if (r.speed_mps > 1e-4f) {
        const float min_stride_for_cadence = r.speed_mps / max_cadence;
        if (s_len < min_stride_for_cadence) {
            s_len = std::min(sp.stride_length_m * 3.5f, min_stride_for_cadence);
        }
    }
    r.stride_m = std::max(0.05f, s_len * size);
    if (real_moved > 1e-5f) {
        r.stride = std::fmod(r.stride + real_moved / r.stride_m, 1.0f);
        if (r.stride < 0.0f) {
            r.stride += 1.0f;
        }
    }
    r.last_record_step = current_record_step_;
}

void AnimalWorldImpl::writePose(const Record& r, AnimalPose& out) const {
    out.decision = r.decision;
    out.climbing = r.climb.height > 0 && r.up.y < 0.5f;
    out.key = r.key;
    out.herd = r.herd;
    out.at = r.pos;
    out.up = r.up;
    out.yaw = r.yaw;
    out.scale = r.scale;
    const auto& variation = species_[r.species].model_spec.variation;
    out.varied = variation.active;
    out.female = variation.female(settings_.seed, r.key);
    out.coatTint = variation.tint(settings_.seed, r.key);
    out.speed_mps = r.speed_mps;
    out.stride = r.stride;
    out.stride_m = r.stride_m;
    out.act_seconds = r.act_seconds;
    out.species = r.species;
    out.act = r.act;
    out.form = r.form;
}

void AnimalWorldImpl::rebuildPoses(double clock_seconds) {
    const float alpha = static_cast<float>(
        std::clamp(clock_seconds * 10.0 - static_cast<double>(current_fast_step_), 0.0, 1.0));
    poses_.clear();
    for (size_t idx : near_indices_) {
        const Record& r = records_[idx];
        if (r.dead || r.form == AnimalForm::Record) {
            continue;
        }
        AnimalPose p;
        writePose(r, p);
        p.at = Vec3(lerpF(r.prev_pos.x, r.pos.x, alpha), lerpF(r.prev_pos.y, r.pos.y, alpha),
                    lerpF(r.prev_pos.z, r.pos.z, alpha));
        p.yaw = p.climbing ? r.yaw :
            wrapAngle(r.prev_yaw + angleDiff(r.prev_yaw, r.yaw) * alpha);
        poses_.push_back(p);
    }
}

void AnimalWorldImpl::advance(const AnimalInput& input) {
    const int64_t target_fast = fastStepFor(input.clock.seconds);
    const int64_t target_rec = recordStepFor(input.clock.seconds);
    const auto& filter = input.spawnFilter;
    const bool habitatChanged = habitat_revision_ != filter.revision;
    habitat_revision_ = filter.revision;

    if (!has_step_ || needs_rebuild_ || input.clock.jumped ||
        input.clock.seconds < last_seconds_ || target_fast < current_fast_step_) {
        rebuild(input, target_fast, target_rec);
        return;
    }
    if (habitatChanged && filter.allows) {
        const float alpha = static_cast<float>(
            std::clamp(input.clock.seconds * 10.0 - double(current_fast_step_), 0.0, 1.0));
        std::erase_if(records_, [&](const Record& r) {
            const auto& id = species_[r.species].id;
            const Vec3 at = r.prev_pos + (r.pos - r.prev_pos) * alpha;
            return !filter.allows(id.c_str(), r.pos.x, r.pos.z, filter.user) ||
                   !filter.allows(id.c_str(), at.x, at.z, filter.user);
        });
    }
    if (density_changed_ || habitatChanged) {
        rebuild(input, target_fast, target_rec, true);
        return;
    }

    intakes_.clear();
    const int64_t due_fast = target_fast - current_fast_step_;
    const int64_t due_rec = target_rec - current_record_step_;
    stats_.steps = 0;
    stats_.record_steps = 0;

    if (due_fast == 0 && due_rec == 0) {
        last_seconds_ = input.clock.seconds;
        rebuildPoses(input.clock.seconds);
        return;
    }

    updateForms(input, target_rec);

    // Amortized record update (H10): scale slice cleanly and NEVER drop elapsed time on catch-up.
    if (due_rec > 0 && !records_.empty()) {
        const uint32_t total_r = static_cast<uint32_t>(records_.size());
        const uint32_t budget = std::min(total_r, std::clamp<uint32_t>(total_r / 100u, 32u, 128u));
        for (uint32_t k = 0; k < budget; ++k) {
            const uint32_t idx = (record_cursor_ + k) % total_r;
            Record& r = records_[idx];
            if (r.form == AnimalForm::Record && target_rec > r.last_record_step) {
                const double elapsed =
                    static_cast<double>(target_rec - r.last_record_step) * kRecordDt;
                const float dt = static_cast<float>(std::min(elapsed, 86400.0));
                stepRecordCoarse(r, input, input.clock, dt);
                r.last_record_step = target_rec;
                ++stats_.record_steps;
            }
        }
        record_cursor_ = (record_cursor_ + budget) % total_r;
        current_record_step_ = target_rec;
    }

    // Fast step (10 Hz) touches ONLY Light and Full animals.
    if (due_fast > 0) {
        const int64_t capped = std::min<int64_t>(due_fast, 20);
        stats_.steps = static_cast<uint32_t>(capped);
        for (int64_t s = 0; s < capped; ++s) {
            auto clock = input.clock;
            clock.seconds = double(target_fast - capped + s + 1) / 10.0;
            buildHerdCenters(input);
            for (size_t idx : near_indices_) {
                stepFastAnimal(records_[idx], input, clock, kFastDt);
            }
            pending_disturbs_.clear();
        }
        current_fast_step_ = target_fast;
    }

    last_seconds_ = input.clock.seconds;
    rebuildPoses(input.clock.seconds);
}

void AnimalWorldImpl::disturb(const Vec3& at, float radius) {
    pending_disturbs_.push_back({at, std::max(0.0f, radius)});
}

std::span<const AnimalPose> AnimalWorldImpl::poses() const {
    return poses_;
}

std::span<const Intake> AnimalWorldImpl::intakes() const {
    return intakes_;
}

size_t AnimalWorldImpl::memoryBytes() const {
    return sizeof(*this) + species_.capacity() * sizeof(AnimalSpecies) +
           records_.capacity() * sizeof(Record) +
           (near_indices_.capacity() + scratch_order_.capacity()) * sizeof(size_t) +
           herd_centers_.capacity() * sizeof(HerdCenter) +
           pending_disturbs_.capacity() * sizeof(PendingDisturb) +
           poses_.capacity() * sizeof(AnimalPose) + intakes_.capacity() * sizeof(Intake);
}

AnimalStats AnimalWorldImpl::stats() const {
    return stats_;
}

bool AnimalWorldImpl::inspect(const LiveWorld::EntityKey& key, AnimalPose& pose,
                              AnimalNeeds& needs) const {
    Record dummy;
    dummy.key = key;
    auto it = std::lower_bound(records_.begin(), records_.end(), dummy,
                               [](const Record& a, const Record& b) { return keyLess(a.key, b.key); });
    if (it == records_.end() || !(it->key == key)) {
        return false;
    }
    writePose(*it, pose);
    needs = it->needs;
    return true;
}

void AnimalWorldImpl::around(const Vec3& at, float radius,
                             std::vector<LiveWorld::EntityKey>& out) const {
    out.clear();
    const float r_sq = radius * radius;
    std::vector<std::pair<float, LiveWorld::EntityKey>> hits;
    for (const Record& r : records_) {
        const float dx = r.pos.x - at.x;
        const float dz = r.pos.z - at.z;
        const float d_sq = dx * dx + dz * dz;
        if (d_sq <= r_sq) {
            hits.push_back({d_sq, r.key});
        }
    }
    std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) {
            return a.first < b.first;
        }
        return keyLess(a.second, b.second);
    });
    out.reserve(hits.size());
    for (const auto& [d, k] : hits) {
        (void)d;
        out.push_back(k);
    }
}

std::vector<uint8_t> AnimalWorldImpl::snapshot() const {
    std::vector<uint8_t> buf;
    buf.reserve(512 + records_.size() * 140);
    writePod(buf, kSnapMagic);
    writePod(buf, kSnapVersion);

    const uint32_t sc = static_cast<uint32_t>(species_.size());
    writePod(buf, sc);
    for (const AnimalSpecies& s : species_) {
        writeStr(buf, s.id);
    }

    writePod(buf, settings_.enabled);
    writePod(buf, settings_.seed);
    writePod(buf, settings_.density);
    writePod(buf, settings_.light_m);
    writePod(buf, settings_.full_m);
    writePod(buf, settings_.max_light);
    writePod(buf, settings_.max_full);
    writePod(buf, settings_.region_m);
    writePod(buf, has_step_);
    writePod(buf, needs_rebuild_);
    writePod(buf, current_fast_step_);
    writePod(buf, current_record_step_);
    writePod(buf, last_seconds_);
    writePod(buf, record_cursor_);
    writePod(buf, stats_.rebuilds);

    const uint32_t rc = static_cast<uint32_t>(records_.size());
    writePod(buf, rc);
    for (const Record& r : records_) {
        writeKey(buf, r.key);
        writePod(buf, r.herd);
        writePod(buf, r.species);
        const uint8_t fm = static_cast<uint8_t>(r.form);
        const uint8_t ac = static_cast<uint8_t>(r.act);
        writePod(buf, fm);
        writePod(buf, ac);
        writePod(buf, r.pos);
        writePod(buf, r.prev_pos);
        writePod(buf, r.yaw);
        writePod(buf, r.prev_yaw);
        writePod(buf, r.scale);
        writePod(buf, r.speed_mps);
        writePod(buf, r.stride);
        writePod(buf, r.prev_stride);
        writePod(buf, r.act_seconds);
        writePod(buf, r.flee_timer);
        writePod(buf, r.fleeing);
        writePod(buf, r.leaving_dry);
        writePod(buf, r.dead);
        writePod(buf, r.hunt_phase);
        writePod(buf, r.hunt_timer);
        writePod(buf, r.chase_seq);
        writePod(buf, r.ground_y);
        writePod(buf, r.needs);
        writePod(buf, r.last_record_step);
        writePod(buf, r.flee_dir);
        writeKey(buf, r.prey_key);
        writePod(buf, r.hp);
        writePod(buf, r.pursuit_s);
        writePod(buf, r.lunge_s);
        writePod(buf, static_cast<uint8_t>(r.attacking));
        writePod(buf, static_cast<uint8_t>(r.attack_player_target));
        writePod(buf, r.memory);
        writePod(buf, r.sensed_step);
        writePod(buf, r.flee_delay);
        writePod(buf, r.climb.base);
        writePod(buf, r.climb.height);
        writePod(buf, r.climb.cooldown);
        writePod(buf, r.climb.angle);
        writePod(buf, uint8_t(r.climb.descending));
        writePod(buf, r.up);
    }
    return buf;
}

bool AnimalWorldImpl::restore(std::span<const uint8_t> state) {
    size_t off = 0;
    uint32_t magic = 0;
    uint32_t ver = 0;
    if (!readPod(state, off, magic) || !readPod(state, off, ver) ||
        magic != kSnapMagic || (ver < 2u || ver > kSnapVersion)) {
        return false;
    }

    SpeciesRemap remap(species_);
    uint32_t sc = 0;
    if (!readPod(state, off, sc) || sc > 65536u) {
        return false;
    }
    for (uint32_t i = 0; i < sc; ++i) {
        std::string id;
        if (!readStr(state, off, id) || !remap.append(id)) {
            return false;
        }
    }

    AnimalSettings ns = settings_;
    bool nh = false, nr = false;
    int64_t nfast = 0, nrec = 0;
    double nsec = 0.0;
    uint32_t ncur = 0;
    uint64_t nreb = 0;
    if (!readPod(state, off, ns.enabled) || !readPod(state, off, ns.seed) ||
        !readPod(state, off, ns.density) || !readPod(state, off, ns.light_m) ||
        !readPod(state, off, ns.full_m) || !readPod(state, off, ns.max_light) ||
        !readPod(state, off, ns.max_full) || !readPod(state, off, ns.region_m) ||
        !readPod(state, off, nh) || !readPod(state, off, nr) ||
        !readPod(state, off, nfast) || !readPod(state, off, nrec) ||
        !readPod(state, off, nsec) || !readPod(state, off, ncur) ||
        !readPod(state, off, nreb)) {
        return false;
    }

    uint32_t rc = 0;
    if (!readPod(state, off, rc) || rc > 200000u) {
        return false;
    }
    std::vector<Record> new_records(rc);
    for (Record& r : new_records) {
        uint8_t fm = 0, ac = 0;
        if (!readKey(state, off, r.key) || !readPod(state, off, r.herd) ||
            !readPod(state, off, r.species) || !readPod(state, off, fm) ||
            !readPod(state, off, ac) || !readPod(state, off, r.pos) ||
            !readPod(state, off, r.prev_pos) || !readPod(state, off, r.yaw) ||
            !readPod(state, off, r.prev_yaw) || !readPod(state, off, r.scale) ||
            !readPod(state, off, r.speed_mps) || !readPod(state, off, r.stride) ||
            !readPod(state, off, r.prev_stride) || !readPod(state, off, r.act_seconds) ||
            !readPod(state, off, r.flee_timer) || !readPod(state, off, r.fleeing) ||
            !readPod(state, off, r.leaving_dry) || !readPod(state, off, r.dead) ||
            !readPod(state, off, r.hunt_phase) || !readPod(state, off, r.hunt_timer) ||
            !readPod(state, off, r.chase_seq) || !readPod(state, off, r.ground_y) ||
            !readPod(state, off, r.needs) || !readPod(state, off, r.last_record_step) ||
            !readPod(state, off, r.flee_dir) || !readKey(state, off, r.prey_key)) {
            return false;
        }
        if (ver >= 4) {
            uint8_t attacking = 0, player = 0;
            if (!readPod(state, off, r.hp) || !(r.hp >= 0.f && r.hp <= 100.f) ||
                !readPod(state, off, r.pursuit_s) || !(r.pursuit_s >= 0 && r.pursuit_s <= 15) ||
                !readPod(state, off, r.lunge_s) || !(r.lunge_s >= 0 && r.lunge_s <= 10) ||
                !readPod(state, off, attacking) || attacking > 1 ||
                !readPod(state, off, player) || player > attacking) {
                return false;
            }
            r.attacking = attacking != 0;
            r.attack_player_target = player != 0;
        }
        if (ver >= 3 && (!readPod(state, off, r.memory) || r.memory > Cue::Threat ||
                         !readPod(state, off, r.sensed_step) || r.sensed_step > nfast ||
                         (r.memory != Cue::None && r.sensed_step < 0) ||
                         !readPod(state, off, r.flee_delay) || !std::isfinite(r.flee_delay) ||
                         r.flee_delay < 0 || r.flee_delay > 1)) {
            return false;
        }
        if (ver >= 3) {
            uint8_t descending = 0;
            if (!readPod(state, off, r.climb.base) || !isFiniteVec(r.climb.base) ||
                !readPod(state, off, r.climb.height) || !(r.climb.height >= 0 && r.climb.height <= 5) ||
                !readPod(state, off, r.climb.cooldown) ||
                !(r.climb.cooldown >= 0 && r.climb.cooldown <= 4) ||
                !readPod(state, off, r.climb.angle) || !std::isfinite(r.climb.angle) ||
                !readPod(state, off, descending) || descending > 1 ||
                !readPod(state, off, r.up) || !isFiniteVec(r.up)) {
                return false;
            }
            r.climb.descending = descending != 0;
        }
        if (r.species >= sc || fm > 2 || ac >= static_cast<uint8_t>(AnimalAct::Count)) {
            return false;
        }
        r.form = static_cast<AnimalForm>(fm);
        r.act = static_cast<AnimalAct>(ac);
    }

    if (off != state.size()) {
        return false;
    }

    remap.apply(new_records, [](auto& row) -> uint16_t& { return row.species; });
    settings_ = ns;
    has_step_ = nh;
    needs_rebuild_ = nr;
    habitat_revision_ = 0;
    density_changed_ = false; // a resize asked for before the restore is not about these animals
    current_fast_step_ = nfast;
    current_record_step_ = nrec;
    last_seconds_ = nsec;
    record_cursor_ = ncur;
    stats_.rebuilds = nreb;
    records_ = std::move(new_records);
    near_indices_.clear();
    uint32_t light = 0, full = 0;
    for (size_t i = 0; i < records_.size(); ++i) {
        if (records_[i].dead) {
            records_[i].form = AnimalForm::Record;
        } else if (records_[i].form == AnimalForm::Full) {
            ++full;
            near_indices_.push_back(i);
        } else if (records_[i].form == AnimalForm::Light) {
            ++light;
            near_indices_.push_back(i);
        }
    }
    stats_.records = static_cast<uint32_t>(records_.size());
    stats_.light = light;
    stats_.full = full;
    pending_disturbs_.clear();
    intakes_.clear();
    rebuildPoses(last_seconds_);
    return true;
}

} // namespace Fauna::Animals

namespace Fauna {

std::unique_ptr<AnimalWorld> makeAnimalWorld() {
    return std::make_unique<Animals::AnimalWorldImpl>();
}

} // namespace Fauna
