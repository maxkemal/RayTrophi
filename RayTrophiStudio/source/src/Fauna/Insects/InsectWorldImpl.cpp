#include "InsectWorldImpl.h"
#include "../FaunaBehaviors.h"

#include "LiveWorld/EntityKey.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>

namespace Fauna::Insects {
namespace {

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kDt = 1.0f / static_cast<float>(kStepsPerSecond);
constexpr float kRingHysteresisM = 2.0f;
constexpr float kFadeSteps = 5.0f; // 0.5 s at 10 Hz
constexpr float kFadeDelta = 1.0f / kFadeSteps;
constexpr float kMinGroundClearanceM = 0.1f;
constexpr uint32_t kCandidatesPerCell = 8;

constexpr uint32_t kStreamPosX = 1;
constexpr uint32_t kStreamPosZ = 2;
constexpr uint32_t kStreamHeight = 3;
constexpr uint32_t kStreamYaw = 4;
constexpr uint32_t kStreamScale = 5;
constexpr uint32_t kStreamAccept = 6;
constexpr uint32_t kStreamWingPhase = 7;
constexpr uint32_t kStreamGlowPhase = 8;
constexpr uint32_t kStreamDecisionInit = 9;
constexpr uint32_t kStreamDynBase = 100;

constexpr uint32_t kSnapshotMagic = 0x544E4946u; // "FINT"
constexpr uint32_t kSnapshotVersion = 2u;

float rainFactor(float rain_mm_per_h, float rain_max) {
    if (rain_max <= 0.0f) {
        return rain_mm_per_h <= 0.0f ? 1.0f : 0.0f;
    }
    if (rain_mm_per_h <= 0.0f) {
        return 1.0f;
    }
    if (rain_mm_per_h >= rain_max) {
        return 0.0f;
    }
    return 1.0f - (rain_mm_per_h / rain_max);
}

float windFactor(float wind_mps, float wind_max) {
    if (wind_max <= 0.0f) {
        return wind_mps <= 0.0f ? 1.0f : 0.0f;
    }
    if (wind_mps <= wind_max * 0.5f) {
        return 1.0f;
    }
    if (wind_mps >= wind_max) {
        return 0.0f;
    }
    return 1.0f - ((wind_mps - wind_max * 0.5f) / (wind_max * 0.5f));
}

float lerpF(float a, float b, float t) {
    return a + (b - a) * t;
}

float lerpAngle(float a, float b, float t) {
    float diff = std::fmod(b - a, kTwoPi);
    if (diff > kTwoPi * 0.5f) {
        diff -= kTwoPi;
    } else if (diff < -kTwoPi * 0.5f) {
        diff += kTwoPi;
    }
    return a + diff * t;
}

float wrapAngle(float a) {
    float r = std::fmod(a, kTwoPi);
    if (r < 0.0f) {
        r += kTwoPi;
    }
    return r;
}

Vec3 cubicBezier(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3, float t) {
    const float u = 1.0f - t;
    const float uu = u * u;
    const float uuu = uu * u;
    const float tt = t * t;
    const float ttt = tt * t;
    return p0 * uuu + p1 * (3.0f * uu * t) + p2 * (3.0f * u * tt) + p3 * ttt;
}

float easeInOut(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

bool isFiniteVec(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

template <typename T>
void writePod(std::vector<uint8_t>& buf, const T& value) {
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(&value);
    buf.insert(buf.end(), ptr, ptr + sizeof(T));
}

template <typename T>
bool readPod(std::span<const uint8_t> data, size_t& offset, T& out) {
    if (offset + sizeof(T) > data.size()) {
        return false;
    }
    std::memcpy(&out, data.data() + offset, sizeof(T));
    offset += sizeof(T);
    return true;
}

void writeString(std::vector<uint8_t>& buf, const std::string& s) {
    const uint32_t len = static_cast<uint32_t>(s.size());
    writePod(buf, len);
    buf.insert(buf.end(), s.begin(), s.end());
}

bool readString(std::span<const uint8_t> data, size_t& offset, std::string& out) {
    uint32_t len = 0;
    if (!readPod(data, offset, len) || offset + len > data.size()) {
        return false;
    }
    out.assign(reinterpret_cast<const char*>(data.data() + offset), len);
    offset += len;
    return true;
}

void writeKey(std::vector<uint8_t>& buf, const LiveWorld::EntityKey& k) {
    writePod(buf, k.source);
    writePod(buf, k.cell.x);
    writePod(buf, k.cell.z);
    writePod(buf, k.candidate);
}

bool readKey(std::span<const uint8_t> data, size_t& offset, LiveWorld::EntityKey& k) {
    return readPod(data, offset, k.source) && readPod(data, offset, k.cell.x) &&
           readPod(data, offset, k.cell.z) && readPod(data, offset, k.candidate);
}

void writeVec(std::vector<uint8_t>& buf, const Vec3& v) {
    writePod(buf, v.x);
    writePod(buf, v.y);
    writePod(buf, v.z);
}

bool readVec(std::span<const uint8_t> data, size_t& offset, Vec3& v) {
    return readPod(data, offset, v.x) && readPod(data, offset, v.y) &&
           readPod(data, offset, v.z);
}

void writePose(std::vector<uint8_t>& buf, const Pose& p) {
    writeKey(buf, p.key);
    writeVec(buf, p.at);
    writePod(buf, p.yaw);
    writePod(buf, p.pitch);
    writePod(buf, p.roll);
    writePod(buf, p.scale);
    writePod(buf, p.wing_phase);
    writePod(buf, p.wing_stroke);
    writePod(buf, p.wing_rest);
    writePod(buf, p.glow);
    writePod(buf, p.species);
}

bool readPose(std::span<const uint8_t> data, size_t& offset, Pose& p) {
    return readKey(data, offset, p.key) && readVec(data, offset, p.at) &&
           readPod(data, offset, p.yaw) && readPod(data, offset, p.pitch) &&
           readPod(data, offset, p.roll) && readPod(data, offset, p.scale) &&
           readPod(data, offset, p.wing_phase) && readPod(data, offset, p.wing_stroke) &&
           readPod(data, offset, p.wing_rest) && readPod(data, offset, p.glow) &&
           readPod(data, offset, p.species);
}

} // namespace

bool InsectWorldImpl::CandidateKeyOrder::operator()(const Individual& a,
                                                    const Individual& b) const {
    return keyLess(a.key, b.key);
}

bool InsectWorldImpl::keyLess(const LiveWorld::EntityKey& a, const LiveWorld::EntityKey& b) {
    return std::tie(a.source, a.cell.x, a.cell.z, a.candidate) <
           std::tie(b.source, b.cell.x, b.cell.z, b.candidate);
}

bool InsectWorldImpl::cellLess(int32_t ax, int32_t az, int32_t bx, int32_t bz) {
    return (ax < bx) || (ax == bx && az < bz);
}

float InsectWorldImpl::wrap01(float v) {
    float r = std::fmod(v, 1.0f);
    if (r < 0.0f) {
        r += 1.0f;
    }
    return r;
}

float InsectWorldImpl::lerpWrapped01(float a, float b, float t) {
    float diff = b - a;
    if (diff > 0.5f) {
        diff -= 1.0f;
    } else if (diff < -0.5f) {
        diff += 1.0f;
    }
    return wrap01(a + diff * t);
}

int64_t InsectWorldImpl::stepIndexFor(double seconds) {
    return static_cast<int64_t>(std::floor(seconds * kStepsPerSecond + 1e-9));
}

InsectWorldImpl::InsectWorldImpl() {
    active_.reserve(512);
    scratch_candidates_.reserve(1024);
    scratch_next_.reserve(512);
    scratch_order_.reserve(1024);
    prev_step_poses_.reserve(512);
    curr_step_poses_.reserve(512);
    poses_.reserve(512);
    events_.reserve(256);
    pending_disturbs_.reserve(32);
    reservations_.reserve(256);
    cached_attractors_.reserve(256);
    cell_ranges_.reserve(256);
}

bool InsectWorldImpl::setSpecies(const std::string& json_text, std::string& error) {
    InsectSpecies parsed;
    if (!parseInsectSpecies(json_text, parsed, error)) {
        return false;
    }
    const auto it = std::find_if(species_.begin(), species_.end(),
                                 [&](const InsectSpecies& s) { return s.id == parsed.id; });
    if (it != species_.end()) {
        *it = std::move(parsed);
    } else {
        species_.push_back(std::move(parsed));
    }
    needs_rebuild_ = true;
    return true;
}

bool InsectWorldImpl::enableSpecies(const std::string& id, bool enabled) {
    const auto it = std::find_if(species_.begin(), species_.end(),
                                 [&](const InsectSpecies& s) { return s.id == id; });
    if (it == species_.end()) {
        return false;
    }
    if (it->enabled != enabled) {
        it->enabled = enabled;
        needs_rebuild_ = true;
    }
    return true;
}

std::vector<SpeciesInfo> InsectWorldImpl::species() const {
    std::vector<SpeciesInfo> out;
    out.reserve(species_.size());
    for (const InsectSpecies& s : species_) {
        out.push_back(s.toInfo());
    }
    return out;
}

void InsectWorldImpl::configure(const InsectSettings& settings) {
    if (settings_.enabled != settings.enabled || settings_.seed != settings.seed ||
        settings_.density != settings.density) {
        if (settings_.seed != settings.seed) {
            active_.clear();
        }
        settings_ = settings;
        needs_rebuild_ = true;
    }
}

InsectSettings InsectWorldImpl::settings() const {
    return settings_;
}

void InsectWorldImpl::updateAttractorCache(const InsectInput& input) {
    if (cache_valid_ && input.attractor_revision == cached_attractor_revision_) {
        return;
    }
    cached_attractors_.clear();
    cached_attractors_.reserve(input.attractors.size());
    for (const Attractor& a : input.attractors) {
        CachedAttractor ca;
        ca.key = a.key;
        ca.cell = LiveWorld::cellAt(a.at.x, a.at.z);
        ca.up = a.up;
        ca.at = a.at;
        ca.radius = a.radius;
        ca.strength = a.strength;
        ca.capacity = a.capacity;
        ca.reserved = 0;
        ca.kind = a.kind;
        ca.active = a.active;
        cached_attractors_.push_back(ca);
    }

    std::sort(cached_attractors_.begin(), cached_attractors_.end(),
              [](const CachedAttractor& a, const CachedAttractor& b) {
                  if (a.cell.x != b.cell.x) {
                      return a.cell.x < b.cell.x;
                  }
                  if (a.cell.z != b.cell.z) {
                      return a.cell.z < b.cell.z;
                  }
                  return keyLess(a.key, b.key);
              });

    cell_ranges_.clear();
    if (!cached_attractors_.empty()) {
        uint32_t begin = 0;
        int32_t cur_x = cached_attractors_[0].cell.x;
        int32_t cur_z = cached_attractors_[0].cell.z;
        for (uint32_t i = 1; i < static_cast<uint32_t>(cached_attractors_.size()); ++i) {
            if (cached_attractors_[i].cell.x != cur_x || cached_attractors_[i].cell.z != cur_z) {
                cell_ranges_.push_back({cur_x, cur_z, begin, i});
                begin = i;
                cur_x = cached_attractors_[i].cell.x;
                cur_z = cached_attractors_[i].cell.z;
            }
        }
        cell_ranges_.push_back(
            {cur_x, cur_z, begin, static_cast<uint32_t>(cached_attractors_.size())});
    }

    cached_known_attractors_ = input.known_attractors;
    cached_attractor_revision_ = input.attractor_revision;
    cache_valid_ = true;
    rebuildReservationCounts();
}

const InsectWorldImpl::CellRange* InsectWorldImpl::findCellRange(int32_t cx, int32_t cz) const {
    if (cell_ranges_.empty()) {
        return nullptr;
    }
    auto it = std::lower_bound(cell_ranges_.begin(), cell_ranges_.end(),
                               CellRange{cx, cz, 0, 0},
                               [](const CellRange& r, const CellRange& target) {
                                   return cellLess(r.x, r.z, target.x, target.z);
                               });
    if (it != cell_ranges_.end() && it->x == cx && it->z == cz) {
        return &(*it);
    }
    return nullptr;
}

int32_t InsectWorldImpl::findAttractorByKey(const LiveWorld::EntityKey& key) const {
    const CellRange* range = findCellRange(key.cell.x, key.cell.z);
    if (range) {
        for (uint32_t i = range->begin; i < range->end; ++i) {
            if (cached_attractors_[i].key == key) {
                return static_cast<int32_t>(i);
            }
        }
        return -1;
    }
    return -1;
}

uint16_t InsectWorldImpl::reservationCount(const LiveWorld::EntityKey& key) const {
    auto it = std::lower_bound(reservations_.begin(), reservations_.end(), key,
                               [](const Reservation& r, const LiveWorld::EntityKey& k) {
                                   return keyLess(r.attractor_key, k);
                               });
    if (it != reservations_.end() && it->attractor_key == key) {
        return it->count;
    }
    return 0;
}

void InsectWorldImpl::addReservation(const LiveWorld::EntityKey& key) {
    auto it = std::lower_bound(reservations_.begin(), reservations_.end(), key,
                               [](const Reservation& r, const LiveWorld::EntityKey& k) {
                                   return keyLess(r.attractor_key, k);
                               });
    if (it != reservations_.end() && it->attractor_key == key) {
        ++it->count;
    } else {
        reservations_.insert(it, {key, 1});
    }
}

void InsectWorldImpl::releaseReservation(const LiveWorld::EntityKey& key) {
    auto it = std::lower_bound(reservations_.begin(), reservations_.end(), key,
                               [](const Reservation& r, const LiveWorld::EntityKey& k) {
                                   return keyLess(r.attractor_key, k);
                               });
    if (it != reservations_.end() && it->attractor_key == key) {
        if (it->count > 1) {
            --it->count;
        } else {
            reservations_.erase(it);
        }
    }
}

void InsectWorldImpl::rebuildReservationCounts() {
    reservations_.clear();
    for (const Individual& ind : active_) {
        if (ind.has_target_attractor) {
            addReservation(ind.target_attractor);
        }
    }
}

Suitability InsectWorldImpl::evaluateSuitability(uint16_t species_index, const Vec3& at,
                                                 const LiveWorld::ClockSample& clock,
                                                 const LiveWorld::Environment* env_ptr,
                                                 const std::vector<CachedAttractor>& attractors,
                                                 const std::vector<CellRange>& ranges,
                                                 uint32_t known_attractors,
                                                 bool use_spatial_grid,
                                                 LiveWorld::EnvironmentSample* out_env) const {
    const InsectSpecies& sp = species_[species_index];
    Suitability out;
    out.species = species_index;

    if (!settings_.enabled || !sp.enabled) {
        out.total = 0.0f;
        out.reason = Reason::Disabled;
        return out;
    }

    if (settings_.density <= 0.0f || sp.density <= 0.0f) {
        out.total = 0.0f;
        out.reason = Reason::Density;
        return out;
    }

    out.hour = evaluateWindows(sp.activity.hour, clock.day_fraction);
    out.season = evaluateWindows(sp.activity.season, clock.year_fraction);

    uint32_t channels = LiveWorld::kTemperature | LiveWorld::kRain | LiveWorld::kWind;
    if (sp.water.required) {
        channels |= LiveWorld::kWaterDistance;
    }

    LiveWorld::EnvironmentSample env;
    if (env_ptr) {
        env = env_ptr->sample(at, clock, channels);
    }
    if (out_env) {
        *out_env = env;
    }

    if (env.temperature_k.known) {
        out.temperature = sp.activity.temperature_k.evaluate(env.temperature_k.value);
    } else {
        out.temperature = 1.0f;
        out.unknown_channels |= LiveWorld::kTemperature;
    }

    if (env.rain_mm_per_h.known) {
        out.rain = rainFactor(env.rain_mm_per_h.value, sp.activity.rain_max_mm_per_h);
    } else {
        out.rain = 1.0f;
        out.unknown_channels |= LiveWorld::kRain;
    }

    if (env.wind_mps.known) {
        out.wind = windFactor(env.wind_mps.value, sp.activity.wind_max_mps);
    } else {
        out.wind = 1.0f;
        out.unknown_channels |= LiveWorld::kWind;
    }

    if (sp.water.required) {
        if (env.water_distance_m.known) {
            out.water = env.water_distance_m.value <= sp.water.max_distance_m ? 1.0f : 0.0f;
        } else {
            out.water = 1.0f;
            out.unknown_channels |= LiveWorld::kWaterDistance;
        }
    } else {
        out.water = 1.0f;
    }

    const uint32_t wanted = sp.attraction.kind_mask;
    if (wanted != 0) {
        out.unknown_attractors = wanted & ~known_attractors;
        const uint32_t known_wanted = wanted & known_attractors;
        if (known_wanted == 0) {
            out.attractor = 1.0f;
        } else {
            const float max_dist_sq = sp.attraction.max_distance_m * sp.attraction.max_distance_m;
            bool found = false;
            if (use_spatial_grid && !ranges.empty()) {
                const LiveWorld::Cell c = LiveWorld::cellAt(at.x, at.z);
                const int32_t rad = std::clamp(
                    static_cast<int32_t>(
                        std::ceil(sp.attraction.max_distance_m / LiveWorld::kCellMeters)),
                    1, 2);
                for (int32_t dz = -rad; dz <= rad && !found; ++dz) {
                    for (int32_t dx = -rad; dx <= rad && !found; ++dx) {
                        const int32_t qx = c.x + dx;
                        const int32_t qz = c.z + dz;
                        auto it = std::lower_bound(ranges.begin(), ranges.end(),
                                                   CellRange{qx, qz, 0, 0},
                                                   [](const CellRange& r, const CellRange& t) {
                                                       return cellLess(r.x, r.z, t.x, t.z);
                                                   });
                        if (it == ranges.end() || it->x != qx || it->z != qz) {
                            continue;
                        }
                        for (uint32_t i = it->begin; i < it->end; ++i) {
                            const CachedAttractor& a = attractors[i];
                            if (!a.active || (kindBit(a.kind) & known_wanted) == 0) {
                                continue;
                            }
                            const float adx = a.at.x - at.x;
                            const float adz = a.at.z - at.z;
                            if (adx * adx + adz * adz <= max_dist_sq) {
                                found = true;
                                break;
                            }
                        }
                    }
                }
            } else {
                for (const CachedAttractor& a : attractors) {
                    if (!a.active || (kindBit(a.kind) & known_wanted) == 0) {
                        continue;
                    }
                    const float adx = a.at.x - at.x;
                    const float adz = a.at.z - at.z;
                    if (adx * adx + adz * adz <= max_dist_sq) {
                        found = true;
                        break;
                    }
                }
            }
            out.attractor = found ? 1.0f : sp.attraction.absent_factor;
        }
    } else {
        out.attractor = 1.0f;
    }

    out.total = out.hour * out.season * out.temperature * out.rain * out.wind * out.attractor *
                out.water;

    if (out.total > 0.0f) {
        out.reason = Reason::Present;
        return out;
    }

    struct FactorEntry {
        float value;
        Reason reason;
    };
    const FactorEntry factors[] = {
        {out.hour, Reason::Hour},
        {out.season, Reason::Season},
        {out.temperature, Reason::Temperature},
        {out.rain, Reason::Rain},
        {out.wind, Reason::Wind},
        {out.attractor, Reason::Attractor},
        {out.water, Reason::Water},
    };
    Reason best_reason = factors[0].reason;
    float best_val = factors[0].value;
    for (size_t i = 1; i < std::size(factors); ++i) {
        if (factors[i].value < best_val) {
            best_val = factors[i].value;
            best_reason = factors[i].reason;
        }
    }
    out.reason = best_reason;
    return out;
}

void InsectWorldImpl::generateRingCandidates(const InsectInput& input,
                                             const LiveWorld::ClockSample& step_clock,
                                             float ring_radius, bool rebuild_full_scale,
                                             bool query_ground_for_new,
                                             std::vector<Individual>& out) {
    out.clear();
    if (!settings_.enabled || species_.empty() || ring_radius <= 0.0f ||
        input.viewer.max_individuals == 0) {
        return;
    }

    const Vec3 center = input.viewer.at;
    const float r_sq = ring_radius * ring_radius;
    const LiveWorld::Cell min_c = LiveWorld::cellAt(center.x - ring_radius, center.z - ring_radius);
    const LiveWorld::Cell max_c = LiveWorld::cellAt(center.x + ring_radius, center.z + ring_radius);

    for (int32_t cz = min_c.z; cz <= max_c.z; ++cz) {
        for (int32_t cx = min_c.x; cx <= max_c.x; ++cx) {
            const float cell_min_x = static_cast<float>(cx) * LiveWorld::kCellMeters;
            const float cell_min_z = static_cast<float>(cz) * LiveWorld::kCellMeters;
            const Vec3 cell_center(cell_min_x + LiveWorld::kCellMeters * 0.5f, center.y,
                                   cell_min_z + LiveWorld::kCellMeters * 0.5f);
            const float nearest_x =
                std::clamp(center.x, cell_min_x, cell_min_x + LiveWorld::kCellMeters);
            const float nearest_z =
                std::clamp(center.z, cell_min_z, cell_min_z + LiveWorld::kCellMeters);
            const float cdx = nearest_x - center.x;
            const float cdz = nearest_z - center.z;
            if (cdx * cdx + cdz * cdz > r_sq) {
                continue;
            }

            const LiveWorld::Cell cell{cx, cz};
            for (uint16_t si = 0; si < static_cast<uint16_t>(species_.size()); ++si) {
                const InsectSpecies& sp = species_[si];
                const Suitability suit = evaluateSuitability(
                    si, cell_center, step_clock, input.environment, cached_attractors_,
                    cell_ranges_, cached_known_attractors_, true);
                if (suit.total <= 0.0f) {
                    continue;
                }

                const float density_mult = std::clamp(settings_.density * sp.density, 0.0f, 1.0f);
                const float accept_prob = suit.total * density_mult;

                for (uint32_t cand = 0; cand < kCandidatesPerCell; ++cand) {
                    const LiveWorld::EntityKey key{sp.source_id, cell, cand};
                    if (input.ledger &&
                        input.ledger->holds(key, LiveWorld::ChangeKind::Removed,
                                            step_clock.seconds)) {
                        continue;
                    }
                    if (LiveWorld::random01(settings_.seed, key, kStreamAccept) >= accept_prob) {
                        continue;
                    }

                    const float rx = LiveWorld::random01(settings_.seed, key, kStreamPosX);
                    const float rz = LiveWorld::random01(settings_.seed, key, kStreamPosZ);
                    const float px = cell_min_x + rx * LiveWorld::kCellMeters;
                    const float pz = cell_min_z + rz * LiveWorld::kCellMeters;
                    const float dx = px - center.x;
                    const float dz = pz - center.z;
                    const float dist_sq = dx * dx + dz * dz;
                    if (dist_sq > r_sq) {
                        continue;
                    }
                    if (input.spawnFilter.allows &&
                        !input.spawnFilter.allows(sp.id.c_str(), px, pz, input.spawnFilter.user)) {
                        continue;
                    }

                    Individual ind;
                    ind.key = key;
                    ind.species = si;
                    ind.state = 0;
                    ind.leaving = 0;
                    ind.behavior = Behavior::Wander;
                    ind.ground_y = center.y;
                    ind.ground_valid = 0;

                    const float rh = LiveWorld::random01(settings_.seed, key, kStreamHeight);
                    const float height_offset =
                        (sp.look.wing_pairs == 0)
                            ? 0.0f
                            : std::max(kMinGroundClearanceM,
                                       lerpF(sp.flight.height_m.min, sp.flight.height_m.max, rh));

                    ind.pos = Vec3(px, ind.ground_y + height_offset, pz);
                    ind.yaw = LiveWorld::random01(settings_.seed, key, kStreamYaw) * kTwoPi;
                    const float rs = LiveWorld::random01(settings_.seed, key, kStreamScale);
                    ind.base_scale = lerpF(sp.scale_range.min, sp.scale_range.max, rs);
                    ind.fade = rebuild_full_scale ? 1.0f : 0.0f;
                    ind.prev_fade = ind.fade;
                    ind.wing_phase =
                        LiveWorld::random01(settings_.seed, key, kStreamWingPhase) * kTwoPi;
                    ind.wing_stroke = sp.flight.wing_stroke_rad;
                    ind.wing_rest = sp.flight.wing_rest_rad;
                    ind.glow_phase =
                        LiveWorld::random01(settings_.seed, key, kStreamGlowPhase) * kTwoPi;
                    ind.glow = sp.glow_pulse_hz > 0.0f
                                   ? (0.5f + 0.5f * std::sin(ind.glow_phase))
                                   : 0.0f;
                    ind.dist_sq = dist_sq;
                    ind.decision_timer =
                        LiveWorld::random01(settings_.seed, key, kStreamDecisionInit) * 1.5f;
                    ind.p0 = ind.pos;
                    ind.p1 = ind.pos;
                    ind.p2 = ind.pos;
                    ind.p3 = ind.pos;
                    ind.swarm_center = cell_center;
                    out.push_back(ind);
                }
            }
        }
    }

    if (out.size() > input.viewer.max_individuals) {
        scratch_order_.resize(out.size());
        for (size_t i = 0; i < out.size(); ++i) {
            scratch_order_[i] = i;
        }
        std::sort(scratch_order_.begin(), scratch_order_.end(), [&](size_t a, size_t b) {
            if (out[a].dist_sq != out[b].dist_sq) {
                return out[a].dist_sq < out[b].dist_sq;
            }
            return keyLess(out[a].key, out[b].key);
        });
        scratch_order_.resize(input.viewer.max_individuals);
        std::sort(scratch_order_.begin(), scratch_order_.end());
        size_t write = 0;
        for (size_t idx : scratch_order_) {
            if (write != idx) {
                out[write] = out[idx];
            }
            ++write;
        }
        out.resize(write);
    }

    std::sort(out.begin(), out.end(), CandidateKeyOrder{});

    // Query kGround ONLY for surviving candidates that are genuinely new (not already in active_).
    if (query_ground_for_new && input.environment) {
        for (Individual& ind : out) {
            if (std::binary_search(active_.begin(), active_.end(), ind, CandidateKeyOrder{})) {
                continue;
            }
            const LiveWorld::EnvironmentSample g = input.environment->sample(
                Vec3(ind.pos.x, center.y, ind.pos.z), step_clock, LiveWorld::kGround);
            if (g.ground_y.known) {
                const float height_offset = ind.pos.y - ind.ground_y;
                ind.ground_y = g.ground_y.value;
                ind.ground_valid = 1;
                ind.pos.y = ind.ground_y + height_offset;
                ind.p0 = ind.pos;
                ind.p1 = ind.pos;
                ind.p2 = ind.pos;
                ind.p3 = ind.pos;
            }
        }
    }
}

void InsectWorldImpl::beginFlightTo(Individual& ind, const Vec3& target, const InsectSpecies& sp,
                                    bool has_attractor,
                                    const LiveWorld::EntityKey& attractor_key) {
    if (ind.has_target_attractor) {
        releaseReservation(ind.target_attractor);
        ind.has_target_attractor = 0;
    }
    if (has_attractor) {
        addReservation(attractor_key);
        ind.target_attractor = attractor_key;
        ind.has_target_attractor = 1;
        ind.behavior = Behavior::FlyingToAttractor;
    } else {
        ind.behavior = Behavior::Wander;
    }

    const Vec3 delta = target - ind.pos;
    const float dist = std::sqrt(delta.x * delta.x + delta.y * delta.y + delta.z * delta.z);
    const float speed = std::max(
        0.1f, lerpF(sp.flight.speed_mps.min, sp.flight.speed_mps.max,
                    LiveWorld::random01(settings_.seed, ind.key, kStreamDynBase + ind.rng_counter++)));
    ind.flight_duration = std::max(0.2f, dist / speed);
    ind.flight_t = 0.0f;

    const float arch = std::clamp(dist * 0.2f, 0.05f, 0.8f);
    const float j1 = (LiveWorld::random01(settings_.seed, ind.key,
                                          kStreamDynBase + ind.rng_counter++) -
                      0.5f) *
                     std::min(dist * 0.35f, 1.5f);
    const float j2 = (LiveWorld::random01(settings_.seed, ind.key,
                                          kStreamDynBase + ind.rng_counter++) -
                      0.5f) *
                     std::min(dist * 0.35f, 1.5f);
    ind.p0 = ind.pos;
    ind.p1 = lerpF(0.0f, 1.0f, 0.33f) * (target - ind.pos) + ind.pos + Vec3(j1, arch, j2);
    ind.p2 = lerpF(0.0f, 1.0f, 0.66f) * (target - ind.pos) + ind.pos + Vec3(-j2, arch * 0.8f, j1);
    ind.p3 = target;
    ind.state = 0;
}

bool InsectWorldImpl::pickAttractorTarget(Individual& ind, const InsectSpecies& sp,
                                          const LiveWorld::ClockSample& step_clock,
                                          const LiveWorld::Environment* env) {
    if (sp.attraction.kind_mask == 0 || cell_ranges_.empty() || !sp.behaviors.perch) {
        return false;
    }

    const LiveWorld::Cell c = LiveWorld::cellAt(ind.pos.x, ind.pos.z);
    const float max_dist_sq = sp.attraction.max_distance_m * sp.attraction.max_distance_m;
    float best_score = 0.05f;
    int32_t best_idx = -1;

    for (int32_t dz = -1; dz <= 1; ++dz) {
        for (int32_t dx = -1; dx <= 1; ++dx) {
            const CellRange* range = findCellRange(c.x + dx, c.z + dz);
            if (!range) {
                continue;
            }
            for (uint32_t i = range->begin; i < range->end; ++i) {
                const CachedAttractor& a = cached_attractors_[i];
                if (!a.active || a.capacity == 0 ||
                    (kindBit(a.kind) & sp.attraction.kind_mask) == 0) {
                    continue;
                }
                const uint16_t used = reservationCount(a.key);
                if (used >= a.capacity) {
                    continue;
                }
                const float adx = a.at.x - ind.pos.x;
                const float adz = a.at.z - ind.pos.z;
                const float d_sq = adx * adx + adz * adz;
                if (d_sq > max_dist_sq) {
                    continue;
                }
                const float weight = sp.attraction.weights[static_cast<size_t>(a.kind)];
                const float dist_factor = 1.0f / (1.0f + std::sqrt(d_sq) * 0.25f);
                const float free_ratio =
                    static_cast<float>(a.capacity - used) / static_cast<float>(a.capacity);
                const float revisit =
                    (ind.has_last_attractor && a.key == ind.last_attractor)
                        ? sp.attraction.revisit_penalty
                        : 0.0f;
                const float jitter =
                    LiveWorld::random01(settings_.seed, ind.key, kStreamDynBase + ind.rng_counter++) *
                    0.08f;
                const float score = weight * a.strength * dist_factor * free_ratio - revisit + jitter;
                if (score > best_score) {
                    best_score = score;
                    best_idx = static_cast<int32_t>(i);
                }
            }
        }
    }

    if (best_idx < 0) {
        return false;
    }

    const CachedAttractor& target = cached_attractors_[static_cast<size_t>(best_idx)];
    if (env) {
        const LiveWorld::EnvironmentSample g =
            env->sample(target.at, step_clock, LiveWorld::kGround);
        if (g.ground_y.known) {
            ind.ground_y = g.ground_y.value;
            ind.ground_valid = 1;
        }
    }
    beginFlightTo(ind, target.at, sp, true, target.key);
    return true;
}

void InsectWorldImpl::pickWanderTarget(Individual& ind, const InsectSpecies& sp,
                                       const Viewer& viewer,
                                       const LiveWorld::ClockSample& step_clock,
                                       const LiveWorld::Environment* env) {
    Vec3 target;
    if (sp.behaviors.swarm) {
        const float ang =
            LiveWorld::random01(settings_.seed, ind.key, kStreamDynBase + ind.rng_counter++) *
            kTwoPi;
        const float rad =
            0.3f +
            LiveWorld::random01(settings_.seed, ind.key, kStreamDynBase + ind.rng_counter++) * 1.4f;
        target = Vec3(ind.swarm_center.x + std::cos(ang) * rad, ind.pos.y,
                      ind.swarm_center.z + std::sin(ang) * rad);
    } else {
        const float ang =
            LiveWorld::random01(settings_.seed, ind.key, kStreamDynBase + ind.rng_counter++) *
            kTwoPi;
        const float rad =
            1.0f +
            LiveWorld::random01(settings_.seed, ind.key, kStreamDynBase + ind.rng_counter++) * 4.0f;
        target = Vec3(ind.pos.x + std::cos(ang) * rad, ind.pos.y, ind.pos.z + std::sin(ang) * rad);
        const float vdx = target.x - viewer.at.x;
        const float vdz = target.z - viewer.at.z;
        const float max_r = std::max(0.5f, viewer.ring_m - 0.5f);
        if (vdx * vdx + vdz * vdz > max_r * max_r) {
            target.x = lerpF(ind.pos.x, viewer.at.x, 0.35f);
            target.z = lerpF(ind.pos.z, viewer.at.z, 0.35f);
        }
    }

    if (env) {
        const LiveWorld::EnvironmentSample g =
            env->sample(target, step_clock, LiveWorld::kGround);
        if (g.ground_y.known) {
            ind.ground_y = g.ground_y.value;
            ind.ground_valid = 1;
        }
    }
    const float h = lerpF(
        sp.flight.height_m.min, sp.flight.height_m.max,
        LiveWorld::random01(settings_.seed, ind.key, kStreamDynBase + ind.rng_counter++));
    target.y = (sp.look.wing_pairs == 0)
                   ? ind.ground_y
                   : (ind.ground_y + std::max(kMinGroundClearanceM, h));
    beginFlightTo(ind, target, sp, false, LiveWorld::EntityKey{});
}

void InsectWorldImpl::updateIndividualBehaviour(Individual& ind, const InsectInput& input,
                                                const LiveWorld::ClockSample& step_clock,
                                                const LiveWorld::EnvironmentSample& env,
                                                bool hour_season_ok, bool weather_ok) {
    const InsectSpecies& sp = species_[ind.species];
    const Vec3 old_pos = ind.pos;

    // Bioluminescent glow pulse update.
    if (sp.glow_pulse_hz > 0.0f) {
        ind.glow_phase = wrapAngle(ind.glow_phase + kTwoPi * sp.glow_pulse_hz * kDt);
        ind.glow = 0.5f + 0.5f * std::sin(ind.glow_phase);
        if (input.moon_light > 0.0f) {
            const float moon_dim = 1.0f - 0.75f * std::clamp(input.moon_light, 0.0f, 1.0f);
            ind.glow *= moon_dim;
        }
    } else {
        ind.glow = 0.0f;
    }

    // Priority 1: Threats / disturbs (checked every step).
    if (sp.behaviors.flee) {
        bool threatened = false;
        Vec3 threat_pos;
        float threat_r = 0.0f;
        for (const Threat& t : input.threats) {
            const float dx = ind.pos.x - t.at.x;
            const float dz = ind.pos.z - t.at.z;
            const float range = t.radius + sp.escape.distance_m;
            if (dx * dx + dz * dz <= range * range) {
                threatened = true;
                threat_pos = t.at;
                threat_r = t.radius;
                break;
            }
        }
        if (!threatened) {
            for (const PendingDisturb& d : pending_disturbs_) {
                const float dx = ind.pos.x - d.at.x;
                const float dz = ind.pos.z - d.at.z;
                const float range = d.radius + sp.escape.distance_m;
                if (dx * dx + dz * dz <= range * range) {
                    threatened = true;
                    threat_pos = d.at;
                    threat_r = d.radius;
                    break;
                }
            }
        }

        if (threatened) {
            if (ind.has_target_attractor) {
                releaseReservation(ind.target_attractor);
                ind.has_target_attractor = 0;
            }
            const bool newly_startled = (ind.behavior != Behavior::Fleeing);
            ind.behavior = Behavior::Fleeing;
            ind.state = 0;
            ind.flee_origin = threat_pos;
            ind.flee_clear_dist = 1.5f * (threat_r + sp.escape.distance_m);
            ind.state_timer = lerpF(
                sp.escape.cooldown_seconds.min, sp.escape.cooldown_seconds.max,
                LiveWorld::random01(settings_.seed, ind.key, kStreamDynBase + ind.rng_counter++));
            if (sp.behaviors.swarm) {
                ind.swarm_split_timer = 4.0f;
            }
            if (newly_startled) {
                events_.push_back(
                    {ind.key, ind.pos, step_clock.seconds, ind.species, EventKind::Startled});
            }
        }
    }

    if (ind.swarm_split_timer > 0.0f) {
        ind.swarm_split_timer = std::max(0.0f, ind.swarm_split_timer - kDt);
    }

    // Active Fleeing state.
    if (ind.behavior == Behavior::Fleeing) {
        Vec3 away = ind.pos - ind.flee_origin;
        away.y = 0.0f;
        const float len = std::sqrt(away.x * away.x + away.z * away.z);
        if (len < 1e-4f) {
            const float ang =
                LiveWorld::random01(settings_.seed, ind.key, kStreamDynBase + ind.rng_counter++) *
                kTwoPi;
            away = Vec3(std::cos(ang), 0.0f, std::sin(ang));
        } else {
            away = away * (1.0f / len);
        }
        const float speed = sp.flight.speed_mps.max * sp.escape.speed_multiplier;
        ind.pos = ind.pos + away * (speed * kDt);
        ind.yaw = std::atan2(away.x, away.z);
        ind.wing_phase = wrapAngle(ind.wing_phase + kTwoPi * sp.flight.wing_hz.max * kDt);
        ind.wing_stroke = sp.flight.wing_stroke_rad;
        ind.wing_rest = sp.flight.wing_rest_rad;

        ind.state_timer = std::max(0.0f, ind.state_timer - kDt);
        const float dx = ind.pos.x - ind.flee_origin.x;
        const float dz = ind.pos.z - ind.flee_origin.z;
        if (ind.state_timer <= 0.0f &&
            dx * dx + dz * dz >= ind.flee_clear_dist * ind.flee_clear_dist) {
            ind.behavior = Behavior::Wander;
            ind.decision_timer = 0.0f;
        }
    }
    // Priority 2 & 3: Weather / Hour / Season hide.
    else if (!hour_season_ok || (!weather_ok && sp.behaviors.hide)) {
        if (ind.behavior != Behavior::Hidden) {
            if (ind.has_target_attractor) {
                releaseReservation(ind.target_attractor);
                ind.has_target_attractor = 0;
            }
            ind.behavior = Behavior::Hidden;
            ind.state = 2;
            ind.hide_recovery_timer = lerpF(
                sp.escape.hide_recovery_seconds.min, sp.escape.hide_recovery_seconds.max,
                LiveWorld::random01(settings_.seed, ind.key, kStreamDynBase + ind.rng_counter++));
            events_.push_back({ind.key, ind.pos, step_clock.seconds, ind.species, EventKind::Hid});
        }
    }
    // Recovery from Hidden state.
    else if (ind.behavior == Behavior::Hidden) {
        ind.hide_recovery_timer = std::max(0.0f, ind.hide_recovery_timer - kDt);
        if (ind.hide_recovery_timer <= 0.0f) {
            ind.behavior = Behavior::Wander;
            ind.state = 0;
            ind.decision_timer = 0.0f;
        }
    }
    // Priority 4: Perched.
    else if (ind.behavior == Behavior::Perched) {
        bool still_active = false;
        if (ind.has_target_attractor) {
            const int32_t idx = findAttractorByKey(ind.target_attractor);
            still_active = (idx >= 0 && cached_attractors_[static_cast<size_t>(idx)].active);
        }
        ind.state_timer -= kDt;
        const float perch_hz =
            lerpF(sp.flight.perch_wing_hz.min, sp.flight.perch_wing_hz.max, 0.5f);
        ind.wing_phase = wrapAngle(ind.wing_phase + kTwoPi * perch_hz * kDt);
        ind.wing_stroke = sp.flight.perch_wing_stroke_rad;
        ind.wing_rest = sp.flight.perch_wing_rest_rad;

        if (!still_active || ind.state_timer <= 0.0f) {
            ind.has_last_attractor = ind.has_target_attractor;
            ind.last_attractor = ind.target_attractor;
            if (ind.has_target_attractor) {
                releaseReservation(ind.target_attractor);
                ind.has_target_attractor = 0;
            }
            ind.behavior = Behavior::Wander;
            ind.state = 0;
            ind.decision_timer = 0.0f;
            events_.push_back(
                {ind.key, ind.pos, step_clock.seconds, ind.species, EventKind::TookOff});
        }
    }
    // Priority 5 & 6: Flying to attractor or wandering/swarming.
    else {
        ind.wing_phase =
            wrapAngle(ind.wing_phase + kTwoPi * sp.flight.wing_hz.min * kDt);
        ind.wing_stroke = sp.flight.wing_stroke_rad;
        ind.wing_rest = sp.flight.wing_rest_rad;

        ind.flight_t += kDt / std::max(0.1f, ind.flight_duration);
        if (ind.flight_t < 1.0f) {
            const float e = easeInOut(ind.flight_t);
            Vec3 next_pos = cubicBezier(ind.p0, ind.p1, ind.p2, ind.p3, e);
            if (env.wind_mps.known && env.wind_mps.value > 0.0f) {
                next_pos = next_pos + env.wind * (0.15f * kDt);
            }
            const Vec3 delta = next_pos - ind.pos;
            if (delta.x * delta.x + delta.z * delta.z > 1e-6f) {
                ind.yaw = std::atan2(delta.x, delta.z);
            }
            ind.pos = next_pos;
        } else if (ind.behavior == Behavior::FlyingToAttractor) {
            ind.pos = ind.p3;
            ind.behavior = Behavior::Perched;
            ind.state = 1;
            ind.state_timer = lerpF(
                sp.flight.perch_seconds.min, sp.flight.perch_seconds.max,
                LiveWorld::random01(settings_.seed, ind.key, kStreamDynBase + ind.rng_counter++));
            events_.push_back(
                {ind.key, ind.pos, step_clock.seconds, ind.species, EventKind::Landed});
        } else {
            ind.decision_timer -= kDt;
            if (ind.decision_timer <= 0.0f) {
                ++stats_.decisions;
                if (!pickAttractorTarget(ind, sp, step_clock, input.environment)) {
                    pickWanderTarget(ind, sp, input.viewer, step_clock, input.environment);
                }
                ind.decision_timer = 1.0f;
            }
        }
    }

    // Wingless ground-walking arthropods (wing_pairs == 0): trail / ambush / ground walk.
    if (sp.look.wing_pairs == 0 && ind.behavior != Behavior::Hidden &&
        ind.behavior != Behavior::Fleeing) {
        Fauna::Behaviors::SurfaceSample sample;
        if (sp.behaviors.swarm) {
            const Vec3 c(ind.swarm_center.x, ind.ground_y, ind.swarm_center.z);
            const Vec3 trail[3] = {c + Vec3(1.8f, 0.0f, 0.0f),
                                   c + Vec3(-0.9f, 0.0f, 1.6f),
                                   c + Vec3(-0.9f, 0.0f, -1.6f)};
            if (Fauna::Behaviors::evaluateAntTrail(ind.key, settings_.seed, step_clock.seconds,
                                                   trail, nullptr, sample)) {
                ind.pos = Vec3(sample.position.x, ind.ground_y, sample.position.z);
                ind.yaw = sample.yaw;
                ind.wing_phase = 0.0f;
            }
        } else if (sp.escape.speed_multiplier >= 2.0f) {
            const Vec3 home(ind.swarm_center.x, ind.ground_y, ind.swarm_center.z);
            if (Fauna::Behaviors::evaluateSpiderAmbush(ind.key, settings_.seed, step_clock.seconds,
                                                       home, 2.5f, nullptr, sample)) {
                ind.pos = Vec3(sample.position.x, ind.ground_y, sample.position.z);
                ind.yaw = sample.yaw;
                ind.wing_phase = 0.0f;
            }
        }
    }

    // Safety clamps: no NaN, max step displacement, minimum ground clearance (INSECTS §9 #6).
    if (!isFiniteVec(ind.pos)) {
        ind.pos = old_pos;
    }
    const float wind_bonus = env.wind_mps.known ? env.wind_mps.value * kDt : 0.0f;
    const float max_step =
        sp.flight.speed_mps.max *
            (ind.behavior == Behavior::Fleeing ? sp.escape.speed_multiplier : 1.0f) * kDt +
        wind_bonus + 0.05f;
    const Vec3 step_vec = ind.pos - old_pos;
    const float step_len_sq =
        step_vec.x * step_vec.x + step_vec.y * step_vec.y + step_vec.z * step_vec.z;
    if (step_len_sq > max_step * max_step) {
        ind.pos = old_pos + step_vec * (max_step / std::sqrt(step_len_sq));
    }
    if (sp.look.wing_pairs == 0) {
        if (ind.behavior != Behavior::Hidden) {
            // A walker follows the ground under it, not the ground of its last target.
            if (input.environment) {
                const auto g = input.environment->sample(ind.pos, step_clock, LiveWorld::kGround);
                if (g.ground_y.known) ind.ground_y = g.ground_y.value;
            }
            ind.pos.y = ind.ground_y;
        }
    } else {
        const float min_y = ind.ground_y + kMinGroundClearanceM;
        if (ind.behavior != Behavior::Perched && ind.behavior != Behavior::Hidden &&
            ind.pos.y < min_y) {
            ind.pos.y = min_y;
        }
    }
}

void InsectWorldImpl::writePoseFromIndividual(const Individual& ind, Pose& out) const {
    out.key = ind.key;
    out.at = ind.pos;
    out.yaw = ind.yaw;
    out.pitch = ind.pitch;
    out.roll = ind.roll;
    out.scale = ind.base_scale * std::clamp(ind.fade, 0.0f, 1.0f);
    out.wing_phase = wrapAngle(ind.wing_phase);
    out.wing_stroke = ind.wing_stroke;
    out.wing_rest = ind.wing_rest;
    out.glow = std::clamp(ind.glow, 0.0f, 1.0f);
    out.species = ind.species;
    if (!species_[ind.species].modelSpec) return;
    if (ind.behavior == Behavior::Fleeing) {
        out.activity = InsectActivity::Startled;
    } else if (ind.behavior == Behavior::Perched) {
        out.activity = ind.state_timer < 2 ? InsectActivity::Idle : InsectActivity::Rest;
        const auto index = ind.has_target_attractor ? findAttractorByKey(ind.target_attractor) : -1;
        if (index >= 0) {
            const auto& target = cached_attractors_[index];
            out.surfaceUp = target.up;
            if (target.kind == AttractorKind::Flower) out.activity = InsectActivity::Feeding;
        }
    }
}

void InsectWorldImpl::blendPoses(double clock_seconds) {
    const double frac = clock_seconds * kStepsPerSecond - static_cast<double>(current_step_);
    const float alpha = static_cast<float>(std::clamp(frac, 0.0, 1.0));
    poses_.clear();

    size_t prev_i = 0;
    size_t current = 0;
    for (const Individual& ind : active_) {
        Pose p = curr_step_poses_[current++];
        if (ind.state == 2) {
            continue;
        }
        while (prev_i < prev_step_poses_.size() &&
               keyLess(prev_step_poses_[prev_i].key, ind.key)) {
            ++prev_i;
        }
        if (prev_i < prev_step_poses_.size() && prev_step_poses_[prev_i].key == ind.key) {
            const Pose& prev = prev_step_poses_[prev_i];
            p.at = Vec3(lerpF(prev.at.x, p.at.x, alpha), lerpF(prev.at.y, p.at.y, alpha),
                        lerpF(prev.at.z, p.at.z, alpha));
            p.yaw = lerpAngle(prev.yaw, p.yaw, alpha);
            p.pitch = lerpAngle(prev.pitch, p.pitch, alpha);
            p.roll = lerpAngle(prev.roll, p.roll, alpha);
            p.scale = lerpF(prev.scale, p.scale, alpha);
            p.wing_phase = wrapAngle(lerpAngle(prev.wing_phase, p.wing_phase, alpha));
            p.glow = lerpF(prev.glow, p.glow, alpha);
        }
        const auto& sp = species_[ind.species];
        if (sp.modelSpec && ind.behavior == Behavior::Perched) {
            p.at = ind.pos; // the same landing point used for Landed, feet at local y=0
        } else if (sp.modelSpec && p.activity == InsectActivity::Flight) {
            // Shortest-arc interpolation aliases when a step spans more than half a beat.
            const auto& hz = sp.flight.wing_hz;
            const uint64_t seed = LiveWorld::hashKey(ind.key);
            const float rate = lerpF(hz.min, hz.max, float(seed & 65535) / 65535.f);
            const double cycles = clock_seconds * rate + double(seed >> 48) / 65536.;
            p.wing_phase = float(cycles - std::floor(cycles)) * kTwoPi;
        }
        poses_.push_back(p);
    }
}

void InsectWorldImpl::updateStatsFromActive() {
    stats_.individuals = static_cast<uint32_t>(active_.size());
    stats_.flying = 0;
    stats_.perched = 0;
    stats_.hidden = 0;
    for (const Individual& ind : active_) {
        if (ind.state == 0) {
            ++stats_.flying;
        } else if (ind.state == 1) {
            ++stats_.perched;
        } else {
            ++stats_.hidden;
        }
    }
}

void InsectWorldImpl::rebuild(const InsectInput& input, int64_t target_step) {
    events_.clear();
    pending_disturbs_.clear();
    reservations_.clear();
    updateAttractorCache(input);

    std::vector<Individual> previous;
    if (has_step_ && needs_rebuild_ && !input.clock.jumped && target_step >= current_step_) {
        previous.swap(active_);
    }
    active_.clear();
    generateRingCandidates(input, input.clock, input.viewer.ring_m, true, true, active_);
    size_t cursor = 0;
    for (auto& ind : active_) {
        while (cursor < previous.size() && keyLess(previous[cursor].key, ind.key)) {
            ++cursor;
        }
        if (cursor < previous.size() && previous[cursor].key == ind.key) {
            ind = previous[cursor];
        }
    }

    rebuildReservationCounts();
    curr_step_poses_.clear();
    for (const Individual& ind : active_) {
        Pose p;
        writePoseFromIndividual(ind, p);
        curr_step_poses_.push_back(p);
    }
    prev_step_poses_ = curr_step_poses_;

    current_step_ = target_step;
    blendPoses(input.clock.seconds);
    last_seconds_ = input.clock.seconds;
    last_day_fraction_ = input.clock.day_fraction;
    last_year_fraction_ = input.clock.year_fraction;
    has_step_ = true;
    needs_rebuild_ = false;

    stats_.steps = 0;
    stats_.decisions = 0;
    ++stats_.rebuilds;
    updateStatsFromActive();
}

void InsectWorldImpl::stepOnce(const InsectInput& input, int64_t step_index,
                               const LiveWorld::ClockSample& step_clock) {
    prev_step_poses_ = curr_step_poses_;
    updateAttractorCache(input);

    const float enter_radius = input.viewer.ring_m;
    const float exit_radius =
        input.viewer.ring_m > 0.0f ? input.viewer.ring_m + kRingHysteresisM : 0.0f;
    const float exit_sq = exit_radius * exit_radius;

    // Sample weather once at viewer for fast per-step checks.
    LiveWorld::EnvironmentSample viewer_env;
    if (input.environment) {
        viewer_env = input.environment->sample(
            input.viewer.at, step_clock,
            LiveWorld::kTemperature | LiveWorld::kRain | LiveWorld::kWind);
    }

    generateRingCandidates(input, step_clock, enter_radius, false, true, scratch_candidates_);
    scratch_next_.clear();

    // Two-pointer merge on sorted EntityKey with proper ring hysteresis.
    size_t ai = 0;
    size_t ci = 0;
    while (ai < active_.size() || ci < scratch_candidates_.size()) {
        if (ai < active_.size() &&
            (ci >= scratch_candidates_.size() || keyLess(active_[ai].key,
                                                         scratch_candidates_[ci].key))) {
            Individual ind = active_[ai++];
            const InsectSpecies& sp = species_[ind.species];
            const bool removed_by_ledger =
                input.ledger &&
                input.ledger->holds(ind.key, LiveWorld::ChangeKind::Removed, step_clock.seconds);
            if (removed_by_ledger || input.viewer.max_individuals == 0 || enter_radius <= 0.0f ||
                !settings_.enabled || !sp.enabled) {
                if (ind.has_target_attractor) {
                    releaseReservation(ind.target_attractor);
                }
                continue;
            }
            const float dx = ind.pos.x - input.viewer.at.x;
            const float dz = ind.pos.z - input.viewer.at.z;
            const float d_sq = dx * dx + dz * dz;
            if (d_sq <= exit_sq) {
                // Inside hysteresis margin: stay active at full scale!
                ind.leaving = 0;
                ind.prev_fade = ind.fade;
                ind.fade = std::min(1.0f, ind.fade + kFadeDelta);
                scratch_next_.push_back(ind);
            } else {
                ind.leaving = 1;
                ind.prev_fade = ind.fade;
                ind.fade = std::max(0.0f, ind.fade - kFadeDelta);
                if (ind.fade > 0.0f) {
                    scratch_next_.push_back(ind);
                } else if (ind.has_target_attractor) {
                    releaseReservation(ind.target_attractor);
                }
            }
        } else if (ci < scratch_candidates_.size() &&
                   (ai >= active_.size() || keyLess(scratch_candidates_[ci].key,
                                                    active_[ai].key))) {
            Individual ind = scratch_candidates_[ci++];
            ind.prev_fade = 0.0f;
            ind.fade = std::min(1.0f, kFadeDelta);
            ind.leaving = 0;
            scratch_next_.push_back(ind);
            ++stats_.decisions;
        } else {
            Individual ind = active_[ai++];
            ++ci;
            ind.leaving = 0;
            ind.prev_fade = ind.fade;
            ind.fade = std::min(1.0f, ind.fade + kFadeDelta);
            scratch_next_.push_back(ind);
        }
    }

    // Enforce viewer.max_individuals strictly after hysteresis merge.
    if (scratch_next_.size() > input.viewer.max_individuals) {
        for (Individual& ind : scratch_next_) {
            const float dx = ind.pos.x - input.viewer.at.x;
            const float dz = ind.pos.z - input.viewer.at.z;
            ind.dist_sq = dx * dx + dz * dz;
        }
        scratch_order_.resize(scratch_next_.size());
        for (size_t i = 0; i < scratch_next_.size(); ++i) {
            scratch_order_[i] = i;
        }
        std::sort(scratch_order_.begin(), scratch_order_.end(), [&](size_t a, size_t b) {
            if (scratch_next_[a].dist_sq != scratch_next_[b].dist_sq) {
                return scratch_next_[a].dist_sq < scratch_next_[b].dist_sq;
            }
            return keyLess(scratch_next_[a].key, scratch_next_[b].key);
        });
        for (size_t k = input.viewer.max_individuals; k < scratch_order_.size(); ++k) {
            const Individual& dropped = scratch_next_[scratch_order_[k]];
            if (dropped.has_target_attractor) {
                releaseReservation(dropped.target_attractor);
            }
        }
        scratch_order_.resize(input.viewer.max_individuals);
        std::sort(scratch_order_.begin(), scratch_order_.end());
        size_t write = 0;
        for (size_t idx : scratch_order_) {
            if (write != idx) {
                scratch_next_[write] = scratch_next_[idx];
            }
            ++write;
        }
        scratch_next_.resize(write);
    }

    active_.swap(scratch_next_);

    // Update behaviour for every active individual.
    for (Individual& ind : active_) {
        const InsectSpecies& sp = species_[ind.species];
        const bool hour_ok = evaluateWindows(sp.activity.hour, step_clock.day_fraction) > 0.0f;
        const bool season_ok = evaluateWindows(sp.activity.season, step_clock.year_fraction) > 0.0f;
        const bool rain_ok = !viewer_env.rain_mm_per_h.known ||
                             viewer_env.rain_mm_per_h.value <= sp.activity.rain_max_mm_per_h;
        const bool wind_ok = !viewer_env.wind_mps.known ||
                             viewer_env.wind_mps.value <= sp.activity.wind_max_mps;
        updateIndividualBehaviour(ind, input, step_clock, viewer_env, hour_ok && season_ok,
                                  rain_ok && wind_ok);
    }

    pending_disturbs_.clear();

    curr_step_poses_.clear();
    for (const Individual& ind : active_) {
        Pose p;
        writePoseFromIndividual(ind, p);
        curr_step_poses_.push_back(p);
    }
    current_step_ = step_index;
}

void InsectWorldImpl::advance(const InsectInput& input) {
    const auto& filter = input.spawnFilter;
    if (filter.revision != habitat_revision_) {
        habitat_revision_ = filter.revision;
        if (filter.allows && has_step_) {
            blendPoses(input.clock.seconds);
            size_t write = 0;
            size_t visible = 0;
            for (size_t i = 0; i < active_.size(); ++i) {
                const Individual& ind = active_[i];
                const auto& id = species_[ind.species].id;
                const Vec3 at = ind.state == 2 ? ind.pos : poses_[visible++].at;
                if (!filter.allows(id.c_str(), ind.pos.x, ind.pos.z, filter.user) ||
                    !filter.allows(id.c_str(), at.x, at.z, filter.user)) {
                    continue;
                }
                if (write != i) {
                    active_[write] = ind;
                    curr_step_poses_[write] = curr_step_poses_[i];
                }
                ++write;
            }
            active_.resize(write);
            curr_step_poses_.resize(write);
            rebuildReservationCounts();
            updateStatsFromActive();
        }
    }
    const int64_t target_step = stepIndexFor(input.clock.seconds);

    if (!has_step_ || needs_rebuild_ || input.clock.jumped ||
        input.clock.seconds < last_seconds_ || target_step < current_step_) {
        rebuild(input, target_step);
        return;
    }

    const int64_t due = target_step - current_step_;
    if (due > static_cast<int64_t>(kMaxStepsPerAdvance)) {
        rebuild(input, target_step);
        return;
    }

    events_.clear();
    if (due == 0) {
        stats_.steps = 0;
        stats_.decisions = 0;
        last_seconds_ = input.clock.seconds;
        last_day_fraction_ = input.clock.day_fraction;
        last_year_fraction_ = input.clock.year_fraction;
        blendPoses(input.clock.seconds);
        return;
    }

    const double span = std::max(1e-9, input.clock.seconds - last_seconds_);
    stats_.steps = static_cast<uint32_t>(due);
    stats_.decisions = 0;
    for (int64_t s = current_step_ + 1; s <= target_step; ++s) {
        const double step_seconds = static_cast<double>(s) / kStepsPerSecond;
        const float t = static_cast<float>(std::clamp((step_seconds - last_seconds_) / span, 0.0, 1.0));
        LiveWorld::ClockSample step_clock;
        step_clock.seconds = step_seconds;
        step_clock.day_fraction = lerpWrapped01(last_day_fraction_, input.clock.day_fraction, t);
        step_clock.year_fraction = lerpWrapped01(last_year_fraction_, input.clock.year_fraction, t);
        step_clock.rate = input.clock.rate;
        step_clock.jumped = false;
        stepOnce(input, s, step_clock);
    }
    last_seconds_ = input.clock.seconds;
    last_day_fraction_ = input.clock.day_fraction;
    last_year_fraction_ = input.clock.year_fraction;
    blendPoses(input.clock.seconds);
    updateStatsFromActive();
}

void InsectWorldImpl::disturb(const Vec3& at, float radius) {
    pending_disturbs_.push_back({at, std::max(0.0f, radius)});
}

std::span<const Pose> InsectWorldImpl::poses() const {
    return poses_;
}

std::span<const Event> InsectWorldImpl::events() const {
    return events_;
}

InsectStats InsectWorldImpl::stats() const {
    return stats_;
}

std::vector<Suitability> InsectWorldImpl::suitabilityAt(const Vec3& at,
                                                        const InsectInput& input) const {
    std::vector<CachedAttractor> local_attractors;
    local_attractors.reserve(input.attractors.size());
    for (const Attractor& a : input.attractors) {
        CachedAttractor ca;
        ca.key = a.key;
        ca.cell = LiveWorld::cellAt(a.at.x, a.at.z);
        ca.at = a.at;
        ca.radius = a.radius;
        ca.strength = a.strength;
        ca.capacity = a.capacity;
        ca.reserved = 0;
        ca.kind = a.kind;
        ca.active = a.active;
        local_attractors.push_back(ca);
    }

    const std::vector<CellRange> empty_ranges;
    std::vector<Suitability> out;
    out.reserve(species_.size());
    for (uint16_t si = 0; si < static_cast<uint16_t>(species_.size()); ++si) {
        out.push_back(evaluateSuitability(si, at, input.clock, input.environment,
                                          local_attractors, empty_ranges, input.known_attractors,
                                          false));
    }
    return out;
}

std::vector<uint8_t> InsectWorldImpl::snapshot() const {
    std::vector<uint8_t> buf;
    buf.reserve(1024 + active_.size() * 256 + prev_step_poses_.size() * 64);

    writePod(buf, kSnapshotMagic);
    writePod(buf, kSnapshotVersion);

    const uint32_t species_count = static_cast<uint32_t>(species_.size());
    writePod(buf, species_count);
    for (const InsectSpecies& s : species_) {
        writeString(buf, s.id);
    }

    writePod(buf, settings_.enabled);
    writePod(buf, settings_.seed);
    writePod(buf, settings_.density);
    writePod(buf, has_step_);
    writePod(buf, needs_rebuild_);
    writePod(buf, current_step_);
    writePod(buf, last_seconds_);
    writePod(buf, last_day_fraction_);
    writePod(buf, last_year_fraction_);

    const uint32_t disturb_count = static_cast<uint32_t>(pending_disturbs_.size());
    writePod(buf, disturb_count);
    for (const PendingDisturb& d : pending_disturbs_) {
        writeVec(buf, d.at);
        writePod(buf, d.radius);
    }

    const uint32_t active_count = static_cast<uint32_t>(active_.size());
    writePod(buf, active_count);
    for (const Individual& ind : active_) {
        writeKey(buf, ind.key);
        writePod(buf, ind.species);
        writePod(buf, ind.state);
        writePod(buf, ind.leaving);
        const uint8_t beh = static_cast<uint8_t>(ind.behavior);
        writePod(buf, beh);
        writePod(buf, ind.has_target_attractor);
        writePod(buf, ind.has_last_attractor);
        writeVec(buf, ind.pos);
        writePod(buf, ind.ground_y);
        writePod(buf, ind.ground_valid);
        writePod(buf, ind.yaw);
        writePod(buf, ind.pitch);
        writePod(buf, ind.roll);
        writePod(buf, ind.base_scale);
        writePod(buf, ind.fade);
        writePod(buf, ind.prev_fade);
        writePod(buf, ind.wing_phase);
        writePod(buf, ind.wing_stroke);
        writePod(buf, ind.wing_rest);
        writePod(buf, ind.glow);
        writePod(buf, ind.glow_phase);
        writePod(buf, ind.dist_sq);
        writePod(buf, ind.decision_timer);
        writePod(buf, ind.state_timer);
        writePod(buf, ind.hide_recovery_timer);
        writePod(buf, ind.flight_t);
        writePod(buf, ind.flight_duration);
        writePod(buf, ind.swarm_split_timer);
        writePod(buf, ind.rng_counter);
        writeVec(buf, ind.p0);
        writeVec(buf, ind.p1);
        writeVec(buf, ind.p2);
        writeVec(buf, ind.p3);
        writeVec(buf, ind.flee_origin);
        writePod(buf, ind.flee_clear_dist);
        writeVec(buf, ind.swarm_center);
        writeKey(buf, ind.target_attractor);
        writeKey(buf, ind.last_attractor);
    }

    const uint32_t prev_count = static_cast<uint32_t>(prev_step_poses_.size());
    writePod(buf, prev_count);
    for (const Pose& p : prev_step_poses_) {
        writePose(buf, p);
    }

    const uint32_t curr_count = static_cast<uint32_t>(curr_step_poses_.size());
    writePod(buf, curr_count);
    for (const Pose& p : curr_step_poses_) {
        writePose(buf, p);
    }

    writePod(buf, stats_.rebuilds);
    return buf;
}

bool InsectWorldImpl::restore(std::span<const uint8_t> state) {
    size_t offset = 0;
    uint32_t magic = 0;
    uint32_t version = 0;
    if (!readPod(state, offset, magic) || !readPod(state, offset, version)) {
        return false;
    }
    if (magic != kSnapshotMagic || version != kSnapshotVersion) {
        return false;
    }

    uint32_t species_count = 0;
    if (!readPod(state, offset, species_count) || species_count != species_.size()) {
        return false;
    }
    for (uint32_t i = 0; i < species_count; ++i) {
        std::string id;
        if (!readString(state, offset, id) || id != species_[i].id) {
            return false;
        }
    }

    InsectSettings new_settings;
    bool new_has_step = false;
    bool new_needs_rebuild = false;
    int64_t new_step = 0;
    double new_last_seconds = 0.0;
    float new_day = 0.5f;
    float new_year = 0.5f;
    if (!readPod(state, offset, new_settings.enabled) ||
        !readPod(state, offset, new_settings.seed) ||
        !readPod(state, offset, new_settings.density) ||
        !readPod(state, offset, new_has_step) ||
        !readPod(state, offset, new_needs_rebuild) ||
        !readPod(state, offset, new_step) ||
        !readPod(state, offset, new_last_seconds) ||
        !readPod(state, offset, new_day) ||
        !readPod(state, offset, new_year)) {
        return false;
    }

    uint32_t disturb_count = 0;
    if (!readPod(state, offset, disturb_count) || disturb_count > 100000u) {
        return false;
    }
    std::vector<PendingDisturb> new_disturbs(disturb_count);
    for (PendingDisturb& d : new_disturbs) {
        if (!readVec(state, offset, d.at) || !readPod(state, offset, d.radius)) {
            return false;
        }
    }

    uint32_t active_count = 0;
    if (!readPod(state, offset, active_count) || active_count > 100000u) {
        return false;
    }
    std::vector<Individual> new_active(active_count);
    for (Individual& ind : new_active) {
        uint8_t beh = 0;
        if (!readKey(state, offset, ind.key) || !readPod(state, offset, ind.species) ||
            !readPod(state, offset, ind.state) || !readPod(state, offset, ind.leaving) ||
            !readPod(state, offset, beh) ||
            !readPod(state, offset, ind.has_target_attractor) ||
            !readPod(state, offset, ind.has_last_attractor) ||
            !readVec(state, offset, ind.pos) || !readPod(state, offset, ind.ground_y) ||
            !readPod(state, offset, ind.ground_valid) || !readPod(state, offset, ind.yaw) ||
            !readPod(state, offset, ind.pitch) || !readPod(state, offset, ind.roll) ||
            !readPod(state, offset, ind.base_scale) || !readPod(state, offset, ind.fade) ||
            !readPod(state, offset, ind.prev_fade) || !readPod(state, offset, ind.wing_phase) ||
            !readPod(state, offset, ind.wing_stroke) || !readPod(state, offset, ind.wing_rest) ||
            !readPod(state, offset, ind.glow) || !readPod(state, offset, ind.glow_phase) ||
            !readPod(state, offset, ind.dist_sq) || !readPod(state, offset, ind.decision_timer) ||
            !readPod(state, offset, ind.state_timer) ||
            !readPod(state, offset, ind.hide_recovery_timer) ||
            !readPod(state, offset, ind.flight_t) ||
            !readPod(state, offset, ind.flight_duration) ||
            !readPod(state, offset, ind.swarm_split_timer) ||
            !readPod(state, offset, ind.rng_counter) || !readVec(state, offset, ind.p0) ||
            !readVec(state, offset, ind.p1) || !readVec(state, offset, ind.p2) ||
            !readVec(state, offset, ind.p3) || !readVec(state, offset, ind.flee_origin) ||
            !readPod(state, offset, ind.flee_clear_dist) ||
            !readVec(state, offset, ind.swarm_center) ||
            !readKey(state, offset, ind.target_attractor) ||
            !readKey(state, offset, ind.last_attractor)) {
            return false;
        }
        if (ind.species >= species_.size() || beh > static_cast<uint8_t>(Behavior::Hidden)) {
            return false;
        }
        ind.behavior = static_cast<Behavior>(beh);
    }

    uint32_t prev_count = 0;
    if (!readPod(state, offset, prev_count) || prev_count > 100000u) {
        return false;
    }
    std::vector<Pose> new_prev(prev_count);
    for (Pose& p : new_prev) {
        if (!readPose(state, offset, p)) {
            return false;
        }
    }

    uint32_t curr_count = 0;
    if (!readPod(state, offset, curr_count) || curr_count > 100000u) {
        return false;
    }
    std::vector<Pose> new_curr(curr_count);
    for (Pose& p : new_curr) {
        if (!readPose(state, offset, p)) {
            return false;
        }
    }

    uint64_t new_rebuilds = 0;
    if (!readPod(state, offset, new_rebuilds) || offset != state.size()) {
        return false;
    }

    if (new_curr.size() != new_active.size()) return false;
    settings_ = new_settings;
    has_step_ = new_has_step;
    needs_rebuild_ = new_needs_rebuild;
    habitat_revision_ = 0;
    current_step_ = new_step;
    last_seconds_ = new_last_seconds;
    last_day_fraction_ = new_day;
    last_year_fraction_ = new_year;
    pending_disturbs_ = std::move(new_disturbs);
    active_ = std::move(new_active);
    prev_step_poses_ = std::move(new_prev);
    curr_step_poses_ = std::move(new_curr);
    // Model activity is derived, not part of the snapshot wire format.
    for (size_t j = 0; j < active_.size(); ++j) {
        writePoseFromIndividual(active_[j], curr_step_poses_[j]);
    }
    stats_.rebuilds = new_rebuilds;
    stats_.steps = 0;
    stats_.decisions = 0;
    events_.clear();

    cache_valid_ = false;
    rebuildReservationCounts();
    blendPoses(last_seconds_);
    updateStatsFromActive();
    return true;
}

} // namespace Fauna::Insects

namespace Fauna {

std::unique_ptr<InsectWorld> makeInsectWorld() {
    return std::make_unique<Insects::InsectWorldImpl>();
}

} // namespace Fauna
