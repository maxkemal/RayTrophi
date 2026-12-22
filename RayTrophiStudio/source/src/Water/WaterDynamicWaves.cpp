// Water V4 W4b: wake-source registry, rain rate, stats and readback mailbox
// (CPU side of the dynamic waves; see WaterDynamicWaves.h).

#include "Water/WaterDynamicWaves.h"
#include "Water/WaterFalls.h"
#include "Water/WaterRiverCurve.h"
#include "Water/WaterRiverFlow.h"

#include "Water/WaterQuery.h"
#include "Water/WaterWorld.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <unordered_map>

namespace Water {

namespace {

// A report older than this (water seconds) is a body that stopped reporting
// (removed, out of the water and forgotten, physics paused while the clock runs).
constexpr double kStaleSeconds = 0.25;

struct Entry {
    WaterWakeSource src;
    bool scripted = false;
    // Scripted wakes: start time, target depth, ramp, lifetime.
    double start = 0.0;
    float targetDepth = 0.0f;
    float ramp = 0.15f;
    float duration = 0.5f;
};

struct Registry {
    std::mutex mutex;
    std::unordered_map<uint64_t, Entry> entries;
    uint64_t nextScript = 1;
};

Registry& registry() {
    static Registry r;
    return r;
}

std::atomic<float>& rainRate() {
    static std::atomic<float> r{0.0f};
    return r;
}

struct StatsBox {
    std::mutex mutex;
    WaterDynamicStats stats;
};

StatsBox& statsBox() {
    static StatsBox b;
    return b;
}

} // namespace

void reportWakeBody(uint64_t id, float x, float z, float bottomY, float topY, float radius,
                    float vx, float vy, float vz) {
    const WaterWorld& world = WaterWorld::global();
    if (world.bodies().empty() || !(topY > bottomY) || !std::isfinite(x) || !std::isfinite(z) ||
        !std::isfinite(bottomY) || !std::isfinite(topY)) {
        return;
    }
    const Vec3 probe(x, 0.5f * (bottomY + topY), z);
    // Cheap still-water test first: a body far above or below the surface
    // (most of a busy scene) skips the wave sum.
    constexpr float kWaveMargin = 6.0f;
    {
        WaterQueryOptions still;
        still.includeWaves = false;
        const WaterQuerySample s0 = queryWaterAt(world, probe, still);
        const bool known = [&] {
            Registry& r = registry();
            std::lock_guard<std::mutex> lock(r.mutex);
            return r.entries.count(id) != 0;
        }();
        if (!known && (!s0.valid || bottomY > s0.height + kWaveMargin || topY < s0.height - kWaveMargin)) {
            return;
        }
    }
    WaterQueryOptions opt;
    opt.includeWaves = true;
    opt.respectClipVolumes = true;
    const WaterQuerySample ws = queryWaterAt(world, probe, opt);
    float depth = 0.0f;
    if (ws.valid && !ws.clipped && std::isfinite(ws.height)) {
        depth = std::clamp(ws.height - bottomY, 0.0f, topY - bottomY);
    }
    const double t = world.timeSeconds();

    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    auto it = r.entries.find(id);
    if (depth <= 0.0f && (it == r.entries.end() || it->second.src.depth <= 0.0f)) {
        if (it != r.entries.end()) {
            r.entries.erase(it);
        }
        return;
    }
    float rate = 0.0f;
    if (it != r.entries.end()) {
        const double dt = t - it->second.src.time;
        if (dt > 1e-6 && dt < 0.5) {
            rate = static_cast<float>((depth - it->second.src.depth) / dt);
        } else if (std::fabs(dt) <= 1e-6) {
            rate = it->second.src.depthRate; // same clock tick: keep the rate
        }
    } else if (depth > 0.0f && depth < topY - bottomY && std::isfinite(vy)) {
        rate = -vy; // first touch: the surface crosses the body at its fall speed
    }
    Entry e;
    e.src.id = id;
    e.src.x = x;
    e.src.z = z;
    e.src.radius = std::clamp(radius, 0.05f, 20.0f);
    e.src.depth = depth;
    e.src.depthRate = std::clamp(rate, -10.0f, 10.0f);
    e.src.vx = std::isfinite(vx) ? std::clamp(vx, -40.0f, 40.0f) : 0.0f;
    e.src.vz = std::isfinite(vz) ? std::clamp(vz, -40.0f, 40.0f) : 0.0f;
    e.src.time = t;
    r.entries[id] = e;
}

uint64_t addScriptedWake(const ScriptedWake& w) {
    const double t = WaterWorld::global().timeSeconds();
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    const uint64_t id = waterWakeId(WaterWakeKind::Script, r.nextScript++);
    Entry e;
    e.scripted = true;
    e.start = t;
    e.targetDepth = (std::max)(w.depth, 0.0f);
    e.ramp = (std::max)(w.rampSeconds, 1e-3f);
    e.duration = (std::max)(w.durationSeconds, 1e-3f);
    e.src.id = id;
    e.src.x = w.x;
    e.src.z = w.z;
    e.src.radius = std::clamp(w.radius, 0.05f, 20.0f);
    e.src.vx = w.vx;
    e.src.vz = w.vz;
    e.src.time = t;
    r.entries[id] = e;
    return id;
}

size_t collectWakeSources(double waterTime, float cameraX, float cameraZ,
                          std::vector<WaterWakeSource>& out) {
    out.clear();
    const float reach = kWaterDynamicSpanMeters * 0.5f;
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    for (auto it = r.entries.begin(); it != r.entries.end();) {
        Entry& e = it->second;
        WaterWakeSource s = e.src;
        bool keep = true;
        if (e.scripted) {
            const double age = waterTime - e.start;
            if (age < -kStaleSeconds || age > e.duration) {
                keep = false;
            } else {
                const float a = static_cast<float>((std::max)(age, 0.0));
                s.x = e.src.x + e.src.vx * a;
                s.z = e.src.z + e.src.vz * a;
                s.depth = e.targetDepth * (std::min)(a / e.ramp, 1.0f);
                s.depthRate = (a < e.ramp) ? e.targetDepth / e.ramp : 0.0f;
                s.time = waterTime;
            }
        } else {
            const double age = waterTime - e.src.time;
            if (age > kStaleSeconds || age < -kStaleSeconds) {
                keep = false;
            }
        }
        if (!keep) {
            it = r.entries.erase(it);
            continue;
        }
        ++it;
        if (std::fabs(s.x - cameraX) - s.radius * 2.0f > reach ||
            std::fabs(s.z - cameraZ) - s.radius * 2.0f > reach) {
            continue;
        }
        out.push_back(s);
    }
    appendPlungeSources(WaterWorld::global(), waterTime, cameraX, cameraZ, reach, out);
    if (out.size() > kWaterDynamicMaxSources) {
        auto d2 = [&](const WaterWakeSource& s) {
            const float dx = s.x - cameraX;
            const float dz = s.z - cameraZ;
            return dx * dx + dz * dz;
        };
        std::nth_element(out.begin(), out.begin() + kWaterDynamicMaxSources, out.end(),
                         [&](const WaterWakeSource& a, const WaterWakeSource& b) { return d2(a) < d2(b); });
        out.resize(kWaterDynamicMaxSources);
    }
    return out.size();
}

size_t registeredWakeSources() {
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    return r.entries.size();
}

void clearWakeSources() {
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    r.entries.clear();
}

void setSurfaceRainRate(float mmPerHour) {
    rainRate().store(std::isfinite(mmPerHour) ? (std::max)(mmPerHour, 0.0f) : 0.0f);
}

float surfaceRainRate() {
    return rainRate().load();
}

float rainRingIntensity(float mmPerHour) {
    // ~0.18 of the cells ring per cycle in 1 mm/h drizzle, ~0.86 at 10 mm/h.
    return mmPerHour > 0.0f ? 1.0f - std::exp(-mmPerHour / 5.0f) : 0.0f;
}

void publishWaterDynamicStats(const WaterDynamicStats& stats) {
    StatsBox& b = statsBox();
    std::lock_guard<std::mutex> lock(b.mutex);
    b.stats = stats;
}

WaterDynamicStats waterDynamicStats() {
    StatsBox& b = statsBox();
    std::lock_guard<std::mutex> lock(b.mutex);
    return b.stats;
}

bool sampleWaterDynamicProbe(const WaterDynamicProbeResult& r, float x, float z,
                             float& height, float& velocity, float& foam) {
    height = velocity = foam = 0.0f;
    if (!r.valid || !r.texels) {
        return false;
    }
    const int32_t res = static_cast<int32_t>(kWaterDynamicRes);
    const int32_t wx = static_cast<int32_t>(std::floor(x / kWaterDynamicCellMeters));
    const int32_t wz = static_cast<int32_t>(std::floor(z / kWaterDynamicCellMeters));
    if (wx < r.originCell[0] || wx >= r.originCell[0] + res ||
        wz < r.originCell[1] || wz >= r.originCell[1] + res) {
        return false;
    }
    const size_t tx = static_cast<size_t>(wx & (res - 1));
    const size_t tz = static_cast<size_t>(wz & (res - 1));
    const size_t i = (tz * kWaterDynamicRes + tx) * 4u;
    if (i + 2u >= r.texels->size()) {
        return false;
    }
    height = (*r.texels)[i + 0u];
    velocity = (*r.texels)[i + 1u];
    foam = (*r.texels)[i + 2u];
    return true;
}

WaterDynamicProbeMailbox& WaterDynamicProbeMailbox::global() {
    static WaterDynamicProbeMailbox box;
    return box;
}

uint64_t WaterDynamicProbeMailbox::arm() {
    std::lock_guard<std::mutex> lock(mutex_);
    armed_ = nextRequest_++;
    taken_ = false;
    return armed_;
}

bool WaterDynamicProbeMailbox::takeRequest(uint64_t& outRequest) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (armed_ == 0 || taken_) {
        return false;
    }
    taken_ = true;
    outRequest = armed_;
    return true;
}

void WaterDynamicProbeMailbox::publish(const WaterDynamicProbeResult& result) {
    std::lock_guard<std::mutex> lock(mutex_);
    WaterDynamicProbeResult r = result;
    r.serial = latest_.serial + 1u;
    latest_ = std::move(r);
    if (armed_ == result.request) {
        armed_ = 0;
        taken_ = false;
    }
}

bool WaterDynamicProbeMailbox::pending() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return armed_ != 0;
}

WaterDynamicProbeResult WaterDynamicProbeMailbox::latest() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_;
}

uint32_t fillRiverCurrents(const WaterWorld& world, float originX, float originZ, float* out) {
    std::fill(out, out + static_cast<size_t>(kWaterCurrentRes) * kWaterCurrentRes * 4u, 0.0f);
    const float span = static_cast<float>(kWaterCurrentRes - 1u) * kWaterCurrentCellMeters;
    uint32_t covered = 0;
    for (const auto& curve : acquireRiverCurves(world)->curves) {
        if (curve->maxX < originX || curve->minX > originX + span ||
            curve->maxZ < originZ || curve->minZ > originZ + span) {
            continue;
        }
        const std::shared_ptr<const RiverFlowField> field = RiverFlowRegistry::global().findFor(*curve);
        for (uint32_t j = 0; j < kWaterCurrentRes; ++j) {
            for (uint32_t i = 0; i < kWaterCurrentRes; ++i) {
                RiverProjection hit;
                if (!projectToRiver(*curve, originX + static_cast<float>(i) * kWaterCurrentCellMeters,
                                    originZ + static_cast<float>(j) * kWaterCurrentCellMeters, hit)) {
                    continue;
                }
                const RiverRing& r = hit.ring;
                float along = r.speed, cross = 0.0f, depth = r.depth;
                if (field) {
                    const RiverFlowSample f = field->sample(r.along / (std::max)(curve->length, 1e-3f), hit.cross01);
                    along = f.along;
                    cross = f.cross;
                    depth = f.depth;
                }
                // The field is a map: only the level part of the flow moves it.
                along *= std::sqrt((std::max)(1.0f - r.tangent.y * r.tangent.y, 0.0f));
                float* n = out + (static_cast<size_t>(j) * kWaterCurrentRes + i) * 4u;
                if (n[3] < 0.5f) ++covered;
                n[0] = r.right.z * along + r.right.x * cross;
                n[1] = -r.right.x * along + r.right.z * cross;
                n[2] = depth;
                n[3] = 1.0f;
            }
        }
    }
    return covered;
}

} // namespace Water
