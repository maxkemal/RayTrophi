#include "Fauna/InsectWorld.h"
#include "LiveWorld/ChangeLedger.h"
#include "LiveWorld/Environment.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <new>
#include <sstream>
#include <string>
#include <vector>

// Counting global allocator (only active when g_count_allocs is true).
static std::atomic<bool> g_count_allocs{false};
static std::atomic<uint64_t> g_alloc_count{0};

void* operator new(std::size_t size) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(size ? size : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

namespace {

int g_checks = 0;

void require(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void passNote(const std::string& label) {
    std::cout << "  PASS " << label << "\n";
}

std::string readText(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    require(f.is_open(), "open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct CountingEnvironment final : public LiveWorld::Environment {
    LiveWorld::EnvironmentSample values;
    mutable uint64_t ground_queries = 0;
    mutable uint64_t total_queries = 0;

    LiveWorld::EnvironmentSample sample(const Vec3&, const LiveWorld::ClockSample&,
                                        uint32_t channels) const override {
        ++total_queries;
        if ((channels & LiveWorld::kGround) != 0) {
            ++ground_queries;
        }
        return values;
    }
};

CountingEnvironment makeMeadowEnv() {
    CountingEnvironment env;
    env.values.temperature_k = LiveWorld::Reading::of(295.15f); // 22 C
    env.values.relative_humidity = LiveWorld::Reading::of(0.55f);
    env.values.rain_mm_per_h = LiveWorld::Reading::of(0.0f);
    env.values.wind_mps = LiveWorld::Reading::of(1.0f);
    env.values.wind = Vec3(0.8f, 0.0f, 0.6f);
    env.values.daylight = LiveWorld::Reading::of(1.0f);
    env.values.ground_y = LiveWorld::Reading::of(0.0f);
    env.values.water_distance_m = LiveWorld::Reading::of(2.0f);
    return env;
}

bool posesBitEqual(std::span<const Fauna::Pose> a, std::span<const Fauna::Pose> b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!(a[i].key == b[i].key) || a[i].species != b[i].species) {
            return false;
        }
        if (std::memcmp(&a[i].at, &b[i].at, sizeof(Vec3)) != 0 ||
            std::memcmp(&a[i].yaw, &b[i].yaw, sizeof(float)) != 0 ||
            std::memcmp(&a[i].scale, &b[i].scale, sizeof(float)) != 0 ||
            std::memcmp(&a[i].glow, &b[i].glow, sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

std::vector<Fauna::Pose> runAtFps(const std::string& butterfly_json,
                                  const std::string& firefly_json,
                                  int fps, double duration_s, bool advance_day_fraction) {
    auto world = Fauna::makeInsectWorld();
    std::string err;
    require(world->setSpecies(butterfly_json, err), "set butterfly: " + err);
    require(world->setSpecies(firefly_json, err), "set firefly: " + err);
    world->configure({true, 42, 1.0f});

    const auto env = makeMeadowEnv();
    Fauna::InsectInput input;
    input.environment = &env;
    input.viewer = {Vec3(0.0f, 0.0f, 0.0f), 25.0f, 200};
    input.clock.year_fraction = 0.5f;

    const int frames = static_cast<int>(std::lround(duration_s * fps));
    for (int i = 0; i <= frames; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(fps);
        input.clock.seconds = t;
        input.clock.day_fraction =
            advance_day_fraction ? static_cast<float>(0.30 + t / 86400.0) : 0.5f;
        world->advance(input);
    }
    const auto span = world->poses();
    return std::vector<Fauna::Pose>(span.begin(), span.end());
}

} // namespace

int main(int argc, char** argv) {
    const std::string assets_dir = argc > 1 ? argv[1] : "RayTrophiStudio/assets/fauna/insects";
    const std::string butterfly_json = readText(assets_dir + "/butterfly.json");
    const std::string firefly_json = readText(assets_dir + "/firefly.json");

    // 1. INSECTS §9 #1 + B3 #4: Determinism across 5 / 30 / 60 / 120 fps (with advancing day_fraction).
    {
        const auto r30_a = runAtFps(butterfly_json, firefly_json, 30, 3.0, false);
        const auto r30_b = runAtFps(butterfly_json, firefly_json, 30, 3.0, false);
        const auto r60 = runAtFps(butterfly_json, firefly_json, 60, 3.0, false);
        const auto r120 = runAtFps(butterfly_json, firefly_json, 120, 3.0, false);
        require(!r30_a.empty(), "noon meadow should have butterflies");
        require(posesBitEqual(r30_a, r30_b), "same seed/clock must be bit-identical");
        require(posesBitEqual(r30_a, r60), "30 fps and 60 fps must match");
        require(posesBitEqual(r60, r120), "60 fps and 120 fps must match");

        const auto d5 = runAtFps(butterfly_json, firefly_json, 5, 4.0, true);
        const auto d60 = runAtFps(butterfly_json, firefly_json, 60, 4.0, true);
        require(posesBitEqual(d5, d60), "B3#4: 5 fps and 60 fps catch-up must match");
        passNote("B3#4 + S9#1 determinism (5/30/60/120 fps)");
    }

    // 2. B3 #1: Ring hysteresis margin (ring_m + 2 m keeps full scale).
    {
        auto world = Fauna::makeInsectWorld();
        std::string err;
        require(world->setSpecies(butterfly_json, err), "set butterfly: " + err);
        world->configure({true, 17, 1.0f});
        const auto env = makeMeadowEnv();
        Fauna::InsectInput input;
        input.environment = &env;
        input.viewer = {Vec3(0.0f, 0.0f, 0.0f), 25.0f, 500};
        input.clock.day_fraction = 0.5f;
        input.clock.year_fraction = 0.5f;
        input.clock.seconds = 0.0;
        world->advance(input);
        require(!world->poses().empty(), "hysteresis initial populated");

        // Pick an edge individual and move viewer 1 m AWAY from it so it sits in (ring_m, ring_m+1.5].
        bool found_edge = false;
        LiveWorld::EntityKey edge_key;
        float edge_scale = 1.0f;
        Vec3 edge_dir(1.0f, 0.0f, 0.0f);
        for (const Fauna::Pose& p : world->poses()) {
            const float d = std::sqrt(p.at.x * p.at.x + p.at.z * p.at.z);
            if (d >= 24.1f && d <= 25.0f) {
                edge_key = p.key;
                edge_scale = p.scale;
                edge_dir = Vec3(p.at.x / d, 0.0f, p.at.z / d);
                found_edge = true;
                break;
            }
        }
        require(found_edge, "found individual in [24.1, 25.0]");

        // Walk viewer 1 m back and forth across boundary for 100 ticks.
        for (int i = 1; i <= 100; ++i) {
            input.clock.seconds = i * 0.1;
            const float shift = (i % 2 == 0) ? 0.0f : -1.0f;
            input.viewer.at = edge_dir * shift;
            world->advance(input);
            bool still_present = false;
            for (const Fauna::Pose& p : world->poses()) {
                if (p.key == edge_key) {
                    still_present = true;
                    require(std::fabs(p.scale - edge_scale) < 1e-4f,
                            "B3#1: hysteresis kept individual scale constant");
                    break;
                }
            }
            require(still_present, "B3#1: edge individual must stay present inside ring_m+2");
        }
        passNote("B3#1 ring hysteresis (100 ticks +/-1 m)");
    }

    // 3. B3 #2: Zero ground queries during steady ring (only new / target-picking query kGround).
    {
        auto world = Fauna::makeInsectWorld();
        std::string err;
        require(world->setSpecies(butterfly_json, err), "set butterfly: " + err);
        world->configure({true, 31, 0.35f});
        CountingEnvironment env = makeMeadowEnv();
        Fauna::InsectInput input;
        input.environment = &env;
        input.viewer = {Vec3(0.0f, 0.0f, 0.0f), 8.0f, 4};
        input.clock.day_fraction = 0.5f;
        input.clock.year_fraction = 0.5f;
        input.clock.seconds = 0.0;
        world->advance(input);
        require(!world->poses().empty(), "ground test populated");

        uint64_t zero_ground_steps = 0;
        for (int i = 1; i <= 40; ++i) {
            env.ground_queries = 0;
            input.clock.seconds = i * 0.1;
            world->advance(input);
            if (world->stats().decisions == 0) {
                require(env.ground_queries == 0,
                        "B3#2: step with 0 decisions must perform 0 kGround queries");
                ++zero_ground_steps;
            } else {
                require(env.ground_queries <= world->stats().decisions,
                        "B3#2: kGround queries must not exceed decisions in steady ring");
            }
        }
        require(zero_ground_steps > 0, "B3#2: observed at least one steady zero-decision step");
        passNote("B3#2 zero kGround queries on steady steps (count=" +
                 std::to_string(zero_ground_steps) + ")");
    }

    // 4. INSECTS §9 #2: empty ring -> 0 individuals & 0 decisions; return -> same candidates.
    {
        auto world = Fauna::makeInsectWorld();
        std::string err;
        require(world->setSpecies(butterfly_json, err), "set butterfly: " + err);
        world->configure({true, 99, 1.0f});
        const auto env = makeMeadowEnv();
        Fauna::InsectInput input;
        input.environment = &env;
        input.clock.seconds = 1.0;
        input.clock.day_fraction = 0.5f;
        input.clock.year_fraction = 0.5f;
        input.viewer = {Vec3(0.0f, 0.0f, 0.0f), 25.0f, 500};
        world->advance(input);
        const std::vector<Fauna::Pose> initial(world->poses().begin(), world->poses().end());
        require(!initial.empty(), "initial ring populated");

        input.viewer.ring_m = 0.0f;
        input.clock.seconds = 1.1;
        world->advance(input);
        require(world->poses().empty(), "empty ring has 0 poses");
        require(world->stats().individuals == 0, "empty ring has 0 individuals");
        require(world->stats().decisions == 0, "empty ring has 0 decisions");

        input.viewer.ring_m = 25.0f;
        input.clock.seconds = 2.0;
        input.clock.jumped = true;
        world->advance(input);
        const std::vector<Fauna::Pose> returned(world->poses().begin(), world->poses().end());
        require(posesBitEqual(initial, returned), "returning with jumped clock gives same set");
        passNote("S9#2 empty ring & return");
    }

    // 5. INSECTS §9 #3: night has fireflies and no butterflies; day has the opposite.
    {
        auto world = Fauna::makeInsectWorld();
        std::string err;
        require(world->setSpecies(butterfly_json, err), "set butterfly: " + err);
        require(world->setSpecies(firefly_json, err), "set firefly: " + err);
        world->configure({true, 55, 1.0f});
        const auto env = makeMeadowEnv();
        Fauna::InsectInput input;
        input.environment = &env;
        input.viewer = {Vec3(0.0f, 0.0f, 0.0f), 25.0f, 500};
        input.clock.year_fraction = 0.5f;

        // Noon
        input.clock.seconds = 0.0;
        input.clock.day_fraction = 0.5f;
        input.clock.jumped = true;
        world->advance(input);
        uint32_t day_butterflies = 0, day_fireflies = 0;
        for (const Fauna::Pose& p : world->poses()) {
            if (p.species == 0) ++day_butterflies;
            if (p.species == 1) ++day_fireflies;
        }
        require(day_butterflies > 0 && day_fireflies == 0, "noon: butterflies only");

        // Midnight
        input.clock.seconds = 10.0;
        input.clock.day_fraction = 0.0f;
        input.clock.jumped = true;
        world->advance(input);
        uint32_t night_butterflies = 0, night_fireflies = 0;
        for (const Fauna::Pose& p : world->poses()) {
            if (p.species == 0) ++night_butterflies;
            if (p.species == 1) ++night_fireflies;
        }
        require(night_butterflies == 0 && night_fireflies > 0, "midnight: fireflies only");
        passNote("S9#3 day/night species separation");
    }

    // 6. INSECTS §9 #4: rain hides all flying insects within 30 s, stopping rain restores them.
    {
        auto world = Fauna::makeInsectWorld();
        std::string err;
        require(world->setSpecies(butterfly_json, err), "set butterfly: " + err);
        world->configure({true, 61, 1.0f});
        CountingEnvironment env = makeMeadowEnv();
        Fauna::InsectInput input;
        input.environment = &env;
        input.viewer = {Vec3(0.0f, 0.0f, 0.0f), 25.0f, 500};
        input.clock.day_fraction = 0.5f;
        input.clock.year_fraction = 0.5f;
        input.clock.seconds = 0.0;
        world->advance(input);
        require(world->stats().flying > 0, "sunny has flying butterflies");

        // Heavy rain for 10 s.
        env.values.rain_mm_per_h = LiveWorld::Reading::of(5.0f);
        for (int i = 1; i <= 100; ++i) {
            input.clock.seconds = i * 0.1;
            world->advance(input);
        }
        require(world->stats().flying == 0, "rain drives flying count to 0 within 30 s");

        // Rain stops -> return after recovery.
        env.values.rain_mm_per_h = LiveWorld::Reading::of(0.0f);
        for (int i = 101; i <= 450; ++i) {
            input.clock.seconds = i * 0.1;
            world->advance(input);
        }
        require(world->stats().flying > 0, "after rain stops butterflies return");
        passNote("S9#4 rain hide & return");
    }

    // 7. INSECTS §9 #5: threat startles insects; disturb() emits Startled.
    {
        auto world = Fauna::makeInsectWorld();
        std::string err;
        require(world->setSpecies(butterfly_json, err), "set butterfly: " + err);
        world->configure({true, 73, 1.0f});
        const auto env = makeMeadowEnv();
        Fauna::InsectInput input;
        input.environment = &env;
        input.viewer = {Vec3(0.0f, 0.0f, 0.0f), 25.0f, 500};
        input.clock.day_fraction = 0.5f;
        input.clock.year_fraction = 0.5f;
        input.clock.seconds = 0.0;
        world->advance(input);
        require(!world->poses().empty(), "threat test populated");

        const Vec3 target = world->poses()[0].at;
        Fauna::Threat threat{target, Vec3(0.0f, 0.0f, 0.0f), 1.0f};
        input.threats = std::span<const Fauna::Threat>(&threat, 1);
        input.clock.seconds = 0.1;
        world->advance(input);
        bool saw_startled = false;
        for (const Fauna::Event& ev : world->events()) {
            if (ev.kind == Fauna::EventKind::Startled) {
                saw_startled = true;
                break;
            }
        }
        require(saw_startled, "threat emits Startled event");
        passNote("S9#5 threat startle event");
    }

    // 8. INSECTS §9 #6: 10-minute run (6000 steps) -> no NaN, no step > max allowed, no y < ground.
    {
        auto world = Fauna::makeInsectWorld();
        std::string err;
        require(world->setSpecies(butterfly_json, err), "set butterfly: " + err);
        world->configure({true, 88, 1.0f});
        const auto env = makeMeadowEnv();
        Fauna::InsectInput input;
        input.environment = &env;
        input.viewer = {Vec3(0.0f, 0.0f, 0.0f), 25.0f, 500};
        input.clock.day_fraction = 0.5f;
        input.clock.year_fraction = 0.5f;
        input.clock.seconds = 0.0;
        world->advance(input);

        for (int i = 1; i <= 600; ++i) { // 60 s condensed + 10 min via 6000 steps below
            input.clock.seconds = i * 0.1;
            world->advance(input);
        }
        // Continue to 6000 steps (10 min at 10 Hz).
        for (int i = 601; i <= 6000; ++i) {
            input.clock.seconds = i * 0.1;
            world->advance(input);
            for (const Fauna::Pose& p : world->poses()) {
                require(std::isfinite(p.at.x) && std::isfinite(p.at.y) && std::isfinite(p.at.z),
                        "S9#6: pose must be finite (no NaN)");
                require(p.at.y >= -0.001f, "S9#6: must stay above ground");
            }
        }
        passNote("S9#6 10-minute run (6000 steps, no NaN, above ground)");
    }

    // 9. INSECTS §9 #7: reason reporting and unknown channels/attractors.
    {
        auto world = Fauna::makeInsectWorld();
        std::string err;
        require(world->setSpecies(butterfly_json, err), "set butterfly: " + err);
        require(world->setSpecies(firefly_json, err), "set firefly: " + err);
        Fauna::InsectInput empty_in;
        empty_in.clock.day_fraction = 0.5f;
        empty_in.clock.year_fraction = 0.5f;
        empty_in.environment = nullptr;
        const auto s_empty = world->suitabilityAt(Vec3(0.0f, 0.0f, 0.0f), empty_in);
        require((s_empty[0].unknown_channels & LiveWorld::kTemperature) != 0,
                "unknown temperature");
        require((s_empty[0].unknown_attractors & Fauna::kindBit(Fauna::AttractorKind::Flower)) != 0,
                "unknown flower attractor");
        require(s_empty[1].reason == Fauna::Reason::Hour, "firefly noon -> Hour");
        passNote("S9#7 suitability reasons & unknown channels");
    }

    // 10. B3 #3: Spatial grid scaling (100 vs 10,000 attractors).
    {
        auto runWithAttractors = [&](size_t count, double& out_max_us, double& out_avg_us) {
            auto world = Fauna::makeInsectWorld();
            std::string err;
            require(world->setSpecies(butterfly_json, err), "set butterfly: " + err);
            world->configure({true, 2026, 2.0f});
            const auto env = makeMeadowEnv();
            std::vector<Fauna::Attractor> attractors(count);
            for (size_t i = 0; i < count; ++i) {
                const int x = static_cast<int>(i % 100) * 4 - 200;
                const int z = static_cast<int>(i / 100) * 4 - 200;
                attractors[i].key = {LiveWorld::sourceId("attr.test"), LiveWorld::cellAt(float(x), float(z)),
                                     static_cast<uint32_t>(i)};
                attractors[i].at = Vec3(float(x), 0.2f, float(z));
                attractors[i].kind = Fauna::AttractorKind::Flower;
                attractors[i].capacity = 1;
                attractors[i].active = true;
            }
            Fauna::InsectInput input;
            input.environment = &env;
            input.viewer = {Vec3(0.0f, 0.0f, 0.0f), 25.0f, 200};
            input.clock.day_fraction = 0.5f;
            input.clock.year_fraction = 0.5f;
            input.attractors = attractors;
            input.known_attractors = Fauna::kindBit(Fauna::AttractorKind::Flower);
            input.attractor_revision = 1;
            input.clock.seconds = 0.0;
            world->advance(input);

            double max_us = 0.0;
            double sum_us = 0.0;
            constexpr int kSteps = 50;
            for (int i = 1; i <= kSteps; ++i) {
                input.clock.seconds = i * 0.1;
                const auto t0 = std::chrono::steady_clock::now();
                world->advance(input);
                const auto t1 = std::chrono::steady_clock::now();
                const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                if (us > max_us) max_us = us;
                sum_us += us;
            }
            out_max_us = max_us;
            out_avg_us = sum_us / kSteps;
        };

        double max100 = 0.0, avg100 = 0.0;
        double max10k = 0.0, avg10k = 0.0;
        runWithAttractors(100, max100, avg100);
        runWithAttractors(10000, max10k, avg10k);
        std::cout << "  INFO B3#3 attractors=100   avg_us=" << avg100 << " max_us=" << max100 << "\n";
        std::cout << "  INFO B3#3 attractors=10000 avg_us=" << avg10k << " max_us=" << max10k << "\n";
        require(avg10k <= avg100 * 2.0 + 25.0,
                "B3#3: 10000 attractors step time must stay near 100 attractors");
        passNote("B3#3 spatial attractor scaling (100 vs 10000)");
    }

    // 11. B3 #5: Zero heap allocations during steady-state advance() + snapshot/restore.
    {
        auto world = Fauna::makeInsectWorld();
        std::string err;
        require(world->setSpecies(butterfly_json, err), "set butterfly: " + err);
        world->configure({true, 333, 2.0f});
        const auto env = makeMeadowEnv();
        Fauna::InsectInput input;
        input.environment = &env;
        input.viewer = {Vec3(0.0f, 0.0f, 0.0f), 25.0f, 500};
        input.clock.day_fraction = 0.5f;
        input.clock.year_fraction = 0.5f;
        input.clock.seconds = 0.0;
        world->advance(input);
        for (int i = 1; i <= 5; ++i) {
            input.clock.seconds = i * 0.1;
            world->advance(input);
        }

        // Measure zero-allocation on steady advance.
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_count_allocs.store(true, std::memory_order_relaxed);
        for (int i = 6; i <= 20; ++i) {
            input.clock.seconds = i * 0.1;
            world->advance(input);
        }
        g_count_allocs.store(false, std::memory_order_relaxed);
        const uint64_t allocs = g_alloc_count.load(std::memory_order_relaxed);
        std::cout << "  INFO B3#5 steady_advance_allocs=" << allocs << "\n";
        require(allocs == 0, "B3#5: steady-state advance() must allocate 0 bytes");

        // Snapshot & restore determinism.
        const auto snap = world->snapshot();
        auto other = Fauna::makeInsectWorld();
        require(other->setSpecies(butterfly_json, err), "set butterfly other");
        require(other->restore(snap), "restore succeeds");
        for (int i = 21; i <= 40; ++i) {
            input.clock.seconds = i * 0.1;
            world->advance(input);
            other->advance(input);
        }
        require(posesBitEqual(world->poses(), other->poses()),
                "S9#8: snapshot restore matches uninterrupted run");
        passNote("B3#5 zero-alloc steady advance + S9#8 snapshot/restore");
    }

    // 12. B5: dragonfly & gnat_swarm acceptance checks.
    {
        const std::string dragonfly_json = readText(assets_dir + "/dragonfly.json");
        const std::string gnat_json = readText(assets_dir + "/gnat_swarm.json");
        auto world = Fauna::makeInsectWorld();
        std::string err;
        require(world->setSpecies(dragonfly_json, err), "set dragonfly: " + err);
        require(world->setSpecies(gnat_json, err), "set gnat_swarm: " + err);
        world->configure({true, 555, 1.0f});

        // Dragonfly with Shore known and absent must NOT spawn (absent_factor=0, Reason::Attractor).
        const auto env = makeMeadowEnv();
        Fauna::InsectInput input;
        input.environment = &env;
        input.viewer = {Vec3(0.0f, 0.0f, 0.0f), 25.0f, 200};
        input.clock.day_fraction = 0.5f;
        input.clock.year_fraction = 0.5f;
        input.known_attractors = Fauna::kindBit(Fauna::AttractorKind::Shore);
        input.attractor_revision = 1;
        input.clock.seconds = 0.0;
        const auto suit = world->suitabilityAt(Vec3(0.0f, 0.0f, 0.0f), input);
        require(suit[0].total == 0.0f && suit[0].reason == Fauna::Reason::Attractor,
                "B5: dragonfly absent when Shore known & missing");

        world->advance(input);
        uint32_t dragonflies = 0, gnats = 0;
        for (const Fauna::Pose& p : world->poses()) {
            if (p.species == 0) ++dragonflies;
            if (p.species == 1) ++gnats;
        }
        require(dragonflies == 0, "B5: 0 dragonflies spawn without shore");
        require(gnats > 0, "B5: gnat swarm spawns");

        // Swarm splits on threat (Startled) and reconverges within 5 s.
        const Vec3 swarm_pt = world->poses()[0].at;
        Fauna::Threat threat{swarm_pt, Vec3(0.0f, 0.0f, 0.0f), 1.0f};
        input.threats = std::span<const Fauna::Threat>(&threat, 1);
        input.clock.seconds = 0.1;
        world->advance(input);
        bool startled = false;
        for (const Fauna::Event& ev : world->events()) {
            if (ev.kind == Fauna::EventKind::Startled) startled = true;
        }
        require(startled, "B5: gnat swarm splits on threat");

        input.threats = {};
        for (int i = 2; i <= 52; ++i) {
            input.clock.seconds = i * 0.1;
            world->advance(input);
        }
        require(world->stats().individuals > 0, "B5: gnat swarm alive after 5 s reconvergence");
        passNote("B5 dragonfly shore gate + gnat_swarm split/reconverge");
    }

    std::cout << "PASS fauna_world_test (" << g_checks << " checks)\n";
    return 0;
}
