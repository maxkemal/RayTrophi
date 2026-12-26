#include "Fauna/InsectWorld.h"
#include "LiveWorld/Environment.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// B6 soak test: all 4 insect species, 3 world days of day/night, rain, wind and walking viewer.
// Verifies population cap, no NaN, above ground, no sudden scale jumps, and identical digest
// across two runs with the same seed.
namespace {

uint64_t fnvMix(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ p[i]) * 0x100000001B3ull;
    }
    return h;
}

std::string readText(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "FAIL: open " << path << "\n";
        std::exit(1);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct DynamicEnv final : public LiveWorld::Environment {
    float ground_y = 0.0f;
    float rain_mm_h = 0.0f;
    float wind_mps = 1.0f;
    float temp_k = 295.15f;
    float water_dist = 4.0f;

    LiveWorld::EnvironmentSample sample(const Vec3&, const LiveWorld::ClockSample&,
                                        uint32_t) const override {
        LiveWorld::EnvironmentSample s;
        s.temperature_k = LiveWorld::Reading::of(temp_k);
        s.relative_humidity = LiveWorld::Reading::of(0.55f);
        s.rain_mm_per_h = LiveWorld::Reading::of(rain_mm_h);
        s.wind_mps = LiveWorld::Reading::of(wind_mps);
        s.wind = Vec3(wind_mps * 0.7f, 0.0f, wind_mps * 0.7f);
        s.ground_y = LiveWorld::Reading::of(ground_y);
        s.water_distance_m = LiveWorld::Reading::of(water_dist);
        return s;
    }
};

uint64_t runSoak(const std::string& assets_dir, uint64_t seed) {
    auto world = Fauna::makeInsectWorld();
    std::string err;
    const char* files[] = {"butterfly.json", "firefly.json", "dragonfly.json", "gnat_swarm.json"};
    for (const char* name : files) {
        if (!world->setSpecies(readText(assets_dir + "/" + name), err)) {
            std::cerr << "FAIL: setSpecies " << name << ": " << err << "\n";
            std::exit(1);
        }
    }
    world->configure({true, seed, 1.0f});

    std::vector<Fauna::Attractor> attractors;
    for (int i = 0; i < 16; ++i) {
        const float x = static_cast<float>((i % 4) * 12 - 18);
        const float z = static_cast<float>((i / 4) * 12 - 18);
        Fauna::Attractor a;
        a.key = {LiveWorld::sourceId("soak.attr"), LiveWorld::cellAt(x, z),
                 static_cast<uint32_t>(i)};
        a.at = Vec3(x, 0.2f, z);
        a.kind = (i % 2 == 0) ? Fauna::AttractorKind::Flower : Fauna::AttractorKind::Shore;
        a.capacity = 2;
        a.active = true;
        attractors.push_back(a);
    }

    DynamicEnv env;
    Fauna::InsectInput input;
    input.environment = &env;
    input.attractors = attractors;
    input.known_attractors =
        Fauna::kindBit(Fauna::AttractorKind::Flower) | Fauna::kindBit(Fauna::AttractorKind::Shore);
    input.attractor_revision = 1;
    input.viewer = {Vec3(0.0f, 0.0f, 0.0f), 25.0f, 200};
    input.clock.year_fraction = 0.5f;

    uint64_t digest = 0xCBF29CE484222325ull;
    uint64_t prev_rebuilds = 0;
    std::vector<std::pair<LiveWorld::EntityKey, float>> prev_scales;

    // 3 world days: sample 1200 steps per day (day/night, rain bursts, walking viewer).
    constexpr int kDays = 3;
    constexpr int kStepsPerDay = 1200;
    for (int d = 0; d < kDays; ++d) {
        for (int s = 0; s < kStepsPerDay; ++s) {
            const double t = d * 86400.0 + s * 0.1;
            const float day_frac = static_cast<float>(s) / static_cast<float>(kStepsPerDay);
            input.clock.seconds = t;
            input.clock.day_fraction = day_frac;
            input.clock.jumped = (s == 0 && d > 0);
            input.viewer.at = Vec3(std::sin(static_cast<float>(t) * 0.02f) * 18.0f, 0.0f,
                                   std::cos(static_cast<float>(t) * 0.017f) * 18.0f);
            env.rain_mm_h = (s >= 400 && s < 480) ? 3.0f : 0.0f;
            env.wind_mps = 1.0f + 2.0f * std::max(0.0f, std::sin(static_cast<float>(s) * 0.01f));
            env.temp_k = 289.15f + 10.0f * std::sin(day_frac * 6.283185f);

            world->advance(input);
            const auto stats = world->stats();
            if (stats.individuals > input.viewer.max_individuals) {
                std::cerr << "FAIL: B6 population cap exceeded\n";
                std::exit(1);
            }
            const bool rebuilt = (stats.rebuilds != prev_rebuilds);
            prev_rebuilds = stats.rebuilds;

            const auto poses = world->poses();
            for (const Fauna::Pose& p : poses) {
                if (!std::isfinite(p.at.x) || !std::isfinite(p.at.y) || !std::isfinite(p.at.z) ||
                    !std::isfinite(p.scale)) {
                    std::cerr << "FAIL: B6 NaN pose\n";
                    std::exit(1);
                }
                if (p.at.y < env.ground_y - 0.001f) {
                    std::cerr << "FAIL: B6 pose below ground\n";
                    std::exit(1);
                }
                if (!rebuilt) {
                    for (const auto& [k, ps] : prev_scales) {
                        if (k == p.key && std::fabs(p.scale - ps) > 0.55f) {
                            std::cerr << "FAIL: B6 sudden scale jump\n";
                            std::exit(1);
                        }
                    }
                }
                digest = fnvMix(digest, &p.at, sizeof(Vec3));
                digest = fnvMix(digest, &p.scale, sizeof(float));
            }
            prev_scales.clear();
            for (const Fauna::Pose& p : poses) {
                prev_scales.push_back({p.key, p.scale});
            }
        }
    }
    return digest;
}

} // namespace

int main(int argc, char** argv) {
    const std::string assets_dir = argc > 1 ? argv[1] : "RayTrophiStudio/assets/fauna/insects";
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t h1 = runSoak(assets_dir, 20261223ull);
    const uint64_t h2 = runSoak(assets_dir, 20261223ull);
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    if (h1 != h2) {
        std::cerr << "FAIL: B6 digest mismatch " << std::hex << h1 << " != " << h2 << "\n";
        return 1;
    }
    if (elapsed_s > 60.0) {
        std::cerr << "FAIL: B6 exceeded 60s budget (" << elapsed_s << "s)\n";
        return 1;
    }
    std::cout << "PASS fauna_soak_test (3 world days x 2 runs, digest=0x" << std::hex << h1
              << std::dec << ", elapsed=" << elapsed_s << "s)\n";
    return 0;
}
