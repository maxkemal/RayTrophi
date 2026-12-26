#include "Fauna/AnimalWorld.h"
#include "../RayTrophiStudio/source/src/Fauna/FaunaBehaviors.h"
#include "Fauna/BirdWorld.h"
#include "Fauna/InsectWorld.h"
#include "LiveWorld/Environment.h"
#include "LiveWorld/Habitat.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void require(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

std::string readText(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    require(in.is_open(), "open " + p.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

struct MockHabitat final : LiveWorld::Habitat {
    Vec3 waterAt{0.0f, 3.0f, 0.0f};
    Vec3 coverAt{0.0f, 0.0f, 0.0f};
    Vec3 pastureAt{8.0f, 0.0f, 8.0f};
    bool hasWater = true;
    bool hasCover = true;
    bool hasPasture = true;

    LiveWorld::HabitatSample sample(const Vec3&, const LiveWorld::ClockSample&) const override {
        LiveWorld::HabitatSample s;
        s.pasture_kg_m2 = LiveWorld::Reading::of(0.5f);
        s.browse_kg_m2 = LiveWorld::Reading::of(0.5f);
        s.cover = LiveWorld::Reading::of(0.8f);
        s.walkable = LiveWorld::Reading::of(1.0f);
        return s;
    }

    LiveWorld::Place find(LiveWorld::Resource what, const Vec3&, float,
                          const LiveWorld::ClockSample&) const override {
        LiveWorld::Place p;
        p.known = true;
        if (what == LiveWorld::Resource::Water && hasWater) {
            p.found = true;
            p.at = waterAt;
            p.amount = 1.0f;
        } else if (what == LiveWorld::Resource::Cover && hasCover) {
            p.found = true;
            p.at = coverAt;
            p.amount = 1.0f;
        } else if (what == LiveWorld::Resource::Pasture && hasPasture) {
            p.found = true;
            p.at = pastureAt;
            p.amount = 1.0f;
        }
        return p;
    }

    uint64_t revision() const override { return 1; }
};

void testKalan6Insects() {
    using namespace Fauna;
    namespace fs = std::filesystem;

    // 1. Every insect JSON on disk must load cleanly through InsectWorld::setSpecies().
    auto allWorld = makeInsectWorld();
    std::string err;
    int loaded = 0;
    for (const auto& entry : fs::directory_iterator("RayTrophiStudio/assets/fauna/insects")) {
        if (entry.path().extension() != ".json") continue;
        require(allWorld->setSpecies(readText(entry.path()), err),
                entry.path().filename().string() + ": " + err);
        ++loaded;
    }
    require(loaded == 12, "expected 12 insect species files, loaded " + std::to_string(loaded));

    // Sabotage: a flying species (wing_pairs: 1) with height_m [0.0, 0.05] must still be rejected.
    {
        auto w = makeInsectWorld();
        std::string bee = readText("RayTrophiStudio/assets/fauna/insects/bee.json");
        const auto pos = bee.find("\"height_m\"");
        require(pos != std::string::npos, "bee height_m found");
        const auto br0 = bee.find('[', pos);
        const auto br1 = bee.find(']', br0);
        bee.replace(br0, br1 - br0 + 1, "[0.0, 0.05]");
        require(!w->setSpecies(bee, err), "flying bee with height_m min=0.0 must fail");
    }

    // 2. Ground walkers (ant, spider, stag_beetle) walk on y == ground_y (not floating at +0.1m).
    LiveWorld::FixedEnvironment env;
    env.values.ground_y = LiveWorld::Reading::of(2.5f);
    env.values.temperature_k = LiveWorld::Reading::of(295.15f);
    env.values.rain_mm_per_h = LiveWorld::Reading::of(0.0f);
    env.values.wind_mps = LiveWorld::Reading::of(0.5f);

    for (const char* file : {"RayTrophiStudio/assets/fauna/insects/ant.json",
                             "RayTrophiStudio/assets/fauna/insects/spider.json",
                             "RayTrophiStudio/assets/fauna/insects/stag_beetle.json"}) {
        auto w = makeInsectWorld();
        require(w->setSpecies(readText(file), err), std::string(file) + ": " + err);
        InsectSettings cfg;
        cfg.enabled = true;
        cfg.seed = 42;
        cfg.density = 2.0f;
        w->configure(cfg);

        InsectInput in;
        in.environment = &env;
        in.viewer.at = Vec3(0.0f, 2.5f, 0.0f);
        in.clock.day_fraction = 0.80f; // active for ant, spider, and stag_beetle
        in.clock.year_fraction = 0.50f;
        in.clock.seconds = 0.0;
        in.clock.jumped = true;
        w->advance(in);
        in.clock.jumped = false;

        for (int s = 1; s <= 30; ++s) {
            in.clock.seconds = double(s) * 0.1;
            w->advance(in);
        }
        const auto poses = w->poses();
        require(!poses.empty(), std::string(file) + " spawned 0 individuals");
        for (const auto& p : poses) {
            require(std::abs(p.at.y - 2.5f) < 1e-3f,
                    std::string(file) + " floating at y=" + std::to_string(p.at.y));
        }
    }

    // 3. Flying bee still flies above ground_y + 0.1m.
    {
        auto w = makeInsectWorld();
        require(w->setSpecies(readText("RayTrophiStudio/assets/fauna/insects/bee.json"), err),
                "bee: " + err);
        InsectSettings cfg;
        cfg.enabled = true;
        cfg.seed = 7;
        cfg.density = 2.0f;
        w->configure(cfg);

        InsectInput in;
        in.environment = &env;
        in.viewer.at = Vec3(0.0f, 2.5f, 0.0f);
        in.clock.day_fraction = 0.50f;
        in.clock.year_fraction = 0.50f;
        in.clock.seconds = 0.0;
        in.clock.jumped = true;
        w->advance(in);
        in.clock.jumped = false;
        for (int s = 1; s <= 10; ++s) {
            in.clock.seconds = double(s) * 0.1;
            w->advance(in);
        }
        require(!w->poses().empty(), "bee spawned");
        bool anyAirborne = false;
        for (const auto& p : w->poses()) {
            if (p.at.y >= 2.5f + 0.099f) anyAirborne = true;
        }
        require(anyAirborne, "flying bee remains airborne");
    }
}

// A walker on a slope stays on the ground under it.
void testWalkersFollowGround() {
    using namespace Fauna;
    struct Slope final : LiveWorld::Environment {
        LiveWorld::EnvironmentSample sample(const Vec3& p, const LiveWorld::ClockSample&,
                                            uint32_t) const override {
            LiveWorld::EnvironmentSample out;
            out.ground_y = LiveWorld::Reading::of(0.4f * p.x);
            out.temperature_k = LiveWorld::Reading::of(295.15f);
            out.rain_mm_per_h = LiveWorld::Reading::of(0.0f);
            return out;
        }
    } slope;
    for (const std::string name : {"ant", "spider", "stag_beetle"}) {
        auto w = makeInsectWorld();
        std::string err;
        require(w->setSpecies(readText("RayTrophiStudio/assets/fauna/insects/" + name + ".json"), err),
                name + ": " + err);
        InsectSettings cfg;
        cfg.density = 2.0f;
        w->configure(cfg);
        InsectInput in;
        in.environment = &slope;
        in.clock.day_fraction = 0.80f;
        in.clock.year_fraction = 0.50f;
        in.clock.jumped = true;
        w->advance(in);
        in.clock.jumped = false;
        for (int s = 1; s <= 300; ++s) {
            in.clock.seconds = double(s) * 0.1;
            w->advance(in);
        }
        require(!w->poses().empty(), name + " spawned");
        for (const auto& p : w->poses()) {
            const float gap = std::abs(p.at.y - 0.4f * p.at.x);
            require(gap < 0.02f, name + " off the slope by " + std::to_string(gap) + " m");
        }
    }
}

// Ponds: disks of 9 m radius every 70 m, surface at y = 1, land at y = 2.
struct PondEnvironment final : LiveWorld::Environment {
    static float bank(const Vec3& p) {
        return std::hypot(p.x - std::round(p.x / 70.0f) * 70.0f,
                          p.z - std::round(p.z / 70.0f) * 70.0f) - 9.0f;
    }
    LiveWorld::EnvironmentSample sample(const Vec3& p, const LiveWorld::ClockSample&,
                                        uint32_t channels) const override {
        LiveWorld::EnvironmentSample out;
        const float d = bank(p);
        if (channels & LiveWorld::kGround) out.ground_y = LiveWorld::Reading::of(d <= 0 ? 1.0f : 2.0f);
        if (channels & LiveWorld::kWaterDistance)
            out.water_distance_m = LiveWorld::Reading::of(std::max(0.0f, d));
        return out;
    }
};

struct PondHabitat final : LiveWorld::Habitat {
    LiveWorld::HabitatSample sample(const Vec3&, const LiveWorld::ClockSample&) const override {
        return {};
    }
    LiveWorld::Place find(LiveWorld::Resource what, const Vec3& at, float reach,
                          const LiveWorld::ClockSample&) const override {
        LiveWorld::Place p;
        p.known = true;
        const bool water = what == LiveWorld::Resource::Water;
        const float cell = water ? 70.0f : 23.0f;
        p.at = Vec3(std::round(at.x / cell) * cell + (water ? 7.0f : 0.0f), water ? 0.2f : 2.0f,
                    std::round(at.z / cell) * cell);
        p.found = std::hypot(p.at.x - at.x, p.at.z - at.z) < reach;
        p.amount = 1.0f;
        return p;
    }
    uint64_t revision() const override { return 1; }
};

// Ten minutes with a walking viewer and a returning threat. Any clock-placed pose shows up as a jump.
void testBirdPathsStayContinuous() {
    using namespace Fauna;
    PondEnvironment env;
    PondHabitat hab;
    for (const std::string name : {"duck", "hawk"}) {
        auto w = makeBirdWorld();
        std::string err;
        require(w->setSpecies(readText("RayTrophiStudio/assets/fauna/birds/" + name + ".json"), err),
                name + ": " + err);
        w->configure({true, 11, 2.0f, 200.0f, 60});
        BirdInput in;
        in.environment = &env;
        in.habitat = &hab;
        in.clock.day_fraction = 0.50f;
        in.clock.jumped = true;
        w->advance(in);
        in.clock.jumped = false;
        require(!w->poses().empty(), name + " spawned");

        std::vector<BirdPose> before(w->poses().begin(), w->poses().end());
        size_t swimming = 0, onLand = 0, flying = 0, stooping = 0;
        for (int s = 1; s <= 6000; ++s) {
            in.clock.seconds = double(s) * 0.1;
            in.viewer.at = Vec3(float(s) * 0.05f, 2.0f, 0.0f);
            Threat threat;
            threat.at = before.front().at;
            threat.radius = 3.0f;
            in.threats = s % 700 > 690 ? std::span<const Threat>(&threat, 1) : std::span<const Threat>();
            w->advance(in);
            const auto poses = w->poses();
            require(poses.size() == before.size(), name + " count changed");
            for (size_t i = 0; i < poses.size(); ++i) {
                const float moved = (poses[i].at - before[i].at).length();
                if (moved > 4.0f) {
                    require(false, name + " jumped " + std::to_string(moved) + " m in one step");
                }
                if (poses[i].state != BirdState::GroundFeed) {
                    ++flying;
                    stooping += poses[i].at.y < 7.0f;
                } else {
                    ++(PondEnvironment::bank(poses[i].at) <= 0.0f ? swimming : onLand);
                }
            }
            before.assign(poses.begin(), poses.end());
        }
        if (name == "duck") {
            require(swimming > onLand, "ducks rest mostly on water");
            require(flying > swimming / 4, "ducks still fly");
        } else {
            require(stooping > 0 && stooping < flying / 4, "hawk stoops now and then");
        }
    }
}

void testKalan4Animals() {
    using namespace Fauna;
    LiveWorld::FixedEnvironment env;
    env.values.ground_y = LiveWorld::Reading::of(0.0f);
    env.values.slope_deg = LiveWorld::Reading::of(0.0f);
    MockHabitat hab;
    hab.coverAt = Vec3(2.0f, 0.0f, 2.0f);

    // 1. Cover is a habitat cell, not a trunk: a squirrel must not climb thin air there.
    {
        auto w = makeAnimalWorld();
        std::string err;
        require(w->setSpecies(readText("RayTrophiStudio/assets/fauna/animals/squirrel.json"), err),
                "squirrel: " + err);
        AnimalSettings cfg;
        cfg.enabled = true;
        cfg.seed = 9;
        cfg.density = 3.0f;
        cfg.region_centre = Vec3(0.0f, 0.0f, 0.0f);
        cfg.region_m = 40.0f;
        cfg.light_m = 60.0f;
        cfg.full_m = 40.0f;
        w->configure(cfg);

        AnimalInput in;
        in.environment = &env;
        in.habitat = &hab;
        in.viewer.at = Vec3(0.0f, 1.5f, 0.0f);
        in.clock.day_fraction = 0.50f;
        in.clock.seconds = 0.0;
        in.clock.jumped = true;
        w->advance(in);
        in.clock.jumped = false;

        bool anyClimbed = false;
        for (int s = 1; s <= 120; ++s) {
            in.clock.seconds = double(s) * 0.1;
            w->advance(in);
            for (const auto& p : w->poses()) {
                if (p.at.y > 0.35f) anyClimbed = true;
            }
        }
        require(!w->poses().empty(), "squirrel spawned");
        require(!anyClimbed, "squirrel stays on the ground");

        const auto key = w->poses().front().key;
        AnimalPose current;
        AnimalNeeds needs;
        require(w->inspect(key, current, needs), "inspect squirrel");
        const Behaviors::TrunkTarget tree{current.at + Vec3(1, 0, 0), 0.19f, 3.f};
        in.trunks = {&tree, 1};
        bool climbed = false;
        bool removed = false;
        bool resumed = false;
        int grounded = 0;
        float peak = 0;
        for (int tick = 1; tick <= 6000; ++tick) {
            const Vec3 before = current.at;
            in.clock.seconds = double(120 + tick) / 10;
            w->advance(in);
            require(w->inspect(key, current, needs), "squirrel retained");
            const float distance = (current.at - before).length();
            require(std::isfinite(distance) && distance < 0.6f, "no teleport in 10 minutes");
            peak = std::max(peak, distance);
            if (current.climbing) {
                const Vec3 delta = current.at - tree.base;
                require(!removed && std::abs(std::hypot(delta.x, delta.z) - 0.23f) < 0.002f,
                        "feet touch the supplied trunk");
                require(current.up.y < 0.1f && current.up.length() > 0.99f, "climbing pose");
                climbed = true;
                if (!resumed && current.at.y > 0.5f) {
                    const auto saved = w->snapshot();
                    require(w->restore(saved), "restore during ascent");
                    AnimalPose restored;
                    require(w->inspect(key, restored, needs) && restored.climbing &&
                            restored.at == current.at && restored.up == current.up,
                            "climbing pose survives restore");
                    resumed = true;
                }
                if (current.at.y > 1.0f && tick > 10) {
                    in.trunks = {};
                    removed = true;
                }
            }
            if (removed && ++grounded > 15) {
                require(std::abs(current.at.y) < 0.001f, "no hovering after tree removal");
            }
        }
        require(climbed && resumed && removed, "climb, restore and removal exercised");
        std::cout << "squirrel 6000 ticks max_step_m=" << peak << "\n";
    }

    // 2. Deer stays grounded (y == 0.0) even with identical Cover habitat.
    {
        auto w = makeAnimalWorld();
        std::string err;
        require(w->setSpecies(readText("RayTrophiStudio/assets/fauna/animals/red_deer.json"), err),
                "red_deer: " + err);
        AnimalSettings cfg;
        cfg.enabled = true;
        cfg.seed = 9;
        cfg.density = 2.0f;
        cfg.region_centre = Vec3(0.0f, 0.0f, 0.0f);
        cfg.region_m = 100.0f;
        cfg.light_m = 120.0f;
        cfg.full_m = 60.0f;
        w->configure(cfg);

        AnimalInput in;
        in.environment = &env;
        in.habitat = &hab;
        in.viewer.at = Vec3(0.0f, 1.5f, 0.0f);
        in.clock.day_fraction = 0.50f;
        in.clock.seconds = 0.0;
        in.clock.jumped = true;
        w->advance(in);
        in.clock.jumped = false;

        for (int s = 1; s <= 30; ++s) {
            in.clock.seconds = double(s) * 0.1;
            w->advance(in);
        }
        require(!w->poses().empty(), "deer spawned");
        for (const auto& p : w->poses()) {
            require(std::abs(p.at.y) < 1e-3f, "deer stays on ground y=0, got " + std::to_string(p.at.y));
        }
    }
}

void testPerception() {
    using namespace Fauna;
    auto run = [](Cue kind, bool wall, float intensity) {
        auto world = makeAnimalWorld();
        std::string error;
        require(world->setSpecies(
            readText("RayTrophiStudio/assets/fauna/animals/red_deer.json"), error), error);
        AnimalSettings settings;
        settings.seed = 17;
        settings.region_m = 1;
        world->configure(settings);
        AnimalInput in;
        in.clock.day_fraction = 0.5;
        in.clock.seconds = 0;
        world->advance(in);
        require(world->poses().size() == 1, "single animal");
        const Vec3 origin = world->poses()[0].at;
        const AnimalStimulus stimulus{kind, origin + Vec3(6, 0, 0), intensity, 0, 0.2};
        const SightBox blocker{origin + Vec3(2, -1, -3), origin + Vec3(3, 2, 3)};
        in.stimuli = {&stimulus, 1};
        if (wall) {
            in.obstacles = {&blocker, 1};
        }
        std::vector<AnimalPose> trace;
        for (int step = 1; step <= 30; ++step) {
            in.clock.seconds = double(step) / 10;
            world->advance(in);
            trace.push_back(world->poses().front());
        }
        return trace;
    };
    const auto blocked = run(Cue::Threat, true, 1);
    require(blocked[0].decision.blocked_by_los &&
            blocked[0].decision.reason == DecisionReason::Occluded, "wall occludes threat");
    for (const auto& p : blocked) {
        require(p.act != AnimalAct::Flee, "occluded threat cannot trigger escape");
    }
    const auto first = run(Cue::Threat, false, 1);
    const auto replay = run(Cue::Threat, false, 1);
    require(first[10].act == AnimalAct::Flee, "visible threat triggers flight");
    for (size_t i = 0; i < first.size(); ++i) {
        const auto& a = first[i];
        const auto& b = replay[i];
        require(a.act == b.act && a.at == b.at && a.decision.reason == b.decision.reason &&
                a.decision.stimulus == b.decision.stimulus &&
                a.decision.blocked_by_los == b.decision.blocked_by_los &&
                a.decision.memory_age_s == b.decision.memory_age_s, "deterministic decisions");
    }
    const auto sound = run(Cue::Sound, true, 1);
    require(sound[0].decision.reason == DecisionReason::Heard, "sound through wall");
    require(sound[2].act == AnimalAct::Alert &&
            sound[2].decision.reason == DecisionReason::Memory &&
            sound[2].decision.memory_age_s == 0.1f, "short memory");
    require(sound.back().decision.memory_age_s < 0, "memory expires");
    require(run(Cue::Sound, false, 0.1f)[0].decision.reason == DecisionReason::OutOfRange,
            "quiet sound out of range");
    require(run(Cue::Food, false, 1)[0].act == AnimalAct::Walk, "approach food");
}

} // namespace

int main() {
    testPerception();
    testKalan6Insects();
    testBirdPathsStayContinuous();
    testWalkersFollowGround();
    testKalan4Animals();
    std::cout << "PASS fauna_behaviors_world_test (" << g_checks << " checks)\n";
    return 0;
}
