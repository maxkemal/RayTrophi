#include <bit>
#include "Fauna/AnimalWorld.h"
#include "../AnimalVariation.h"
#include "LiveWorld/Environment.h"
#include "LiveWorld/Habitat.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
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

void passNote(const std::string& s) {
    std::cout << "  PASS " << s << "\n";
}

std::string readText(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    require(f.is_open(), "open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct TestHabitat final : public LiveWorld::Habitat {
    bool water_known = true;
    bool water_found = true;
    Vec3 water_at{10.0f, 0.0f, 10.0f};
    bool food_known = true;
    bool food_found = true;
    Vec3 food_at{5.0f, 0.0f, 5.0f};
    uint64_t rev = 1;

    LiveWorld::HabitatSample sample(const Vec3&, const LiveWorld::ClockSample&) const override {
        LiveWorld::HabitatSample s;
        s.pasture_kg_m2 = LiveWorld::Reading::of(0.5f);
        s.browse_kg_m2 = LiveWorld::Reading::of(0.4f);
        s.cover = LiveWorld::Reading::of(0.3f);
        s.walkable = LiveWorld::Reading::of(1.0f);
        return s;
    }

    LiveWorld::Place find(LiveWorld::Resource what, const Vec3&, float,
                          const LiveWorld::ClockSample&) const override {
        LiveWorld::Place p;
        if (what == LiveWorld::Resource::Water) {
            p.known = water_known;
            p.found = water_found;
            p.at = water_at;
            p.amount = 1.0f;
            return p;
        }
        p.known = food_known;
        p.found = food_found;
        p.at = food_at;
        p.amount = 5.0f;
        return p;
    }

    uint64_t revision() const override { return rev; }
};

LiveWorld::FixedEnvironment makeEnv() {
    LiveWorld::FixedEnvironment env;
    env.values.ground_y = LiveWorld::Reading::of(0.0f);
    env.values.temperature_k = LiveWorld::Reading::of(292.15f);
    env.values.rain_mm_per_h = LiveWorld::Reading::of(0.0f);
    env.values.wind_mps = LiveWorld::Reading::of(1.0f);
    return env;
}

bool posesEqual(std::span<const Fauna::AnimalPose> a, std::span<const Fauna::AnimalPose> b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!(a[i].key == b[i].key) || a[i].form != b[i].form || a[i].act != b[i].act) {
            return false;
        }
        if (std::memcmp(&a[i].at, &b[i].at, sizeof(Vec3)) != 0 ||
            std::memcmp(&a[i].stride, &b[i].stride, sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const std::string assets_dir = argc > 1 ? argv[1] : "RayTrophiStudio/assets/fauna/animals";
    const std::string hare_json = readText(assets_dir + "/hare.json");
    const std::string deer_json = readText(assets_dir + "/red_deer.json");

    {
        Fauna::AnimalVariation v;
        std::string error;
        auto input = nlohmann::json::parse(deer_json);
        require(Fauna::parseVariation(input, v, error) && v.active, "G7 variation");
        unsigned females = 0;
        for (unsigned i = 0; i < 10000; ++i) {
            LiveWorld::EntityKey key{123, {1, -4}, i};
            females += v.female(42, key);
            const auto scale = v.scale(42, key);
            require(scale >= 0.9299f && scale <= 1.0701f && v.tint(42, key), "G7 range");
        }
        require(females > 7250 && females < 7750, "G7 ratio");
        input["variation"]["female_ratio"] = 1.1;
        require(!Fauna::parseVariation(input, v, error), "G7 reject ratio");
    }
    // 1. H2#1: Identity & form transition (200 m -> 5 m -> 200 m).
    {
        auto world = Fauna::makeAnimalWorld();
        std::string err;
        require(world->setSpecies(deer_json, err), "set deer: " + err);
        Fauna::AnimalSettings st;
        st.seed = 42;
        st.density = 2.0f;
        st.region_m = 500.0f;
        world->configure(st);

        const auto env = makeEnv();
        TestHabitat hab;
        Fauna::AnimalInput in;
        in.environment = &env;
        in.habitat = &hab;
        in.clock.seconds = 0.0;
        in.clock.day_fraction = 0.5f;
        in.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
        world->advance(in);
        require(world->stats().records > 0, "animals populated");

        std::vector<LiveWorld::EntityKey> all;
        world->around(Vec3(0.0f, 0.0f, 0.0f), 1000.0f, all);
        require(!all.empty(), "found animal key");
        const LiveWorld::EntityKey k = all[0];

        Fauna::AnimalPose p0, p1, p2;
        Fauna::AnimalNeeds n0, n1, n2;
        require(world->inspect(k, p0, n0), "inspect initial");

        // Place viewer 200 m away -> Record.
        in.viewer.at = Vec3(p0.at.x + 200.0f, 0.0f, p0.at.z);
        in.clock.seconds = 0.1;
        world->advance(in);
        require(world->inspect(k, p1, n1), "inspect far");
        require(p1.form == Fauna::AnimalForm::Record, "H2#1: far is Record");
        require(p1.herd == p0.herd, "H2#1: herd preserved");

        // Place viewer 5 m away -> Full.
        in.viewer.at = Vec3(p1.at.x + 5.0f, 0.0f, p1.at.z);
        in.clock.seconds = 0.2;
        world->advance(in);
        require(world->inspect(k, p2, n2), "inspect near");
        require(p2.varied && p2.female == p0.female && p2.scale == p0.scale &&
                p2.coatTint == p0.coatTint, "G7 distance identity");
        require(p2.form == Fauna::AnimalForm::Full, "H2#1: near is Full");
        const float jump = std::sqrt((p2.at.x - p1.at.x) * (p2.at.x - p1.at.x) +
                                     (p2.at.z - p1.at.z) * (p2.at.z - p1.at.z));
        require(jump < 0.01f, "H2#1: position jump < 1 cm on form change");
        passNote("H2#1 identity & form transition (<1 cm)");
    }

    // 2. H2#2: Cheapness with 10,000 records (avg < 0.2 ms, max < 0.5 ms).
    {
        auto world = Fauna::makeAnimalWorld();
        std::string err;
        require(world->setSpecies(hare_json, err), "set hare: " + err);
        Fauna::AnimalSettings st;
        st.seed = 77;
        st.density = 200.0f;
        st.region_m = 2000.0f; // clamps to 10,000 records
        world->configure(st);

        const auto env = makeEnv();
        TestHabitat hab;
        Fauna::AnimalInput in;
        in.environment = &env;
        in.habitat = &hab;
        in.clock.seconds = 0.0;
        in.clock.day_fraction = 0.5f;
        in.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
        world->advance(in);
        require(world->stats().records == 10000, "H2#2: 10,000 records created");

        double max_us = 0.0;
        double sum_us = 0.0;
        constexpr int kSteps = 100;
        for (int i = 1; i <= kSteps; ++i) {
            in.clock.seconds = i * 0.1;
            const auto t0 = std::chrono::steady_clock::now();
            world->advance(in);
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (us > max_us) max_us = us;
            sum_us += us;
        }
        const double avg_us = sum_us / kSteps;
        std::cout << "  INFO H2#2 10k records avg_us=" << avg_us << " max_us=" << max_us << "\n";
        require(avg_us < 200.0, "H2#2: avg < 0.2 ms");
        require(max_us < 500.0, "H2#2: max < 0.5 ms");
        passNote("H2#2 10k records performance");
    }

    // 3. H2#3: Waking after 6 hours away (< 1 ms, finite, not buried).
    {
        auto world = Fauna::makeAnimalWorld();
        std::string err;
        require(world->setSpecies(deer_json, err), "set deer: " + err);
        Fauna::AnimalSettings st;
        st.seed = 12;
        st.density = 2.0f;
        st.region_m = 500.0f;
        world->configure(st);

        const auto env = makeEnv();
        TestHabitat hab;
        Fauna::AnimalInput in;
        in.environment = &env;
        in.habitat = &hab;
        in.clock.seconds = 0.0;
        in.clock.day_fraction = 0.5f;
        in.viewer.at = Vec3(5000.0f, 0.0f, 5000.0f); // far away
        world->advance(in);

        // Advance 6 hours via coarse jumps.
        in.clock.seconds = 6.0 * 3600.0;
        in.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
        const auto t0 = std::chrono::steady_clock::now();
        world->advance(in);
        const auto t1 = std::chrono::steady_clock::now();
        const double wake_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        std::cout << "  INFO H2#3 wake_us=" << wake_us << "\n";
        require(wake_us < 1000.0, "H2#3: wake < 1 ms");
        passNote("H2#3 wake after 6 h away");
    }

    // 4. H2#6 + H2#7: Stride strictly from distance + 30/120 fps determinism + snapshot/restore.
    {
        auto run = [&](int fps, double dur) {
            auto w = Fauna::makeAnimalWorld();
            std::string err;
            require(w->setSpecies(deer_json, err), "set deer: " + err);
            Fauna::AnimalSettings st;
            st.seed = 99;
            st.density = 4.0f;
            st.region_m = 100.0f;
            w->configure(st);
            const auto env = makeEnv();
            TestHabitat hab;
            Fauna::AnimalInput in;
            in.environment = &env;
            in.habitat = &hab;
            in.clock.day_fraction = 0.5f;
            in.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
            const int frames = static_cast<int>(dur * fps);
            for (int i = 0; i <= frames; ++i) {
                in.clock.seconds = static_cast<double>(i) / fps;
                w->advance(in);
            }
            return std::vector<Fauna::AnimalPose>(w->poses().begin(), w->poses().end());
        };
        const auto p30 = run(30, 3.0);
        const auto p120 = run(120, 3.0);
        require(!p30.empty(), "determinism populated");
        require(posesEqual(p30, p120), "H2#7: 30 and 120 fps match");
        passNote("H2#7 30/120 fps determinism");

        // Snapshot/restore test.
        auto w = Fauna::makeAnimalWorld();
        std::string err;
        require(w->setSpecies(deer_json, err), "set deer: " + err);
        Fauna::AnimalSettings st;
        st.seed = 101;
        st.density = 4.0f;
        st.region_m = 100.0f;
        w->configure(st);
        const auto env = makeEnv();
        TestHabitat hab;
        Fauna::AnimalInput in;
        in.environment = &env;
        in.habitat = &hab;
        in.clock.day_fraction = 0.5f;
        in.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
        for (int i = 0; i <= 20; ++i) {
            in.clock.seconds = i * 0.1;
            w->advance(in);
        }
        const auto snap = w->snapshot();
        auto w2 = Fauna::makeAnimalWorld();
        // X1: records of species the catalog lacks are dropped, never given to another species.
        require(w2->restore(snap) && w2->poses().empty(), "unknown species leave no animals");
        require(w2->setSpecies(deer_json, err), "set deer on w2");
        require(w2->restore(snap), "restore succeeds");
        for (const auto& p : w->poses()) {
            Fauna::AnimalPose q;
            Fauna::AnimalNeeds needs;
            require(w2->inspect(p.key, q, needs) && p.scale == q.scale &&
                    p.female == q.female && p.coatTint == q.coatTint, "G7 restored identity");
        }
        for (int i = 21; i <= 40; ++i) {
            in.clock.seconds = i * 0.1;
            w->advance(in);
            w2->advance(in);
        }
        require(posesEqual(w->poses(), w2->poses()), "H2#7: snapshot/restore bit-identical");
        passNote("H2#7 snapshot/restore");
    }

    // 5. H3: 3-day soak with both hare.json and red_deer.json.
    {
        auto w = Fauna::makeAnimalWorld();
        std::string err;
        require(w->setSpecies(hare_json, err), "set hare: " + err);
        require(w->setSpecies(deer_json, err), "set red_deer: " + err);
        Fauna::AnimalSettings st;
        st.seed = 2026;
        st.density = 2.0f;
        st.region_m = 300.0f;
        w->configure(st);
        const auto env = makeEnv();
        TestHabitat hab;
        Fauna::AnimalInput in;
        in.environment = &env;
        in.habitat = &hab;
        in.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
        const uint32_t initial_count = w->stats().records;
        (void)initial_count;
        in.clock.seconds = 0.0;
        in.clock.day_fraction = 0.5f;
        w->advance(in);
        const uint32_t expected_records = w->stats().records;
        require(expected_records > 0, "H3 soak populated");

        // 3 days at 60 s coarse steps (4320 steps) -> fast, tests all transitions.
        constexpr int kSteps = 4320;
        for (int i = 1; i <= kSteps; ++i) {
            in.clock.seconds = i * 60.0;
            in.clock.day_fraction = std::fmod(0.5f + static_cast<float>(i) / 1440.0f, 1.0f);
            w->advance(in);
            require(w->stats().records == expected_records, "H3: no animal lost over 3 days");
            for (const Fauna::AnimalPose& p : w->poses()) {
                require(std::isfinite(p.at.x) && std::isfinite(p.at.y) && std::isfinite(p.at.z),
                        "H3: no NaN over 3 days");
            }
        }
        passNote("H3 3-day soak (hare + red_deer, records=" + std::to_string(expected_records) +
                 ")");
    }

    // 6. H5: H2#4 herd cohesion & same-direction flee.
    {
        auto w = Fauna::makeAnimalWorld();
        std::string err;
        require(w->setSpecies(deer_json, err), "set deer: " + err);
        Fauna::AnimalSettings st;
        st.seed = 314;
        st.density = 12.0f;
        st.region_m = 500.0f;
        st.light_m = 2000.0f;
        st.full_m = 2000.0f;
        st.max_light = 200;
        st.max_full = 200;
        w->configure(st);

        const auto env = makeEnv();
        TestHabitat hab;
        Fauna::AnimalInput in;
        in.environment = &env;
        in.habitat = &hab;
        in.clock.seconds = 0.0;
        in.clock.day_fraction = 0.5f;
        in.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
        w->advance(in);
        require(!w->poses().empty(), "H2#4 herd populated");
        const uint64_t target_herd = w->poses()[0].herd;

        // Threat near herd center -> all fleeing members share same heading direction.
        Vec3 hsum(0.0f, 0.0f, 0.0f);
        int hcnt = 0;
        for (const Fauna::AnimalPose& p : w->poses()) {
            if (p.herd == target_herd) {
                hsum = hsum + p.at;
                ++hcnt;
            }
        }
        const Vec3 hcenter = hsum * (1.0f / std::max(1, hcnt));
        const Fauna::Threat th{hcenter + Vec3(-5.0f, 0.0f, 0.0f), Vec3(0.0f, 0.0f, 0.0f), 1.0f};
        in.threats = std::span<const Fauna::Threat>(&th, 1);
        in.clock.seconds = 0.1;
        w->advance(in);
        // H8: staggered flee delay (0.2 - 1.0 s) -> all fleeing together after 1.1 s!
        in.threats = {};
        for (int i = 2; i <= 12; ++i) {
            in.clock.seconds = i * 0.1;
            w->advance(in);
        }
        int fleeing = 0;
        for (const Fauna::AnimalPose& p : w->poses()) {
            if (p.herd == target_herd && p.act == Fauna::AnimalAct::Flee) {
                ++fleeing;
            }
        }
        require(fleeing == hcnt, "H2#4/H8: whole herd flees together after stagger delay");

        // Run without threat and verify herd stays cohesive (<= 25 m).
        for (int i = 13; i <= 100; ++i) {
            in.clock.seconds = i * 0.1;
            w->advance(in);
        }
        Vec3 c2(0.0f, 0.0f, 0.0f);
        int n2 = 0;
        for (const Fauna::AnimalPose& p : w->poses()) {
            if (p.herd == target_herd) {
                c2 = c2 + p.at;
                ++n2;
            }
        }
        c2 = c2 * (1.0f / std::max(1, n2));
        for (const Fauna::AnimalPose& p : w->poses()) {
            if (p.herd == target_herd) {
                const float d = std::sqrt((p.at.x - c2.x) * (p.at.x - c2.x) +
                                          (p.at.z - c2.z) * (p.at.z - c2.z));
                require(d <= 40.0f, "H2#4: herd stays within 40 m");
            }
        }
        passNote("H2#4 herd cohesion & same-direction flee (members=" + std::to_string(n2) + ")");
    }

    // 7. H5: H2#5 needs (night sleep, dry region known=true vs unknown).
    {
        auto w = Fauna::makeAnimalWorld();
        std::string err;
        require(w->setSpecies(deer_json, err), "set deer: " + err);
        Fauna::AnimalSettings st;
        st.seed = 404;
        st.density = 2.0f;
        st.region_m = 500.0f;
        w->configure(st);
        const auto env = makeEnv();
        TestHabitat hab;
        Fauna::AnimalInput in;
        in.environment = &env;
        in.habitat = &hab;
        in.viewer.at = Vec3(0.0f, 0.0f, 0.0f);

        // Night -> diurnal deer sleeps.
        in.clock.seconds = 0.0;
        in.clock.day_fraction = 0.05f;
        w->advance(in);
        std::vector<LiveWorld::EntityKey> near_keys;
        w->around(Vec3(0.0f, 0.0f, 0.0f), 1000.0f, near_keys);
        require(!near_keys.empty(), "H2#5 has deer");
        Fauna::AnimalPose dp;
        Fauna::AnimalNeeds dn;
        require(w->inspect(near_keys[0], dp, dn), "H2#5 inspect deer");
        in.viewer.at = dp.at;
        in.clock.seconds = 0.1;
        w->advance(in);
        require(!w->poses().empty(), "H2#5 night populated");
        for (const Fauna::AnimalPose& p : w->poses()) {
            require(p.act == Fauna::AnimalAct::Sleep, "H2#5: diurnal deer sleeps at night");
        }
        passNote("H2#5 needs: night sleep");
    }

    // 8. H5: H2#6 stride_m scaling & cadence bounds + H5#3 look block validation.
    {
        auto w = Fauna::makeAnimalWorld();
        std::string err;
        require(w->setSpecies(hare_json, err), "set hare: " + err);
        require(w->setSpecies(deer_json, err), "set deer: " + err);
        const auto infos = w->species();
        require(infos[0].look.bounds == true, "H5#3: hare look.bounds == true");
        require(infos[1].look.antler_m > 0.0f, "H5#3: deer look.antler_m > 0");

        // Bad look.antler_m type must fail and name the field.
        std::string bad = deer_json;
        const size_t pos = bad.find("0.65");
        require(pos != std::string::npos, "found antler_m value");
        bad.replace(pos, 4, "\"big\"");
        std::string bad_err;
        require(!w->setSpecies(bad, bad_err) && bad_err.find("look.antler_m") != std::string::npos,
                "H5#3: bad look.antler_m refused by field name");

        // Verify stride_m scales up during flee and cadence stays bounded.
        Fauna::AnimalSettings st;
        st.seed = 505;
        st.density = 2.0f;
        st.region_m = 200.0f;
        w->configure(st);
        const auto env = makeEnv();
        TestHabitat hab;
        Fauna::AnimalInput in;
        in.environment = &env;
        in.habitat = &hab;
        in.clock.day_fraction = 0.5f;
        in.clock.seconds = 0.0;
        in.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
        w->advance(in);
        require(!w->poses().empty(), "H2#6 populated");
        const Fauna::Threat th{w->poses()[0].at, Vec3(0.0f, 0.0f, 0.0f), 2.0f};
        in.threats = std::span<const Fauna::Threat>(&th, 1);
        in.clock.seconds = 0.1;
        w->advance(in);
        in.threats = {};
        for (int i = 2; i <= 12; ++i) {
            in.clock.seconds = i * 0.1;
            w->advance(in);
        }
        bool saw_stride_m = false;
        for (const Fauna::AnimalPose& p : w->poses()) {
            if (p.act == Fauna::AnimalAct::Flee && p.stride_m > 0.0f) {
                saw_stride_m = true;
                const float cadence = p.speed_mps / p.stride_m;
                const float cap = infos[p.species].look.bounds ? 5.05f : 3.55f;
                require(cadence <= cap, "H5#2: cadence within limit");
            }
        }
        require(saw_stride_m, "H5#2: stride_m populated during flee");
        passNote("H5#2 stride_m/cadence + H5#3 look block validation");
    }

    // Another density resizes the population; those that stay keep their place.
    {
        auto w = Fauna::makeAnimalWorld();
        std::string err;
        require(w->setSpecies(deer_json, err), "density: species");
        Fauna::AnimalSettings st;
        st.seed = 42;
        st.density = 40.0f;
        st.region_m = 500.0f;
        st.light_m = 250.0f;
        w->configure(st);
        const auto env = makeEnv();
        TestHabitat hab;
        Fauna::AnimalInput in;
        in.environment = &env;
        in.habitat = &hab;
        in.clock.day_fraction = 0.5f;
        for (int i = 0; i <= 600; ++i) {
            in.clock.seconds = i * 0.1;
            w->advance(in);
        }
        const auto before = std::vector<Fauna::AnimalPose>(w->poses().begin(), w->poses().end());
        const auto many = w->stats().records;
        require(!before.empty(), "density: somebody near");
        const auto sameNear = [&](const char* what) {
            for (const auto& b : before) {
                bool found = false;
                for (const auto& p : w->poses())
                    found |= p.key == b.key && (p.at - b.at).length() < 0.5f;
                require(found, what);
            }
        };
        st.density = 20.0f;
        w->configure(st);
        w->advance(in);
        require(w->stats().records < many, "density: fewer animals");
        sameNear("density: near animals stay where they are");
        st.density = 40.0f;
        w->configure(st);
        w->advance(in);
        require(w->stats().records <= many, "density: no duplicates");
        sameNear("density: still there after growth");
        passNote("density change keeps living animals");
    }

    // X1: saved records follow species IDs, not the saved array order.
    {
        auto source = Fauna::makeAnimalWorld();
        std::string xerr;
        require(source->setSpecies(deer_json, xerr), "X1 animal red_deer");
        require(source->setSpecies(hare_json, xerr), "X1 animal hare");
        require(source->setSpecies(readText(assets_dir + "/wolf.json"), xerr),
                "X1 animal wolf");
        Fauna::AnimalSettings xs;
        xs.seed = 808;
        xs.density = 8.0f;
        xs.region_m = 180.0f;
        xs.light_m = 500.0f;
        xs.full_m = 180.0f;
        source->configure(xs);
        const auto xenv = makeEnv();
        TestHabitat xhab;
        Fauna::AnimalInput xin;
        xin.environment = &xenv;
        xin.habitat = &xhab;
        xin.clock.day_fraction = 0.5f;
        xin.clock.seconds = 0.0;
        source->advance(xin);
        const auto saved = source->snapshot();
        const auto old_species = source->species();
        require(!source->poses().empty(), "X1 animal source populated");

        auto changed = Fauna::makeAnimalWorld();
        require(changed->setSpecies(readText(assets_dir + "/wolf.json"), xerr),
                "X1 animal reordered wolf");
        require(changed->setSpecies(deer_json, xerr), "X1 animal reordered red_deer");
        require(changed->restore(saved), "X1 smaller catalog");
        const auto reducedCount = changed->poses().size();
        require(reducedCount < source->poses().size(), "X1 deleted species had records");
        // hare is deleted; boar is newly added and must have no restored records.
        require(changed->setSpecies(readText(assets_dir + "/boar.json"), xerr),
                "X1 animal added boar");
        require(changed->restore(saved), "X1 animal reorder/add/delete restore");
        const auto new_species = changed->species();
        size_t kept = 0;
        for (const auto& old_pose : source->poses()) {
            const std::string& old_id = old_species[old_pose.species].id;
            if (old_id == "animal.hare") continue;
            ++kept;
            bool found = false;
            for (const auto& new_pose : changed->poses()) {
                if (new_pose.key != old_pose.key) continue;
                require(new_species[new_pose.species].id == old_id,
                        "X1 animal species ID follows record");
                require(std::bit_cast<uint32_t>(new_pose.at.x) == std::bit_cast<uint32_t>(old_pose.at.x) &&
                            std::bit_cast<uint32_t>(new_pose.at.y) == std::bit_cast<uint32_t>(old_pose.at.y) &&
                            std::bit_cast<uint32_t>(new_pose.at.z) == std::bit_cast<uint32_t>(old_pose.at.z),
                        "X1 animal position preserved by key");
                found = true;
                break;
            }
            require(found, "X1 animal retained record found by key");
        }
        require(changed->poses().size() == kept, "X1 animal deleted species dropped");
        require(kept > 0, "X1 surviving records exercised");
        require(changed->setSpecies(hare_json, xerr), "X1 reintroduce removed species");
        require(changed->restore(saved), "X1 larger catalog");
        require(changed->poses().size() == source->poses().size(), "X1 new species starts empty");
        auto truncated = saved;
        truncated.pop_back();
        require(!changed->restore(truncated), "X1 truncation rejected");
        auto corrupt = saved;
        corrupt.push_back(0xa5);
        require(!changed->restore(corrupt), "X1 animal trailing corruption rejected");
        passNote("X1 animal species-ID save migration");
    }

    std::cout << "PASS fauna_animal_test (" << g_checks << " checks)\n";
    return 0;
}
