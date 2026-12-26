#include "Fauna/AnimalWorld.h"
#include "Fauna/Population.h"
#include "LiveWorld/Environment.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_checks = 0;

void require(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

std::string readText(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    require(f.is_open(), "open species json");
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

} // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "RayTrophiStudio/assets/fauna/animals";
    auto w = Fauna::makeAnimalWorld();
    std::string err;
    require(w->setSpecies(readText(dir + "/red_deer.json"), err), err.c_str());

    LiveWorld::FixedEnvironment env;
    env.values.ground_y = LiveWorld::Reading::of(0.0f);
    env.values.slope_deg = LiveWorld::Reading::of(0.0f);

    Fauna::AnimalSettings st;
    st.enabled = true;
    st.seed = 2026;
    st.density = 3.0f;
    st.region_m = 400.0f;
    st.light_m = 120.0f;
    st.full_m = 40.0f;
    st.max_light = 48;
    st.max_full = 8;
    w->configure(st);

    Fauna::AnimalInput in;
    in.environment = &env;
    in.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
    in.clock.day_fraction = 0.5f;
    in.clock.seconds = 0.0;
    in.clock.jumped = true;
    w->advance(in);

    // Place the viewer next to an existing animal so the near-ring preservation rule is exercised.
    std::vector<LiveWorld::EntityKey> all_keys;
    w->around(Vec3(0.0f, 0.0f, 0.0f), st.region_m * 2.0f, all_keys);
    require(!all_keys.empty(), "N3: at least one animal exists in region");
    Fauna::AnimalPose anchor_pose;
    Fauna::AnimalNeeds anchor_needs;
    require(w->inspect(all_keys.front(), anchor_pose, anchor_needs), "N3: inspect anchor animal");
    in.viewer.at = Vec3(anchor_pose.at.x + 15.0f, anchor_pose.at.y, anchor_pose.at.z);
    in.clock.seconds = 0.1;
    in.clock.jumped = false;
    w->advance(in);
    require(!w->poses().empty(), "N3: viewer near anchor animal produces active poses");

    // Track nearby animal positions across 30 daily density oscillations.
    // Staying animals MUST keep their exact key & position (no teleporting on density change).
    Fauna::Population::PopulationModel pop;
    const std::vector<Fauna::Population::SpeciesDef> psp = {
        {1, Fauna::Population::Role::Herbivore, 0.04f, 0.04f, 0.002f, 0.35f, 0.02f},
    };
    const std::vector<Fauna::Population::RegionInput> preg = {{0, 0, 1200.0f, true}};
    pop.reset(2026, psp, preg);

    int preserved_total = 0;
    for (int day = 1; day <= 30; ++day) {
        pop.stepDays(1, preg);
        const float factor = 1.0f + 0.3f * std::sin(static_cast<float>(day) * 0.4f);

        std::unordered_map<uint32_t, Vec3> before;
        for (const auto& p : w->poses()) {
            before[p.key.candidate] = p.at;
        }

        st.density = 3.0f * factor;
        w->configure(st);
        in.clock.seconds = 0.1 + static_cast<double>(day) * 0.1;
        in.clock.jumped = false;
        w->advance(in);

        // An animal in view never vanishes because the population changed.
        for (const auto& old : before) {
            bool present = false;
            for (const auto& p : w->poses()) present |= p.key.candidate == old.first;
            require(present, "N3: nearby animal stays when density changes");
        }
        for (const auto& p : w->poses()) {
            const auto it = before.find(p.key.candidate);
            if (it != before.end()) {
                const float jump = (p.at - it->second).length();
                require(jump < 1.5f, "N3: surviving nearby animal does not teleport on density change");
                ++preserved_total;
            }
        }
    }

    // Verify snapshot/restore on both AnimalWorld and PopulationModel.
    const auto asnap = w->snapshot();
    const auto psnap = pop.saveState();
    auto w2 = Fauna::makeAnimalWorld();
    require(w2->setSpecies(readText(dir + "/red_deer.json"), err), err.c_str());
    require(w2->restore(asnap), "N3: AnimalWorld restore");
    require(w2->poses().size() == w->poses().size(), "N3: restored pose count matches");

    Fauna::Population::PopulationModel pop2;
    require(pop2.loadState(psnap), "N3: PopulationModel loadState");
    require(std::fabs(pop2.state(0, 0).count - pop.state(0, 0).count) < 1e-6f,
            "N3: restored population count matches");

    require(preserved_total > 0, "N3: preserved_near_checks must be > 0");
    std::cout << "  INFO N3 preserved_near_checks=" << preserved_total
              << " pop_count=" << pop.state(0, 0).count
              << " target=" << pop.state(0, 0).target << "\n";
    std::cout << "PASS N3 30-day population & persistence (" << g_checks << " checks)\n";
    return 0;
}
