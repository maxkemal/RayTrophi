#include "../RayTrophiStudio/source/src/Fauna/FaunaBehaviors.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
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

bool sameSample(const Fauna::Behaviors::SurfaceSample& a,
                const Fauna::Behaviors::SurfaceSample& b) {
    return a.position.x == b.position.x && a.position.y == b.position.y &&
           a.position.z == b.position.z && a.yaw == b.yaw &&
           a.speedMps == b.speedMps && a.active == b.active;
}

} // namespace

int main() {
    using namespace Fauna::Behaviors;
    const LiveWorld::EntityKey key{LiveWorld::sourceId("a6.test"), {0, 0}, 1};
    const uint64_t seed = 7;

    // 1. Ant trail + trunk climb: 30 FPS vs 120 FPS at t = 12.0 s bit-identical.
    {
        const std::vector<Vec3> trail{{0, 0, 0}, {2, 0, 0}, {2, 0, 2}};
        const TrunkTarget trunk{{2, 0, 2}, 0.25f, 4.0f};
        SurfaceSample s30, s120;
        double t30 = 0.0, t120 = 0.0;
        for (int i = 0; i < 360; ++i) t30 += 1.0 / 30.0;
        for (int i = 0; i < 1440; ++i) t120 += 1.0 / 120.0;
        require(evaluateAntTrail(key, seed, t30, trail, &trunk, s30), "ant 30fps");
        require(evaluateAntTrail(key, seed, t120, trail, &trunk, s120), "ant 120fps");
        require(sameSample(s30, s120), "ant 30 vs 120 FPS bit-identical");

        // Verify ant climbs trunk during cycle.
        bool climbed = false;
        for (int s = 0; s < 40; ++s) {
            SurfaceSample st;
            require(evaluateAntTrail(key, seed, double(s), trail, &trunk, st), "ant step");
            if (st.active && st.position.y > 0.2f) climbed = true;
        }
        require(climbed, "ant climbs trunk");

        // Sabotage: < 2 trail waypoints rejected.
        SurfaceSample bad;
        require(!evaluateAntTrail(key, seed, 1.0, std::span<const Vec3>(trail.data(), 1), &trunk, bad),
                "ant short trail rejected");
    }

    // 2. Spider ambush: patrol vs prey ambush + 30/120 identical.
    {
        const Vec3 home{0, 0, 0}, prey{0.5f, 0, 0.5f};
        SurfaceSample idleS, ambushS;
        require(evaluateSpiderAmbush(key, seed, 5.0, home, 2.0f, nullptr, idleS), "spider patrol");
        require(!idleS.active, "spider patrol not ambushing");
        require(evaluateSpiderAmbush(key, seed, 5.0, home, 2.0f, &prey, ambushS), "spider ambush");
        require(ambushS.active && ambushS.speedMps > idleS.speedMps, "spider lunges toward prey");
        // Sabotage: negative time rejected.
        require(!evaluateSpiderAmbush(key, seed, -1.0, home, 2.0f, nullptr, idleS), "spider neg time");
    }

    // 3. Squirrel climb: climbs tree trunk and speeds up when threatened.
    {
        const TrunkTarget trunk{{0, 0, 0}, 0.30f, 8.0f};
        SurfaceSample calm, scared;
        require(evaluateSquirrelClimb(key, seed, 3.0, trunk, false, calm), "squirrel calm");
        require(evaluateSquirrelClimb(key, seed, 3.0, trunk, true, scared), "squirrel scared");
        require(scared.speedMps > calm.speedMps && scared.position.y > 3.0f, "squirrel dashes up trunk");
    }

    std::cout << "PASS fauna_behaviors_a6_test (" << g_checks << " checks, 3 behaviors + 30/120Hz)\n";
    return 0;
}
