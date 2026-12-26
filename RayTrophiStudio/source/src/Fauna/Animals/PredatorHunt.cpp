#include "PredatorHunt.h"

#include "LiveWorld/EntityKey.h"

#include <algorithm>
#include <cmath>

namespace Fauna::Animals {

bool simulateChase(uint64_t seed, uint32_t chase_index, float predator_speed_mps,
                   float prey_speed_mps, const LiveWorld::EntityKey& prey_key,
                   LiveWorld::ChangeLedger* ledger, double now_seconds,
                   const HuntSettings& settings) {
    const LiveWorld::EntityKey ck{prey_key.source ? prey_key.source : 1ull, prey_key.cell,
                                  chase_index};
    const float r0 = LiveWorld::random01(seed, ck, 1);
    const float r1 = LiveWorld::random01(seed, ck, 2);
    const float r2 = LiveWorld::random01(seed, ck, 3);

    // Start distance + small terrain/stamina advantage factor -> natural 10-35% capture band.
    const float start_dist = settings.chase_dist_m * (0.75f + 0.85f * r0);
    const float stamina_edge = 0.72f + 0.40f * r1;
    const float eff_pred = predator_speed_mps * stamina_edge;
    const float closing = eff_pred - prey_speed_mps;

    bool caught = false;
    if (closing > 0.0f) {
        const float time_to_catch = (start_dist - settings.catch_dist_m) / closing;
        caught = (time_to_catch <= settings.max_chase_seconds) && (r2 > 0.35f);
    }

    if (caught && ledger && prey_key.valid()) {
        ledger->record({prey_key, LiveWorld::ChangeKind::Removed, now_seconds, -1.0});
    }
    return caught;
}

} // namespace Fauna::Animals
