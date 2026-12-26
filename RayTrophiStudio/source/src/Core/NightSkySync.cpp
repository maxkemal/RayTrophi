#include "NightSkySync.h"
#include "../LiveWorld/Calendar.h"
#include "World.h"
#include <algorithm>

namespace AppRuntime {

void publishNightSky(const World& world) {
    atmosphere::NightInputs in;
    in.settings = world.getNight();
    in.latitude = LiveWorld::calendarView().latitude;
    in.date_days = LiveWorld::calendarDate();
    atmosphere::publishNight(in);
}

atmosphere::NightState currentNight(const World& world) {
    if (world.getMode() != WORLD_MODE_NISHITA) return {};
    publishNightSky(world);
    const auto& s = world.getNishitaParams().sun_direction;
    return atmosphere::evaluateNight(atmosphere::publishedNight(), Vec3(s.x, s.y, s.z));
}

bool syncNightSky(World& world) {
    if (world.getNight().moon_epoch_days < 0.0) {
        // A project without a night block: its moon starts now.
        auto night = world.getNight();
        night.moon_epoch_days = LiveWorld::calendarDate();
        world.setNight(night);
    }
    const auto now = currentNight(world);
    if (!(now.night > 0.0f)) return false; // the day draws none of it
    static atmosphere::NightState drawn;
    const float moved = (std::max)({(now.moon - drawn.moon).length(), (now.equinox - drawn.equinox).length(),
                                    (now.pole - drawn.pole).length()});
    if (moved < 1.7e-3f) return false; // 0.1 degrees
    drawn = now;
    return true;
}

} // namespace AppRuntime
