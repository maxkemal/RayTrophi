#pragma once
#include "LiveWorld/WorldState.h"
#include "json.hpp"
#include <optional>

namespace LiveWorld {
// Local mean solar time (no time zone or DST), days 1..365. Sky authority
// supplies the visible hour when drive_sun is off. One elapsed clock only.
struct CalendarView {
    double hour, latitude;
    int day;
    bool drive;
    std::optional<double> sunrise, sunset;
    Vec3 sun;
};
CalendarView solarDay(int day,double hour,double latitude);
CalendarView calendarView();
double calendarDate(); // days since the start of day 1, not wrapped at the year
bool followSky(const Vec3* direction, double skyFraction);
bool setCalendar(const nlohmann::json& patch,std::string& error);
void saveCalendar(nlohmann::json& root);
bool loadCalendar(const nlohmann::json& root,std::string& error);

// After tickWorld, before either fauna feed. World::setSunDirection updates
// both angles and the LUT. Return true only when the renderer needs a refresh.
template<class Sky>
bool syncCalendar(double skyFraction,Sky* physicalSky) {
    auto& c=worldState().clock;
    Vec3 direction(0);
    if (physicalSky) {
        const auto& d = physicalSky->getNishitaParams().sun_direction;
        direction = Vec3(d.x, d.y, d.z);
    }
    if (followSky(physicalSky ? &direction : nullptr, skyFraction))
        c.day_fraction = static_cast<float>(skyFraction);
    auto v=calendarView();
    c.day_fraction=static_cast<float>(v.hour/24);
    c.year_fraction=static_cast<float>((v.day-1+v.hour/24)/365);
    if (!v.drive || !physicalSky) return false;
    const auto& d=physicalSky->getNishitaParams().sun_direction;
    const Vec3 delta=v.sun-Vec3(d.x,d.y,d.z);
    // 0.02 degrees, five seconds at rate 1: accumulating renderers need the sun to stand still.
    if (delta.length()<3.5e-4f) return false;
    physicalSky->setSunDirection(v.sun);
    return true;
}
} // namespace LiveWorld
