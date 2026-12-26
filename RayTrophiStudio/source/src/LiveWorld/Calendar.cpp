#include "Calendar.h"
#include "Regrowth.h"
#include <cmath>
#include <limits>
#include <numbers>

namespace LiveWorld {
namespace {
using Json=nlohmann::json;
constexpr double rad=std::numbers::pi/180;
struct Settings {
    double origin=182.5, latitude=39;
    bool drive=false;
    bool manual_hour = false;
    std::optional<Vec3> releasedSun;
    std::optional<double> releasedFraction;
} settings;
double wrap(double x,double period) { return x-period*std::floor(x/period); }

// NOAA GML, General Solar Position Calculations, 365-day convention.
// https://gml.noaa.gov/grad/solcalc/solareqns.PDF
struct SolarTerms { double declination, correction; };
SolarTerms terms(int day,double hour) {
    const double g=360*rad/365*(day-1+(hour-12)/24);
    return {.006918-.399912*std::cos(g)+.070257*std::sin(g)-.006758*std::cos(2*g)
            +.000907*std::sin(2*g)-.002697*std::cos(3*g)+.00148*std::sin(3*g),
            229.18*(.000075+.001868*std::cos(g)-.032077*std::sin(g)
                     -.014615*std::cos(2*g)-.040849*std::sin(2*g))};
}
}

CalendarView solarDay(int day,double hour,double latitude) {
    double lat=latitude*rad;
    auto event=[&](double sign)->std::optional<double>{
        double at=12;
        for (int i=0;i<3;++i) {
            auto [d,minutes]=terms(day,at);
            double cosine=(std::sin(-.833*rad)-std::sin(lat)*std::sin(d))/(std::cos(lat)*std::cos(d));
            if (cosine>1 || cosine< -1) return {};
            at=12-minutes/60+sign*std::acos(cosine)/(15*rad);
        }
        return wrap(at,24);
    };
    auto [d,minutes]=terms(day,hour);
    double h=(hour-12+minutes/60)*15*rad;
    double east=-std::cos(d)*std::sin(h);
    double up=std::sin(lat)*std::sin(d)+std::cos(lat)*std::cos(d)*std::cos(h);
    double north=std::cos(lat)*std::sin(d)-std::sin(lat)*std::cos(d)*std::cos(h);
    return {hour,latitude,day,true,event(-1),event(1),Vec3(float(east),float(up),float(north))};
}

double calendarDate() { return settings.origin + worldState().clock.seconds / 86400; }

CalendarView calendarView() {
    const auto& c=worldState().clock;
    double date=wrap(settings.origin+c.seconds/86400,365);
    double hour=settings.drive ? wrap(date,1)*24 : wrap(c.day_fraction,1)*24;
    auto v=solarDay(int(date)+1,hour,settings.latitude);
    v.drive=settings.drive;
    return v;
}

bool followSky(const Vec3* direction, double skyFraction) {
    if (settings.drive) return false;
    if (!settings.manual_hour) return true;
    // A projected altitude is ambiguous. Compare the light to itself, never to the clock.
    if (direction) {
        if (!settings.releasedSun) settings.releasedSun = *direction;
        if ((*direction - *settings.releasedSun).length() < 1e-5f) return false;
    } else {
        if (!settings.releasedFraction) settings.releasedFraction = skyFraction;
        if (std::abs(*settings.releasedFraction - skyFraction) < 1e-6) return false;
    }
    settings.manual_hour = false;
    return true;
}

bool setCalendar(const Json& p,std::string& error) {
    auto bad=[&](std::string key){error=key+": invalid calendar field";return false;};
    if (!p.is_object()) return bad("world.time");
    auto& c=worldState().clock;
    auto next=settings;
    bool growth = plantGrowth().enabled;
    auto current=calendarView();
    double hour=current.hour, rate=c.rate;
    int day=current.day;
    for (const auto& [k,v]:p.items()) {
        if (k == "regrowth" && v.is_boolean()) {
            growth = v.get<bool>();
            continue;
        }
        if (k=="drive_sun") {
            if (!v.is_boolean()) return bad(k);
            next.drive=v.get<bool>();
            continue;
        }
        if (!v.is_number() || !std::isfinite(v.get<double>())) return bad(k);
        double n=v.get<double>();
        if (k=="hour" && n>=0 && n<24) hour=n;
        else if (k=="day_of_year" && v.is_number_integer() && n>=1 && n<=365) day=int(n);
        else if (k=="latitude" && std::abs(n)<=90) next.latitude=n;
        else if (k=="rate" && n>=0 && n<=(std::numeric_limits<float>::max)()) rate=n;
        else return bad(k);
    }
    if (!next.drive && p.contains("hour")) return bad("hour requires drive_sun");
    bool jump=day!=current.day || next.drive!=settings.drive || std::abs(hour-current.hour)>1e-9;
    if (jump) next.origin=wrap(day-1+hour/24-c.seconds/86400,365);
    if (settings.drive && !next.drive) {
        next.manual_hour = true;
        next.releasedSun.reset();
        next.releasedFraction.reset();
        c.day_fraction = static_cast<float>(hour / 24);
    }
    if (next.drive) next.manual_hour = false;
    settings=next;
    plantGrowth().enabled = growth;
    c.rate=float(rate);
    if (jump) jumpWorldTo(c.seconds);
    return true;
}

void saveCalendar(Json& root) {
    root["calendar"]={{"regrowth",plantGrowth().enabled},{"origin_days",settings.origin},{"latitude",settings.latitude},{"drive_sun",settings.drive}};
    if (settings.manual_hour) root["calendar"]["released_hour"] = calendarView().hour;
}

bool loadCalendar(const Json& root,std::string& error) {
    if (!root.is_object()) { error="calendar: expected project object"; return false; }
    Settings next;
    double retained = -1;
    bool growth = false;
    if (root.contains("calendar")) {
        const auto& data=root["calendar"];
        if (!data.is_object()) { error="calendar: expected object"; return false; }
        for (const auto& [k,v]:data.items()) {
            if (k == "released_hour" && v.is_number() && v >= 0 && v < 24)
                retained = v.get<double>();
            else if (k == "regrowth" && v.is_boolean()) growth = v.get<bool>();
            else if (k=="drive_sun" && v.is_boolean()) next.drive=v.get<bool>();
            else if (k=="latitude" && v.is_number() && std::abs(v.get<double>())<=90) next.latitude=v.get<double>();
            else if (k=="origin_days" && v.is_number() && v.get<double>()>=0 && v.get<double>()<365)
                next.origin=v.get<double>();
            else { error="calendar."+k+": invalid value"; return false; }
        }
    }
    if (retained >= 0 && !next.drive) {
        next.manual_hour = true;
        worldState().clock.day_fraction = float(retained / 24);
    }
    settings=next;
    plantGrowth().enabled = growth;
    return true; // decodeLedger already scheduled the load jump.
}
} // namespace LiveWorld
