// Offline checks of Atmosphere/NightSky. The expected positions come from
// textbook spherical astronomy (ecliptic -> equatorial -> horizontal) written
// here on its own; the core gets only the sun direction.
#include "Atmosphere/NightSky.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace atmosphere;

namespace {
int failures = 0;
constexpr double PI = 3.14159265358979323846;
constexpr double DEG = PI / 180;
constexpr double EPS = 23.44 * DEG;
constexpr double TAU = 2 * PI;

void check(bool ok, const char* what, double got = 0, double want = 0) {
    if (!ok) ++failures;
    std::printf("%s %s (got %.6g, want %.6g)\n", ok ? "PASS" : "FAIL", what, got, want);
}
struct Equatorial {
    double ra, dec;
};
Equatorial fromEcliptic(double lon, double lat) {
    const double x = std::cos(lat) * std::cos(lon), y = std::cos(lat) * std::sin(lon), z = std::sin(lat);
    return {std::atan2(y * std::cos(EPS) - z * std::sin(EPS), x), std::asin(y * std::sin(EPS) + z * std::cos(EPS))};
}
// Altitude and azimuth (from north through east) by the standard formulas.
Vec3 horizontal(Equatorial q, double sidereal, double lat) {
    const double h = sidereal - q.ra;
    const double sinAlt = std::sin(lat) * std::sin(q.dec) + std::cos(lat) * std::cos(q.dec) * std::cos(h);
    const double alt = std::asin(std::clamp(sinAlt, -1.0, 1.0));
    const double az = std::atan2(-std::cos(q.dec) * std::sin(h),
                                 std::sin(q.dec) * std::cos(lat) - std::cos(q.dec) * std::cos(h) * std::sin(lat));
    return Vec3(float(std::cos(alt) * std::sin(az)), float(sinAlt), float(std::cos(alt) * std::cos(az)));
}
double lonOf(double date) { return std::fmod(date - 79 + 730, 365.0) / 365 * TAU; }
double siderealOf(double date) {
    const double hour = date - std::floor(date);
    return (hour - .5) * TAU + fromEcliptic(lonOf(date), 0).ra; // apparent noon at 12 h
}
Vec3 sunAt(double date, double latDeg) {
    return horizontal(fromEcliptic(lonOf(date), 0), siderealOf(date), latDeg * DEG);
}
double angle(const Vec3& a, const Vec3& b) {
    return 2 * std::asin(std::min(1.0, double((a - b).length()) / 2)) / DEG;
}
NightInputs inputs(double date, double lat, double age, double epoch) {
    NightInputs in;
    in.date_days = date;
    in.latitude = lat;
    in.settings.moon_age_days = age;
    in.settings.moon_epoch_days = epoch;
    return in;
}
const double LATS[] = {-90, -66.6, -35, 0, 39, 60, 78, 90};

void positions() {
    double worstMoon = 0, worstUnit = 0, worstPolaris = 0, worstVega = 0;
    for (double lat : LATS)
        for (int i = 0; i < 800; ++i) {
            const double date = 3.0 + i * 0.4567, age = 4.0;
            const auto s = evaluateNight(inputs(date, lat, age, 0.0), sunAt(date, lat));
            const double elong = (age + date) / 29.530589 * TAU;
            const double beta = 5.145 * DEG * std::sin(date / 27.212221 * TAU);
            const Vec3 want = horizontal(fromEcliptic(lonOf(date) + elong, beta), siderealOf(date), lat * DEG);
            worstMoon = std::max(worstMoon, angle(s.moon, want));
            for (const Vec3& v : {s.sun, s.moon, s.pole, s.equinox, s.light_direction})
                worstUnit = std::max(worstUnit, std::abs(double(v.length()) - 1));
            // A star through the published frame: Vega, RA 279.23, Dec 38.78.
            const Vec3 y = Vec3::cross(s.equinox, s.pole);
            const double ra = 279.23 * DEG, dec = 38.78 * DEG;
            const Vec3 vega = s.equinox * float(std::cos(dec) * std::cos(ra)) +
                              y * float(std::cos(dec) * std::sin(ra)) + s.pole * float(std::sin(dec));
            worstVega = std::max(worstVega, angle(vega, horizontal({ra, dec}, siderealOf(date), lat * DEG)));
            worstPolaris = std::max(worstPolaris, std::abs(std::asin(std::clamp(double(s.pole.y), -1., 1.)) / DEG - lat));
        }
    check(worstMoon < .1, "moon matches ecliptic ephemeris, 8 latitudes (deg)", worstMoon, 0);
    check(worstVega < .1, "Vega through the star frame (deg)", worstVega, 0);
    check(worstPolaris < .05, "pole altitude is the latitude (deg)", worstPolaris, 0);
    check(worstUnit < 1e-5, "unit vectors", worstUnit, 0);
}

void phases() {
    double fullMin = 180, newMax = 0, lo = 1, hi = 0, worstF = 0;
    for (double lat : LATS)
        for (int i = 0; i < 60; ++i) {
            const double date = 10 + i * 5.77;
            const Vec3 sun = sunAt(date, lat);
            fullMin = std::min(fullMin, angle(evaluateNight(inputs(date, lat, 29.530589 / 2, date), sun).moon, sun));
            newMax = std::max(newMax, angle(evaluateNight(inputs(date, lat, 0, date), sun).moon, sun));
        }
    check(fullMin > 174.8, "full moon opposite the sun (deg)", fullMin, 180);
    check(newMax < 5.2, "new moon beside the sun (deg)", newMax, 0);
    int rises = 0;
    double previous = 0;
    for (int h = 0; h <= 29 * 24; ++h) {
        const double date = 100 + h / 24.0;
        const auto s = evaluateNight(inputs(date, 39, 0, 100), sunAt(date, 39));
        lo = std::min(lo, double(s.illuminated));
        hi = std::max(hi, double(s.illuminated));
        const double geometric = (1 + std::cos(angle(s.moon, s.sun) * DEG - PI)) / 2;
        worstF = std::max(worstF, std::abs(geometric - s.illuminated));
        if (h % 24 == 0 && h <= 14 * 24) {
            rises += s.illuminated > previous;
            previous = s.illuminated;
        }
    }
    check(lo >= 0 && lo < .01 && hi <= 1 && hi > .99, "illuminated fraction covers 0..1", hi - lo, 1);
    check(worstF < 1e-3, "illuminated fraction from geometry", worstF, 0);
    check(rises >= 14, "waxes for 14 days after new moon", rises, 14);
    check(std::abs(moonPhaseBrightness(0) - 1) < 1e-6 && moonPhaseBrightness(float(PI)) < 1e-6 &&
              std::abs(moonPhaseBrightness(float(PI / 2)) - 1 / PI) < 1e-5,
          "Lambert phase: full 1, quarter 1/pi, new 0", moonPhaseBrightness(float(PI / 2)), 1 / PI);
}

void rise() {
    std::vector<double> rises;
    double before = 1;
    for (int m = 0; m < 30 * 1440; ++m) {
        const double date = 60 + m / 1440.0;
        const double y = evaluateNight(inputs(date, 39, 2, 60), sunAt(date, 39)).moon.y;
        if (before < 0 && y >= 0) rises.push_back(date);
        before = y;
    }
    double sum = 0, lo = 1e9, hi = 0;
    for (size_t i = 1; i < rises.size(); ++i) {
        const double late = (rises[i] - rises[i - 1] - 1) * 1440;
        sum += late;
        lo = std::min(lo, late);
        hi = std::max(hi, late);
    }
    const double mean = sum / double(rises.size() - 1);
    std::printf("     moonrise delay min %.1f max %.1f minutes over %zu rises\n", lo, hi, rises.size());
    check(std::abs(mean - 50) < 3 && lo > 15 && hi < 90, "moon rises about 50 minutes later each day", mean, 50);
}

void handOver() {
    double worstStep = 0, worstSwing = 0, visibleSwitch = 0, dayError = 0, worstFloorStep = 0;
    int moonMinutes = 0, bad = 0;
    for (double lat : LATS)
        for (int start : {10, 80, 172, 266, 300}) {
            NightState last;
            for (int m = 0; m <= 1440 * 2; ++m) {
                const double date = start + m / 1440.0;
                const auto s = evaluateNight(inputs(date, lat, 29.530589 / 2, start), sunAt(date, lat));
                if (s.active == CelestialLight::Moon) {
                    ++moonMinutes;
                    if (s.moon_elevation <= 0 || s.sun_elevation > -6) ++bad;
                }
                if (s.sun_elevation >= 0 &&
                    (s.light_strength != 1 || s.media_strength != 1 || s.night != 0 || s.moon_sky != 0 ||
                     s.floor.x != 0 || s.stars != 0 || s.moon_disc != 0))
                    dayError += 1;
                if (m) {
                    // In units of each body's own full strength.
                    const double unit = s.active == CelestialLight::Moon || last.active == CelestialLight::Moon
                                            ? kFullMoonFraction : 1.0;
                    worstStep = std::max(worstStep, std::abs(double(s.light_strength - last.light_strength)) / unit);
                    worstFloorStep = std::max(worstFloorStep, std::abs(double(s.night - last.night)));
                    const double swing = angle(s.light_direction, last.light_direction);
                    if (swing > 1)
                        visibleSwitch = std::max({visibleSwitch, double(s.light_strength), double(last.light_strength),
                                                  double(s.media_strength), double(last.media_strength)});
                    else worstSwing = std::max(worstSwing, swing);
                }
                last = s;
            }
        }
    check(worstStep < .16, "light strength continuous, largest 1 minute step", worstStep, 0);
    check(worstFloorStep < .1, "night factor continuous", worstFloorStep, 0);
    check(visibleSwitch < 1e-3, "direction switches only in the dark, strength", visibleSwitch, 0);
    check(worstSwing < .3, "otherwise the light turns with the sky (deg/min)", worstSwing, .25);
    check(dayError == 0, "exactly the authored sun while it is up", dayError, 0);
    check(moonMinutes > 1000 && bad == 0, "moon lights only when up and the sun is down", bad, 0);
}

void manualSun() {
    // The user drags the sun: any direction, clock standing still.
    double worst = 180, nan = 0;
    for (int el = -90; el <= 90; el += 3)
        for (int az = 0; az < 360; az += 15) {
            const double e = el * DEG, a = az * DEG;
            const Vec3 sun(float(std::cos(e) * std::sin(a)), float(std::sin(e)), float(std::cos(e) * std::cos(a)));
            const auto s = evaluateNight(inputs(182.5, 39, 29.530589 / 2, 182.5), sun);
            worst = std::min(worst, angle(s.moon, sun));
            nan += !std::isfinite(s.moon.x + s.equinox.x + s.light_strength);
            if (el < -20 && s.active != CelestialLight::Moon) nan += 1;
        }
    check(worst > 174.8, "manual sun: full moon still opposite", worst, 180);
    check(nan == 0, "manual sun: finite, and moonlit below -20 deg", nan, 0);

    auto off = inputs(182, 39, 14, 182);
    off.settings.enabled = false;
    const auto s = evaluateNight(off, Vec3(0, -1, 0));
    check(s.light_strength == 1 && s.night == 0 && s.active == CelestialLight::Sun, "disabled: nothing changes");
    check(followsSun(Vec3(0, -1, 0), Vec3(0, 1, 0)) && !followsSun(Vec3(0, 1, 0), Vec3(0, 1, 0)) &&
              !followsSun(Vec3(1, -1, 0), Vec3(0, 1, 0)),
          "light bound to the sky sun by direction");

    // Project and IPC fields.
    using Json = nlohmann::json;
    NightSettings a;
    a.moon_age_days = 3;
    a.moon_epoch_days = 77.5;
    a.star_intensity = 2;
    Json saved;
    nightToJson(a, saved);
    NightSettings b;
    std::string error;
    Json again;
    const bool loaded = nightFromJson(Json::parse(saved.dump()), b, error);
    nightToJson(b, again);
    check(loaded && again == saved, "settings survive a save and load");
    int accepted = 0;
    for (const char* bad : {R"({"nope":1})", R"({"enabled":1})", R"({"moon_size":"2"})", R"({"moon_size":null})",
                            R"({"star_intensity":-1})", R"({"moon_age_days":31})", R"([1])", R"({"milky_way":[1]})",
                            R"({"star_intensity":5,"moon_size":0})"})
        accepted += nightFromJson(Json::parse(bad), b, error);
    nightToJson(b, again);
    check(accepted == 0 && again == saved, "bad fields are refused and change nothing", accepted, 0);

    auto keep = inputs(5, 10, 3, 5);
    publishNightSunReference(7);
    publishNight(keep);
    check(publishedNight().sun_reference == 7 && publishedNight().latitude == 10, "sun reference survives a publish");
}
} // namespace

int main() {
    positions();
    phases();
    rise();
    handOver();
    manualSun();
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
