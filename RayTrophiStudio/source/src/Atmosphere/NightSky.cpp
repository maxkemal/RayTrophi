#include "Atmosphere/NightSky.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <numbers>

namespace atmosphere {
namespace {

constexpr double kRad = std::numbers::pi / 180.0;
constexpr double kObliquity = 23.44 * kRad;
constexpr double kMoonInclination = 5.145 * kRad;
constexpr float kMoonRadius = static_cast<float>(0.259 * kRad);
constexpr double kSpringEquinoxDay = 79.0; // days since the start of day 1

// Sun elevations in degrees. The light is dark from kSunLightEnd (media:
// kSunMediaEnd) to kMoonLightStart, so the direction swings unseen at kSwitch.
constexpr float kSunLightEnd = -3.0f, kSunMediaEnd = -5.7f;
constexpr float kSwitch = -6.0f;
constexpr float kMoonLightStart = -6.3f, kMoonLightFull = -11.0f;
constexpr float kNightStart = -3.0f, kNightFull = -10.0f;
constexpr float kStarStart = -5.0f, kStarFull = -13.0f;
// Moonless sky in units of atmosphere_intensity: about 1/400 of the day sky's
// mean (0.02). 1/2000 falls below one 8-bit step at the day's exposure.
constexpr float kNightFloor = 5.0e-5f;
// Twilight: sky lit from beyond the horizon, which the single-scattering LUT
// loses in the planet's shadow. Without it dusk is darker than midnight. The
// peak equals the LUT sky at sunset; it is sunlight, so night_brightness does
// not scale it.
constexpr float kTwilight = 1.4e-3f;
constexpr float kTwilightStart = 0.5f, kTwilightPeak = -3.0f;
constexpr float kTwilightFall = -4.0f, kTwilightEnd = -13.0f;
constexpr float kMoonRiseFade = 7.0f; // moon elevation of full strength

struct D3 {
    double x, y, z;
};
D3 operator+(D3 a, D3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D3 operator*(D3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D3 cross(D3 a, D3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
D3 unit(D3 a) {
    const double n = std::sqrt(dot(a, a));
    return n > 1e-12 ? a * (1.0 / n) : D3{0, 1, 0};
}
Vec3 toVec3(D3 a) {
    return Vec3(static_cast<float>(a.x), static_cast<float>(a.y), static_cast<float>(a.z));
}
double wrap(double x, double period) { return x - period * std::floor(x / period); }

float fade(float from, float to, float x) {
    const float t = std::clamp((x - from) / (to - from), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
float elevationOf(D3 d) { return static_cast<float>(std::asin(std::clamp(d.y, -1.0, 1.0)) / kRad); }

// Same curve as nightExtinction() in shaders/night_sky.glsl.
Vec3 extinction(float sine) {
    const float s = (std::max)(sine, 0.0f);
    const float mass = 1.0f / (s + 0.025f * std::exp(-11.0f * s));
    return Vec3(std::exp(-0.045f * mass), std::exp(-0.09f * mass), std::exp(-0.18f * mass));
}

std::mutex g_mutex;
NightInputs g_inputs;

} // namespace

void nightToJson(const NightSettings& s, nlohmann::json& out) {
    out["enabled"] = s.enabled;
    out["moon_age_days"] = s.moon_age_days;
    out["moon_epoch_days"] = s.moon_epoch_days;
    out["moon_intensity"] = s.moon_intensity;
    out["moon_size"] = s.moon_size;
    out["star_intensity"] = s.star_intensity;
    out["night_brightness"] = s.night_brightness;
    out["milky_way"] = s.milky_way;
}

bool nightFromJson(const nlohmann::json& in, NightSettings& settings, std::string& error) {
    if (!in.is_object()) {
        error = "night: expected object";
        return false;
    }
    NightSettings next = settings;
    for (const auto& [key, value] : in.items()) {
        if (key == "enabled") {
            if (!value.is_boolean()) {
                error = key + ": expected true or false";
                return false;
            }
            next.enabled = value.get<bool>();
            continue;
        }
        float* gain = key == "moon_intensity" ? &next.moon_intensity
                      : key == "moon_size" ? &next.moon_size
                      : key == "star_intensity" ? &next.star_intensity
                      : key == "night_brightness" ? &next.night_brightness
                      : key == "milky_way" ? &next.milky_way : nullptr;
        double* days = key == "moon_age_days" ? &next.moon_age_days
                       : key == "moon_epoch_days" ? &next.moon_epoch_days : nullptr;
        if (!gain && !days) {
            error = key + ": unknown field";
            return false;
        }
        const double v = value.is_number() ? value.get<double>() : std::nan("");
        const double low = key == "moon_size" ? 0.1 : key == "moon_epoch_days" ? -1.0 : 0.0;
        const double high = key == "moon_epoch_days" ? 1.0e9 : days ? 30.0 : key == "moon_size" ? 20.0 : 100.0;
        if (!(v >= low && v <= high)) {
            error = key + ": expected a number in " + std::to_string(low) + ".." + std::to_string(high);
            return false;
        }
        if (gain) *gain = static_cast<float>(v);
        else *days = v;
    }
    settings = next;
    return true;
}

const char* celestialLightName(CelestialLight light) {
    switch (light) {
    case CelestialLight::Sun: return "sun";
    case CelestialLight::Moon: return "moon";
    default: return "none";
    }
}

double moonAgeAt(const NightSettings& s, double dateDays) {
    const double elapsed = s.moon_epoch_days < 0.0 ? 0.0 : dateDays - s.moon_epoch_days;
    return wrap(s.moon_age_days + elapsed, kSynodicMonthDays);
}

float moonPhaseBrightness(float a) {
    const float pi = std::numbers::pi_v<float>;
    a = std::clamp(a, 0.0f, pi);
    return (std::max)((std::sin(a) + (pi - a) * std::cos(a)) / pi, 0.0f);
}

bool followsSun(const Vec3& travel, const Vec3& toSun) {
    const float n = travel.length() * toSun.length();
    return n > 1e-6f && -Vec3::dot(travel, toSun) > 0.9962f * n; // 5 degrees
}

NightState evaluateNight(const NightInputs& in, const Vec3& toSun) {
    const NightSettings& set = in.settings;
    NightState out;
    out.enabled = set.enabled;
    const D3 sun = unit({toSun.x, toSun.y, toSun.z});
    out.sun = toVec3(sun);
    out.sun_elevation = elevationOf(sun);
    out.light_direction = out.sun;

    // Celestial frame. The scene axes are left-handed (east x up = north), so
    // eastward along the sky is cross(direction, pole).
    const double lat = std::clamp(in.latitude, -90.0, 90.0) * kRad;
    const D3 pole{0.0, std::sin(lat), std::cos(lat)};
    const D3 meridian{0.0, std::cos(lat), -std::sin(lat)};
    const D3 eastPoint{1.0, 0.0, 0.0};
    const double longitude = wrap(in.date_days - kSpringEquinoxDay, 365.0) / 365.0 * 2.0 * std::numbers::pi;

    // Stars: sidereal time = the sun's hour angle + its right ascension.
    const double hourAngle = std::atan2(-sun.x, dot(sun, meridian));
    const double sunRa = std::atan2(std::cos(kObliquity) * std::sin(longitude), std::cos(longitude));
    const double sidereal = hourAngle + sunRa;
    out.pole = toVec3(pole);
    out.equinox = toVec3(meridian * std::cos(sidereal) + eastPoint * -std::sin(sidereal));

    // Moon: from the actual sun along the ecliptic by the elongation, then off
    // the ecliptic by the lunar latitude.
    D3 east = cross(sun, pole);
    if (dot(east, east) < 1e-8) east = eastPoint; // sun on the pole: any direction
    east = unit(east);
    const D3 north = unit(cross(east, sun));
    const double tilt = std::atan(std::tan(kObliquity) * std::cos(longitude));
    const D3 along = east * std::cos(tilt) + north * std::sin(tilt);
    const D3 eclipticPole = north * std::cos(tilt) + east * -std::sin(tilt);
    out.moon_age_days = moonAgeAt(set, in.date_days);
    const double turn = out.moon_age_days / kSynodicMonthDays * 2.0 * std::numbers::pi;
    const double moonLat =
        kMoonInclination * std::sin(wrap(in.date_days, kDraconicMonthDays) / kDraconicMonthDays * 2.0 * std::numbers::pi);
    const D3 moon = unit((sun * std::cos(turn) + along * std::sin(turn)) * std::cos(moonLat) +
                         eclipticPole * std::sin(moonLat));
    out.moon = toVec3(moon);
    out.moon_elevation = elevationOf(moon);
    const double elongation = std::acos(std::clamp(dot(sun, moon), -1.0, 1.0));
    out.elongation = static_cast<float>(elongation / kRad);
    out.phase_angle = 180.0f - out.elongation;
    out.illuminated = static_cast<float>(0.5 * (1.0 - std::cos(elongation)));
    const float strength = set.moon_intensity * set.night_brightness;
    out.moon_fraction = kFullMoonFraction * strength *
                        moonPhaseBrightness(static_cast<float>(std::numbers::pi - elongation));
    const Vec3 air = extinction(static_cast<float>(moon.y));
    const Vec3 zenith = extinction(1.0f);
    out.moon_tint = Vec3(0.80f * air.x / zenith.x, 0.90f * air.y / zenith.y, 1.08f * air.z / zenith.z);
    out.moon_radius = kMoonRadius * set.moon_size;

    if (!set.enabled) return out;

    const float e = out.sun_elevation;
    out.night = fade(kNightStart, kNightFull, e);
    out.stars = fade(kStarStart, kStarFull, e) * set.star_intensity * set.night_brightness;
    out.moon_disc = out.night * (std::min)(strength, 4.0f);
    out.moon_sky = out.moon_fraction * out.night;
    // Airglow is greenish, integrated starlight slightly blue.
    out.floor = Vec3(0.62f, 0.86f, 1.10f) * (kNightFloor * out.night * set.night_brightness);
    const float twilight = kTwilight * fade(kTwilightStart, kTwilightPeak, e) *
                           (1.0f - fade(kTwilightFall, kTwilightEnd, e));
    out.floor = out.floor + Vec3(0.62f, 0.80f, 1.15f) * twilight;

    if (e > kSwitch) {
        out.light_strength = fade(kSunLightEnd, 0.0f, e);
        out.media_strength = fade(kSunMediaEnd, kSunLightEnd, e);
        out.active = out.light_strength > 0.0f ? CelestialLight::Sun : CelestialLight::None;
    } else {
        out.light_direction = out.moon;
        out.light_strength = out.moon_fraction * fade(kMoonLightStart, kMoonLightFull, e) *
                             fade(0.0f, kMoonRiseFade, out.moon_elevation);
        out.media_strength = out.light_strength;
        out.active = out.light_strength > 0.0f ? CelestialLight::Moon : CelestialLight::None;
    }
    return out;
}

void publishNight(const NightInputs& inputs) {
    std::lock_guard lock(g_mutex);
    const float reference = g_inputs.sun_reference;
    g_inputs = inputs;
    g_inputs.sun_reference = reference;
}

NightInputs publishedNight() {
    std::lock_guard lock(g_mutex);
    return g_inputs;
}

void publishNightSunReference(float irradiance) {
    std::lock_guard lock(g_mutex);
    g_inputs.sun_reference = std::isfinite(irradiance) ? (std::max)(irradiance, 0.0f) : 0.0f;
}

} // namespace atmosphere
