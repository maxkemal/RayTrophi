#pragma once
// Moon, stars and the sun/moon hand-over for the physical (Nishita) sky.
// Pure core: no Vulkan, UI or Game includes. Scene axes: x east, y up, z north.
// Notes: docs/dev/NIGHT_SKY.md
#include "Vec3.h"
#include "json.hpp"
#include <string>

namespace atmosphere {

inline constexpr double kSynodicMonthDays = 29.530589;
inline constexpr double kDraconicMonthDays = 27.212221;
// Full moon irradiance as a fraction of the sun's (really 1/400000, which no
// usable exposure can show).
inline constexpr float kFullMoonFraction = 1.0f / 50.0f;

// Authored, saved in the project (World). moon_age_days is the age at
// moon_epoch_days on the world calendar; the age then follows the clock.
struct NightSettings {
    bool enabled = true;
    double moon_age_days = 0.5 * kSynodicMonthDays; // full moon
    double moon_epoch_days = -1.0;                  // < 0: not anchored yet
    float moon_intensity = 1.0f;
    float moon_size = 1.0f;      // times the real 0.52 degrees
    float star_intensity = 1.0f;
    float night_brightness = 4.0f;
    float milky_way = 1.0f;
};

struct NightInputs {
    NightSettings settings;
    double latitude = 39.0;      // degrees
    double date_days = 0.0;      // unwrapped calendar date, 0 = start of day 1
    // Sun irradiance the moon is scaled from when the light itself is already
    // faded at night (Player clock). 0 = use the scene light's own intensity.
    float sun_reference = 0.0f;
};

enum class CelestialLight { None, Sun, Moon };

struct NightState {
    bool enabled = false;
    Vec3 sun{0, 1, 0};
    float sun_elevation = 90.0f; // degrees
    float night = 0.0f;          // 0 by day (exactly), 1 after dusk
    float stars = 0.0f;          // twilight fade of the stars, 0..1

    Vec3 moon{0, -1, 0};
    float moon_elevation = -90.0f;
    double moon_age_days = 0.0;
    float elongation = 0.0f;     // degrees from the sun, 0..180
    float phase_angle = 180.0f;  // degrees, 0 = full
    float illuminated = 0.0f;    // 0..1
    float moon_fraction = 0.0f;  // irradiance / sun irradiance, phase and settings in
    Vec3 moon_tint{1, 1, 1};     // colour at the ground, reddened near the horizon
    float moon_radius = 0.0f;    // radians
    float moon_disc = 0.0f;      // twilight fade of the drawn disc, 0..1
    float moon_sky = 0.0f;       // moon_fraction that scatters in the air

    // Airglow and starlight, as a fraction of atmosphere_intensity.
    Vec3 floor{0, 0, 0};

    // Equatorial frame in scene axes: right ascension 0 and the north pole.
    // Right ascension 90 degrees is cross(equinox, pole).
    Vec3 equinox{0, 1, 0};
    Vec3 pole{0, 0, 1};

    // The one directional light. The direction changes only at zero strength.
    CelestialLight active = CelestialLight::Sun;
    Vec3 light_direction{0, 1, 0}; // toward the light
    float light_strength = 1.0f;   // times the sun irradiance
    // Same body for clouds and volumes, which stay sunlit a little longer.
    float media_strength = 1.0f;
};

void nightToJson(const NightSettings& settings, nlohmann::json& out);
// Applies the given fields; unknown names, wrong types and out-of-range values
// are errors and leave `settings` unchanged.
bool nightFromJson(const nlohmann::json& in, NightSettings& settings, std::string& error);

const char* celestialLightName(CelestialLight light);

NightState evaluateNight(const NightInputs& inputs, const Vec3& toSun);

double moonAgeAt(const NightSettings& settings, double dateDays);
// Lambert sphere: 1 at full moon (phase angle 0), 0 at new moon. Radians.
float moonPhaseBrightness(float phaseAngle);

// Is a light shining along `lightTravel` the sky's sun?
bool followsSun(const Vec3& lightTravel, const Vec3& toSun);

// Last inputs published by the world sync. The renderers resolve them against
// the sun direction they are about to draw.
void publishNight(const NightInputs& inputs);
NightInputs publishedNight();
// Player clock: the unfaded sun irradiance, 0 when it does not run.
void publishNightSunReference(float irradiance);

} // namespace atmosphere
