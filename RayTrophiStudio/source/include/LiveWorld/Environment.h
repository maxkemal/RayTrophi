#pragma once

#include "Vec3.h"

#include <cstdint>

// What living things may ask about a place and a moment. Contract of
// docs/dev/LIVING_WORLD_WORK_PACKAGES.md; owner: Claude. The engine's implementation reads
// climate, terrain and water; it stores no copy of them. Tests use FixedEnvironment.
namespace LiveWorld {

struct ClockSample {
    double seconds = 0.0;       // world time; the only clock behaviour may use
    float day_fraction = 0.5f;  // [0, 1): 0 midnight, 0.5 noon
    float year_fraction = 0.5f; // [0, 1): 0 = 1 January
    float rate = 1.0f;          // world seconds per real second (simulation use runs faster)
    bool jumped = false;        // time did not flow here from the last sample (load, scrub, skip)
};

enum Channel : uint32_t {
    kTemperature = 1u << 0,
    kHumidity = 1u << 1,
    kRain = 1u << 2,
    kWind = 1u << 3,
    kDaylight = 1u << 4,
    kSoilMoisture = 1u << 5,
    kWaterDistance = 1u << 6,
    kSlope = 1u << 7,
    kGround = 1u << 8,
    kAllChannels = (1u << 9) - 1u,
};

// known = false means "nobody could tell", never zero. Use valueOr() only where the caller
// also reports that the value was unknown.
struct Reading {
    float value = 0.0f;
    bool known = false;

    static Reading of(float v) { return {v, true}; }
    float valueOr(float fallback) const { return known ? value : fallback; }
};

struct EnvironmentSample {
    Reading temperature_k;
    Reading relative_humidity; // 0..1, air
    Reading rain_mm_per_h;     // snow counts as its water equivalent
    Reading wind_mps;          // speed at the asked point
    Vec3 wind{0.0f, 0.0f, 0.0f}; // m/s, blowing toward; meaningful only when wind_mps.known
    Reading daylight;          // 0 night .. 1 full day; clouds are not included
    Reading soil_moisture;     // 0..1, an estimate from recent rain, flow and terrain wetness
    Reading water_distance_m;  // horizontal, to open water; 0 = above water
    Reading slope_deg;
    Reading ground_y;          // surface below the point, water included
};

class Environment {
  public:
    virtual ~Environment() = default;
    // Fills at least the asked channels. Same place, clock and scene give the same answer.
    // Called from the simulation thread; it must not change the scene.
    virtual EnvironmentSample sample(const Vec3& at, const ClockSample& clock,
                                     uint32_t channels) const = 0;
};

// The same answer everywhere. For tests and for scenes without terrain.
class FixedEnvironment final : public Environment {
  public:
    EnvironmentSample values;
    EnvironmentSample sample(const Vec3&, const ClockSample&, uint32_t) const override {
        return values;
    }
};

} // namespace LiveWorld
