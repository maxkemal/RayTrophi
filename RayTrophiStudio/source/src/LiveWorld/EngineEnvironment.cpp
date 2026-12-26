#include "EngineEnvironment.h"
#include "TerrainManager.h"
#include "Atmosphere/AtmosphereClimate.h"
#include "Atmosphere/AtmosphereLocalWeather.h"
#include "Atmosphere/WeatherSurfaceField.h"
#include "Water/WaterInteractionQueue.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace LiveWorld {
namespace {
Reading finiteReading(float v) {
    return std::isfinite(v) ? Reading::of(v) : Reading{};
}

void climate(const World* world, const Vec3& p, const ClockSample& clock, uint32_t mask,
             EnvironmentSample& out) {
    if (mask & kDaylight) {
        if (auto env = atmosphere::localWeatherEnvironment()) {
            out.daylight = finiteReading(std::clamp(env->sun_direction.y, 0.f, 1.f));
        }
    }
    if (!(mask & (kTemperature | kHumidity | kWind | kRain))) return;
    const auto snap = atmosphere::ambientSnapshot();
    if (!snap.revision) return;
    if (mask & (kTemperature | kHumidity | kWind)) {
        const auto local = atmosphere::sampleClimate(snap.climate, p.y + snap.altitude_offset_m);
        if (mask & kTemperature) out.temperature_k = finiteReading(local.temperature_k);
        if (mask & kHumidity) out.relative_humidity = finiteReading(local.relative_humidity);
        if (mask & kWind) {
            out.wind_mps = finiteReading(local.wind_mps.length());
            if (out.wind_mps.known) out.wind = local.wind_mps;
        }
    }
    if (mask & kRain) {
        // The climate publishes peak precipitation. No local rain is known from a
        // nonzero peak alone. A dry climate, however, is a known zero.
        const auto weather = atmosphere::deriveWeather(snap.climate, snap.altitude_offset_m);
        if (weather.precipitation_mm_h == 0) {
            out.rain_mm_per_h = Reading::of(0);
        } else if (world) {
            const auto local = atmosphere::sampleLocalWeather(
                *world, static_cast<float>(clock.seconds), p);
            const float share = std::clamp(weather.stratiform_rain, 0.f, 1.f);
            out.rain_mm_per_h = finiteReading(weather.precipitation_mm_h *
                (share + (1.f - share) * std::clamp(local.rain_now, 0.f, 1.f)));
        }
    }
}

void terrain(const Vec3& p, const ClockSample&, uint32_t mask, EnvironmentSample& out) {
    // Prefer the exact high-resolution TerrainManager heightmap over the coarse
    // local-weather terrain field so ground-walking insects, ducks, and animals
    // stay flush with steep slopes instead of sinking beneath the terrain mesh.
    auto& tm = TerrainManager::getInstance();
    for (const auto& t : tm.getTerrains()) {
        const Heightmap& hm = t.heightmap;
        if (hm.data.empty() || hm.width <= 0 || hm.height <= 0) continue;
        Vec3 localPos(p.x, 0.0f, p.z);
        if (t.transform) {
            localPos = t.transform->getFinal().inverse()
                           .multiplyVector(Vec4(p.x, 0.0f, p.z, 1.0f))
                           .xyz();
        }
        if (localPos.x < 0.0f || localPos.x > hm.scale_xz ||
            localPos.z < 0.0f || localPos.z > hm.scale_xz) {
            continue;
        }
        if (mask & kGround) {
            out.ground_y = finiteReading(tm.sampleHeight(p.x, p.z));
        }
        if (mask & kSlope) {
            const Vec3 n = tm.sampleNormal(p.x, p.z);
            const float ny = std::clamp(n.y, -1.0f, 1.0f);
            out.slope_deg = finiteReading(std::acos(std::abs(ny)) * 57.2957795f);
        }
        return;
    }
    auto env = atmosphere::localWeatherEnvironment();
    if (!env || !env->terrain) return;
    float height, mean;
    if (!env->terrain->sample(p.x, p.z, height, mean)) return;
    if (mask & kGround) out.ground_y = finiteReading(height);
    if (mask & kSlope) {
        float x, z;
        if (env->terrain->gradient(p.x, p.z, x, z)) {
            out.slope_deg = finiteReading(std::atan(std::hypot(x, z)) * 57.2957795f);
        }
    }
}

void soil(const Vec3& p, const ClockSample&, uint32_t, EnvironmentSample& out) {
    const auto contact = atmosphere::surface::sampleContact(p.x, p.y, p.z);
    if (contact.covered) out.soil_moisture = finiteReading(std::clamp(contact.wetness, 0.f, 1.f));
}
} // namespace

ClockSample calendarAt(ClockSample clock, double dayOrigin, double yearOrigin) {
    const auto fraction = [](double value) {
        const float f = static_cast<float>(value - std::floor(value));
        return (std::min)(f, std::nextafter(1.f, 0.f));
    };
    const double days = clock.seconds / 86400.0;
    clock.day_fraction = fraction(dayOrigin + days);
    clock.year_fraction = fraction(yearOrigin + days / 365.0);
    return clock;
}

EngineEnvironment::EngineEnvironment(const World* world) : useEngineWater_(true) {
    readers_.climate = [world](const Vec3& p, const ClockSample& c, uint32_t mask,
                               EnvironmentSample& out) { climate(world, p, c, mask, out); };
    readers_.terrain = terrain;
    readers_.soil = soil;
}
EngineEnvironment::EngineEnvironment(Readers readers) : readers_(std::move(readers)) {}

void EngineEnvironment::water(const Vec3& at, uint32_t channels, EnvironmentSample& out) const {
    auto& queue = Water::WaterInteractionQueue::global();
    const auto current = queue.shoreFieldVersion();
    if (current != version_ && !queue.copyShoreFieldIfNewer(version_, shore_, version_)) {
        shore_ = {};
        version_ = current;
    }
    const auto& d = shore_.desc;
    if (!shore_.valid() || at.x < d.worldOriginX || at.z < d.worldOriginZ ||
        at.x > d.worldOriginX + d.worldSizeX || at.z > d.worldOriginZ + d.worldSizeZ) return;
    const float distance = shore_.sampleWorld(at.x, at.z).signedDistance;
    if (!std::isfinite(distance)) return;
    if ((channels & kWaterDistance) && distance < d.maxDistanceMeters) {
        out.water_distance_m = Reading::of((std::max)(0.f, distance));
    }
    if ((channels & kGround) && distance <= 0 &&
        (!out.ground_y.known || d.waterElevation > out.ground_y.value)) {
        out.ground_y = finiteReading(d.waterElevation);
    }
}

EnvironmentSample EngineEnvironment::sample(const Vec3& at, const ClockSample& clock,
                                             uint32_t channels) const {
    EnvironmentSample out;
    const auto read = [&](const Query& query, uint32_t mask) {
        if (query && (channels & mask)) query(at, clock, channels & mask, out);
    };
    read(readers_.climate, kTemperature | kHumidity | kWind | kRain | kDaylight);
    read(readers_.terrain, kGround | kSlope);
    read(readers_.soil, kSoilMoisture);
    if (useEngineWater_ && (channels & (kWaterDistance | kGround))) water(at, channels, out);
    else read(readers_.water, kWaterDistance | kGround);
    return out;
}
} // namespace LiveWorld
