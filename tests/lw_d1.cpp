#include "LiveWorld/EngineEnvironment.h"
#include "Atmosphere/AtmosphereClimate.h"
#include "Atmosphere/AtmosphereLocalWeather.h"
#include "Atmosphere/WeatherSurfaceField.h"
#include "Water/WaterInteractionQueue.h"
#include <cstdio>
#include <cstdlib>
using namespace LiveWorld;
class World {};
namespace atmosphere {
static int samples, slopes;
static auto field = std::make_shared<LocalWeatherEnvironment>();
std::shared_ptr<const LocalWeatherEnvironment> localWeatherEnvironment() { return field; }
bool TerrainField::sample(float x, float, float& h, float& m) const {
    ++samples;
    h = m = x;
    return x >= 0;
}
bool TerrainField::gradient(float, float, float& x, float& z) const {
    ++slopes;
    x = 1; z = 0;
    return true;
}
static bool ready;
AmbientSnapshot ambientSnapshot() {
    AmbientSnapshot snap;
    snap.revision = ready;
    return snap;
}
LocalWeatherPoint sampleLocalWeather(const World&, float, const Vec3&) {
    LocalWeatherPoint p;
    p.rain_now = .5f;
    return p;
}
ClimateSample sampleClimate(const ClimateState&, float) { return {}; }
DerivedWeather deriveWeather(const ClimateState&, float) {
    DerivedWeather w;
    w.precipitation_mm_h = 10;
    return w;
}
surface::ContactWeather surface::sampleContact(float, float, float) { return {}; }
}
namespace Water {
static uint64_t version;
WaterInteractionQueue& WaterInteractionQueue::global() {
    static WaterInteractionQueue queue;
    return queue;
}
uint64_t WaterInteractionQueue::shoreFieldVersion() const { return version; }
bool WaterInteractionQueue::copyShoreFieldIfNewer(uint64_t, ShoreFieldData& f, uint64_t& v) const {
    v = version;
    f.desc.width = version == 1 ? 2 : 0;
    f.desc.waterElevation = 8;
    return version == 1;
}
bool ShoreFieldData::valid() const { return desc.width != 0; }
ShoreFieldSample ShoreFieldData::sampleWorld(float, float) const { return {1, -1}; }
}
void check(bool ok, const char* name) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) std::exit(1);
}
int main() {
    const Vec3 at(3, 0, 0);
    ClockSample clock;
    EngineEnvironment live;
    const auto empty = live.sample(at, clock, kAllChannels);
    check(!empty.ground_y.known && !empty.temperature_k.known && !empty.soil_moisture.known &&
          !empty.water_distance_m.known, "D1.1 unknown");
    atmosphere::field->terrain = std::make_shared<atmosphere::TerrainField>();
    int climates = 0, heights = 0;
    const float source = 7;
    EngineEnvironment mock({
        [&](const Vec3&, const ClockSample&, uint32_t mask, EnvironmentSample& out) {
            ++climates;
            if (mask & kTemperature) out.temperature_k = Reading::of(280);
        },
        [&](const Vec3&, const ClockSample&, uint32_t, EnvironmentSample& out) {
            ++heights;
            out.ground_y = Reading::of(source);
        }, {}, {}});
    auto a = mock.sample(at, clock, kGround);
    check(climates == 0 && heights == 1 && !a.temperature_k.known, "D1.1 mask");
    auto b = mock.sample(at, clock, kGround);
    check(a.ground_y.known && b.ground_y.value == a.ground_y.value &&
          source == 7 && b.ground_y.value == source, "D1.2 deterministic");
    check(live.sample(at, clock, kGround).ground_y.value == 3 &&
          atmosphere::samples == 1 && atmosphere::slopes == 0, "D1.3 height field only");
    check(mock.sample(at, clock, kTemperature).temperature_k.value == 280 &&
          climates == 1 && heights == 2, "D1.4 injected readers");
    check(std::abs(live.sample(at, clock, kSlope).slope_deg.value - 45) < .01f, "D1 slope");
    atmosphere::ready = true;
    World world;
    EngineEnvironment wet(&world);
    check(wet.sample(at, clock, kRain).rain_mm_per_h.value == 5, "D1 local rain");
    Water::version = 1;
    check(live.sample(at, clock, kGround).ground_y.value == 8, "D1 water");
    Water::version = 2;
    check(live.sample(at, clock, kGround).ground_y.value == 3, "D1 water removed");
    clock.seconds = 365 * 86400.0;
    auto time = calendarAt(clock, 0.25, 0);
    check(time.day_fraction == .25f && time.year_fraction == 0, "D1 calendar");
}
