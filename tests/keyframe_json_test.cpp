// Every kind of key must survive the project file's JSON. Outside the engine:
// scripts/test/build_keyframe_json_test.bat
#include "KeyframeSystem.h"

#include <cstdio>

#undef main  // SDL renames it

// Not under test, and each pulls in much of the engine: the test keys neither.
namespace MeshEdit {
bool evaluateSplineAnimationSnapshot(const ObjectAnimationTrack&, int, SplineAnimationSnapshot&) { return false; }
void to_json(json&, const SplineAnimationSnapshot&) {}
void from_json(const json&, SplineAnimationSnapshot&) {}
}
namespace atmosphere {
CloudState lerpClouds(const CloudState& a, const CloudState&, float) { return a; }
void cloudsToJson(const CloudState&, json&) {}
bool cloudsFromJson(const json&, CloudState&, std::string*) { return false; }
}

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

int main() {
    // Each water property alone: catches a name paired with the wrong member.
    WaterKeyframe defaults;
    int count = 0;
    visitWaterKeyProperties(defaults, [&count](const char*, bool&, float&) { ++count; });
    CHECK(count == 16);
    for (int target = 0; target < count; ++target) {
        Keyframe key(7);
        key.has_water = true;
        key.water.water_surface_id = 3;
        int i = 0;
        visitWaterKeyProperties(key.water, [&](const char*, bool& keyed, float& value) {
            if (i++ == target) { keyed = true; value = 12.5f; }
        });
        const Keyframe back = json::parse(json(key).dump()).get<Keyframe>();
        CHECK(back.frame == 7 && back.has_water && back.water.water_surface_id == 3);
        i = 0;
        visitWaterKeyProperties(back.water, [&](const char*, bool keyed, float value) {
            CHECK(keyed == (i == target));
            if (i == target) CHECK(value == 12.5f);
            ++i;
        });
    }

    // Through a whole timeline, together with another kind, and still interpolating.
    TimelineManager timeline;
    for (int frame : {0, 10}) {
        Keyframe key(frame);
        key.has_water = key.water.has_fft_wind_speed = true;
        key.water.fft_wind_speed = frame ? 20.0f : 4.0f;
        key.has_world = key.world.has_atmosphere_intensity = true;
        key.world.atmosphere_intensity = frame ? 30.0f : 10.0f;
        timeline.insertKeyframe("Water_1", key);
    }
    json saved;
    timeline.serialize(saved);
    TimelineManager loaded;
    loaded.deserialize(json::parse(saved.dump()));
    const Keyframe middle = loaded.tracks["Water_1"].evaluate(5);
    CHECK(middle.has_water && middle.water.has_fft_wind_speed && !middle.water.has_wave_height);
    CHECK(std::fabs(middle.water.fft_wind_speed - 12.0f) < 1e-4f);
    CHECK(middle.has_world && middle.world.has_atmosphere_intensity);
    CHECK(std::fabs(middle.world.atmosphere_intensity - 20.0f) < 1e-4f);

    // A file written before these fields existed.
    const Keyframe old = json::parse(R"({"fr":4,"fwor":true,"wor":{"fse":true,"se":30.0}})").get<Keyframe>();
    CHECK(!old.has_water && old.has_world && old.world.has_sun_elevation && !old.world.has_atmosphere_intensity);

    std::printf(failures ? "%d FAILED\n" : "PASS keyframe json\n", failures);
    return failures != 0;
}
