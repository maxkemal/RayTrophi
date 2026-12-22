// Standalone offline verification test for Water V4 core module.
// Build & run (MSVC):
//   cl /std:c++17 /EHsc /UNDEBUG /I RayTrophiStudio/source/include
//      tests/water_v4_core_test.cpp
//      RayTrophiStudio/source/src/Water/WaterWorld.cpp
//      RayTrophiStudio/source/src/Water/WaterQuery.cpp
//      RayTrophiStudio/source/src/Water/WaterCascadeManager.cpp
//      RayTrophiStudio/source/src/Water/WaterInteractionQueue.cpp
//      RayTrophiStudio/source/src/Water/WaterDynamicWaves.cpp
//      RayTrophiStudio/source/src/Water/WaterRiverCurve.cpp
//      RayTrophiStudio/source/src/Water/WaterRiverFlow.cpp
//      RayTrophiStudio/source/src/Water/WaterRiverMesh.cpp
//      RayTrophiStudio/source/src/Water/WaterShoreField.cpp
//      RayTrophiStudio/source/src/Water/WaterShoreline.cpp
//      RayTrophiStudio/source/src/Water/WaterUnderwater.cpp
//      RayTrophiStudio/source/src/Water/WaterSpectrum.cpp
//      RayTrophiStudio/source/src/Water/WaterWaveSet.cpp
//      RayTrophiStudio/source/src/Api/RtApiWater.cpp
//      /Fe:water_v4_core_test.exe && water_v4_core_test.exe

#include "Api/RtApiWater.h"
#include "Water/WaterCascadeManager.h"
#include "Water/WaterInteractionQueue.h"
#include "Water/WaterDynamicWaves.h"
#include "Water/WaterQuery.h"
#include "Water/WaterRiverCurve.h"
#include "Water/WaterRiverMesh.h"
#include "Water/WaterShoreField.h"
#include "Water/WaterShoreline.h"
#include "Water/WaterSpectrum.h"
#include "Water/WaterUnderwater.h"
#include "Water/WaterWaveSet.h"
#include "Water/WaterWorld.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>

int main() {
    using namespace Water;

    WaterWorld& world = WaterWorld::global();
    world.clear();

    // 1. Cascade config validation
    WaterCascadeConfig badCfg;
    badCfg.sliceCount = 20;
    assert(!world.setCascadeConfig(badCfg).ok);

    WaterCascadeConfig goodCfg;
    goodCfg.sliceCount = 9;
    goodCfg.baseScaleMeters = 2.0f;
    goodCfg.resolution = 256;
    goodCfg.qualityTier = WaterQualityTier::CinematicRT;
    assert(world.setCascadeConfig(goodCfg).ok);

    // 2. Create Ocean (infinite)
    WaterBody ocean;
    ocean.name = "MainOcean";
    ocean.kind = WaterBodyKind::Ocean;
    ocean.isInfinite = true;
    ocean.elevation = 0.0f;
    ocean.defaultDepth = 40.0f;
    applyWaterPreset(WaterPreset::CalmOcean, ocean);
    uint64_t oceanId = 0;
    assert(world.createBody(ocean, oceanId).ok);
    assert(oceanId > 0);

    // 3. Create River (requires >= 2 points)
    WaterBody badRiver;
    badRiver.name = "BadRiver";
    badRiver.kind = WaterBodyKind::River;
    uint64_t badId = 0;
    assert(!world.createBody(badRiver, badId).ok);

    WaterBody river;
    river.name = "ValleyRiver";
    river.kind = WaterBodyKind::River;
    river.inputPriority = 10;
    applyWaterPreset(WaterPreset::River, river);
    river.riverPoints.push_back(WaterRiverPoint{Vec3(0.0f, 5.0f, 0.0f), Vec3(0.0f), Vec3(0.0f), 8.0f, 2.0f, 12.0f, 2.5f, 0.4f, 0.1f, true});
    river.riverPoints.push_back(WaterRiverPoint{Vec3(50.0f, 3.0f, 0.0f), Vec3(0.0f), Vec3(0.0f), 10.0f, 2.5f, 12.0f, 2.2f, 0.35f, 0.15f, true});
    uint64_t riverId = 0;
    assert(world.createBody(river, riverId).ok);

    // 4. Create Clip Volume (e.g., boat hull interior)
    WaterBody clip;
    clip.name = "BoatHullClip";
    clip.kind = WaterBodyKind::Volume;
    clip.volumeMode = WaterVolumeMode::Clip;
    clip.boundsMin = Vec3(100.0f, -2.0f, 100.0f);
    clip.boundsMax = Vec3(106.0f, 2.0f, 104.0f);
    uint64_t clipId = 0;
    assert(world.createBody(clip, clipId).ok);

    // 5. External clock (W0): each mode moves only from its own source.
    world.setTimeSeconds(123456.789);
    world.setTimeMode(WaterTimeMode::Static);
    world.advanceRealtime(10.0);
    world.syncTimeline(5.0);
    assert(std::abs(world.timeSeconds() - 123456.789) < 1e-6);

    world.setTimeMode(WaterTimeMode::Realtime);
    world.advanceRealtime(1.5);
    world.syncTimeline(5.0);  // ignored outside Timeline
    assert(std::abs(world.timeSeconds() - 123458.289) < 1e-6);
    world.advanceRealtime(-3.0); // a negative wall step never runs time back
    assert(std::abs(world.timeSeconds() - 123458.289) < 1e-6);

    world.setTimeMode(WaterTimeMode::Timeline);
    world.advanceRealtime(1.0);  // ignored in Timeline
    world.syncTimeline(48.0 / 24.0);
    assert(std::abs(world.timeSeconds() - 2.0) < 1e-12);
    world.syncTimeline(1.0);     // scrubbing back is allowed in Timeline
    assert(std::abs(world.timeSeconds() - 1.0) < 1e-12);
    {
        // Timeline owns the clock: setting time over the API is refused.
        nlohmann::json out;
        assert(!rtapi::waterSetTime({{"time_seconds", 7.0}}, out).ok);
        assert(!rtapi::waterSetTime({{"advance_seconds", 1.0}}, out).ok);
        assert(std::abs(world.timeSeconds() - 1.0) < 1e-12);
        assert(rtapi::waterSetTime({{"time_mode", "static"}, {"time_seconds", 4.0}}, out).ok);
        assert(rtapi::waterSetTime({{"advance_seconds", 0.5}}, out).ok);
        assert(std::abs(world.timeSeconds() - 4.5) < 1e-12);
    }
    world.setTimeMode(WaterTimeMode::Realtime);
    world.setTimeSeconds(123458.289);

    // 5b. Spectrum normalisation (W0): Hm0 is a physical, preset-documented number.
    {
        auto hm0Of = [](WaterPreset preset) {
            WaterBody b;
            b.kind = WaterBodyKind::Ocean;
            applyWaterPreset(preset, b);
            return computeWaterSpectrumStats(b.waves, 15.0f, 128u);
        };
        const WaterSpectrumStats calm = hm0Of(WaterPreset::CalmOcean);
        const WaterSpectrumStats storm = hm0Of(WaterPreset::StormyOcean);
        const WaterSpectrumStats pond = hm0Of(WaterPreset::Pond);
        std::cout << "calm Hm0 " << calm.hm0Spectrum << " m (grid " << calm.hm0Grid
                  << "), Tp " << calm.peakPeriodSeconds << " s\n";
        std::cout << "storm Hm0 " << storm.hm0Spectrum << " m (grid " << storm.hm0Grid
                  << "), Tp " << storm.peakPeriodSeconds << " s\n";
        std::cout << "pond Hm0 " << pond.hm0Spectrum * 1000.0 << " mm\n";
        // Calibrated values from the plan (numpy replica), +-10 %.
        assert(std::abs(calm.hm0Spectrum - 0.79) < 0.079);
        assert(std::abs(storm.hm0Spectrum - 3.47) < 0.347);
        assert(pond.hm0Spectrum > 0.005 && pond.hm0Spectrum < 0.03);
        // The grid captures most of the spectrum and never more.
        assert(calm.hm0Grid <= calm.hm0Spectrum * 1.02 && calm.hm0Grid > calm.hm0Spectrum * 0.8);
        // Variance is linear in heightScale^2.
        WaterBody twice;
        applyWaterPreset(WaterPreset::CalmOcean, twice);
        twice.waves.heightScale = 2.0f;
        const WaterSpectrumStats t = computeWaterSpectrumStats(twice.waves, 15.0f, 128u);
        assert(std::abs(t.hm0Grid - 2.0 * calm.hm0Grid) < 1e-6 * calm.hm0Grid + 1e-9);
        // Deterministic: the same input gives bit-identical stats.
        const WaterSpectrumStats again = hm0Of(WaterPreset::CalmOcean);
        assert(again.hm0Grid == calm.hm0Grid && again.cascadeSigma[2] == calm.cascadeSigma[2]);
    }

    // 5c. File format v5: old fields are rejected in patches, converted in files.
    {
        nlohmann::json out;
        assert(!rtapi::waterUpdate({{"id", oceanId}, {"waves", {{"amplitude", 1.0}}}}, out).ok);
        assert(!rtapi::waterUpdate({{"id", oceanId}, {"foam", {{"threshold", 0.5}}}}, out).ok);
        assert(rtapi::waterUpdate({{"id", oceanId}, {"waves", {{"height_scale", 1.25}}}}, out).ok);
        assert(out["body"]["derived"]["hm0_m"].get<double>() > 0.0);
        assert(std::abs(world.findBody(oceanId)->waves.heightScale - 1.25f) < 1e-6f);
        assert(rtapi::waterUpdate({{"id", oceanId}, {"waves", {{"height_scale", 1.0}}}}, out).ok);

        nlohmann::json v4 = world.serializeJson();
        assert(v4["version"] == kWaterFileVersion);
        v4["version"] = 4;
        for (auto& b : v4["bodies"]) {
            b["waves"].erase("height_scale");
            b["waves"]["amplitude"] = 1.0;
            b["waves"]["time_scale"] = 1.4;
            b["foam"]["threshold"] = 0.55;
            b["foam"]["noise_scale"] = 0.2;
        }
        const nlohmann::json backup = world.serializeJson();
        world.clear();
        assert(world.deserializeJson(v4).ok);
        const WaterBody* converted = world.findBodyByName("MainOcean");
        assert(converted != nullptr);
        // Converted so the old file keeps its old wave height, not reset to 1.
        assert(converted->waves.heightScale > 0.0f && converted->waves.heightScale <= 8.0f);
        assert(std::abs(converted->waves.timeScale - 1.0f) < 1e-6f);
        const double oldHm0 = legacyAmplitudeGridHm0(converted->waves, 1.0f,
                                                     converted->defaultDepth > 0.0f
                                                         ? converted->defaultDepth : 15.0f,
                                                     128u);
        WaterWaveSpectrumDesc unit = converted->waves;
        unit.heightScale = 1.0f;
        const double newHm0 = computeWaterSpectrumStats(unit, converted->defaultDepth, 128u).hm0Grid;
        std::cout << "v4 amplitude 1 -> height_scale " << converted->waves.heightScale
                  << " (old Hm0 " << oldHm0 << " m, new unit Hm0 " << newHm0 << " m)\n";
        if (converted->waves.heightScale < 8.0f) {
            assert(std::abs(converted->waves.heightScale * newHm0 - oldHm0) < 0.02 * oldHm0 + 1e-6);
        }
        world.clear();
        assert(world.deserializeJson(backup).ok);
        oceanId = world.findBodyByName("MainOcean")->id;
        riverId = world.findBodyByName("ValleyRiver")->id;
        clipId = world.findBodyByName("BoatHullClip")->id;
    }

    // 6. Query semantics (priority, clip, layout mismatch)
    const WaterQuerySample oceanSample = queryWaterAt(world, Vec3(-20.0f, -1.0f, -20.0f));
    assert(oceanSample.valid);
    assert(oceanSample.bodyId == oceanId);
    assert(oceanSample.submerged);

    const WaterQuerySample riverSample = queryWaterAt(world, Vec3(25.0f, 2.5f, 0.0f));
    assert(riverSample.valid);
    assert(riverSample.bodyId == riverId);
    assert(riverSample.flowVelocity.x > 1.0f);
    assert(riverSample.submerged);

    const WaterQuerySample clipSample = queryWaterAt(world, Vec3(103.0f, -1.0f, 102.0f));
    assert(clipSample.clipped);
    assert(!clipSample.valid);

    WaterQueryOptions staleOpts;
    staleOpts.expectedLayoutVersion = world.layoutVersion() + 99;
    const WaterQuerySample staleSample = queryWaterAt(world, Vec3(0.0f, 0.0f, 0.0f), staleOpts);
    assert(staleSample.layoutMismatch);
    assert(!staleSample.valid);

    // 7. JSON round-trip & legacy import
    const nlohmann::json saved = world.serializeJson();
    world.clear();
    assert(world.bodies().empty());
    assert(world.deserializeJson(saved).ok);
    assert(world.bodies().size() == 3);
    assert(world.findBodyByName("ValleyRiver") != nullptr);

    // 8. RtApiWater parity check
    nlohmann::json statusOut;
    assert(rtapi::waterStatus(statusOut).ok);
    assert(statusOut["body_count"] == 3);

    nlohmann::json queryOut;
    assert(rtapi::waterQuery(Vec3(25.0f, 2.5f, 0.0f), 0, true, true, queryOut).ok);
    assert(queryOut["valid"] == true);
    assert(queryOut["body_kind"] == "river");

    // 9. Cascade LOD snapping, AABB culling, and clipmap mesh generation
    WaterCascadeManager cascadeMgr;
    const WaterCascadeFrame frameAll = cascadeMgr.buildFrame(world, Vec3(10.0f, 2.0f, -5.0f));
    assert(frameAll.slices.size() == 9);
    assert(frameAll.activeSliceCount == 9); // Infinite ocean overlaps all slices.
    assert(frameAll.culledSliceCount == 0);

    // Check texel-grid snapping consistency for small sub-texel camera nudge.
    const float texel0 = frameAll.slices[0].originSpanTexel[3];
    const WaterCascadeFrame frameNudged =
        cascadeMgr.buildFrame(world, Vec3(10.0f + texel0 * 0.1f, 2.0f, -5.0f));
    assert(std::abs(frameNudged.slices[0].originSpanTexel[0] -
                    frameAll.slices[0].originSpanTexel[0]) < 1e-6f);

    // Removing the infinite ocean lets distant camera cull fine slices.
    world.removeBody(oceanId);
    const WaterCascadeFrame frameCulled = cascadeMgr.buildFrame(world, Vec3(200.0f, 5.0f, 200.0f));
    assert(frameCulled.culledSliceCount > 0);

    const WaterClipmapMesh clipmap = WaterCascadeManager::buildClipmapMesh(4, 16, 4.0f);
    assert(!clipmap.vertices.empty());
    assert(!clipmap.indices.empty());
    assert(clipmap.indices.size() % 3 == 0);

    nlohmann::json cascadeOut;
    assert(rtapi::waterCascadeInfo(Vec3(200.0f, 5.0f, 200.0f), cascadeOut).ok);
    assert(cascadeOut["culled_slices"].get<uint32_t>() > 0);

    // 10. Wet sand (W4a-3, mirror of water_shore_field.glsl) & river dual-phase flow
    ShoreSurfInput surfIn;
    surfIn.valid = true;
    surfIn.depth = 0.0f;
    surfIn.sdf = 4.0f;            // 4 m up the beach
    surfIn.breakerHeight = 1.2f;
    surfIn.period = 10.0f;
    surfIn.runup = 1.0f;
    // Under the still level on the sea side: always wet.
    ShoreSurfInput seaIn = surfIn;
    seaIn.sdf = -2.0f;
    const ShoreWetnessSample wetSea = evaluateShoreWetness(seaIn, 0.0f, 0.0f, -0.5f, 0.0f);
    assert(wetSea.moisture == 1.0f && wetSea.film == 1.0f);
    // Far above any run-up: dry.
    const ShoreWetnessSample wetHigh = evaluateShoreWetness(surfIn, 0.0f, 0.0f, 2.5f, 0.0f);
    assert(wetHigh.moisture == 0.0f && wetHigh.film == 0.0f);
    // Low on the beach: never drier than the damp band, and over a few
    // periods the swash covers it at least once (film 1).
    bool covered = false;
    for (int i = 0; i < 64; ++i) {
        surfIn.phase = 0.05f * static_cast<float>(i);
        const ShoreWetnessSample w = evaluateShoreWetness(surfIn, 0.0f, 0.0f, 0.1f, 0.0f);
        assert(w.moisture >= 0.55f - 1e-4f && w.moisture <= 1.0f);
        covered = covered || w.film > 0.99f;
    }
    assert(covered);
    // No surf (calm or no field): nothing.
    ShoreSurfInput calm = surfIn;
    calm.runup = 0.0f;
    assert(evaluateShoreWetness(calm, 0.0f, 0.0f, 0.1f, 0.0f).moisture == 0.0f);

    const WaterRiverPoint rpTop{Vec3(0.0f, 10.0f, 0.0f), Vec3(0.0f), Vec3(0.0f), 4.0f, 1.0f, 8.0f, 4.0f, 1.2f, 0.2f, true};
    const WaterRiverPoint rpBot{Vec3(2.0f, 2.0f, 0.0f), Vec3(0.0f), Vec3(0.0f), 5.0f, 1.5f, 8.0f, 5.0f, 1.4f, 0.3f, true};
    const DualPhaseFlowSample wf = evaluateRiverFlowAndWaterfall(rpTop, rpBot, 0.5f, 1.25, 0.65f, 2.0f);
    assert(wf.isWaterfall);
    assert(wf.mistIntensity > 0.5f);
    assert(wf.foamIntensity > 0.8f);

    // 11. W4b wake registry: scripted wakes ramp in, move, expire.
    {
        clearWakeSources();
        ScriptedWake sw;
        sw.x = 1.0f;
        sw.z = 2.0f;
        sw.radius = 0.5f;
        sw.depth = 0.4f;
        sw.vx = 2.0f;
        sw.durationSeconds = 1.0f;
        sw.rampSeconds = 0.2f;
        const double t0 = WaterWorld::global().timeSeconds();
        const uint64_t wid = addScriptedWake(sw);
        assert((wid >> 56) == static_cast<uint64_t>(WaterWakeKind::Script));
        std::vector<WaterWakeSource> live;
        assert(collectWakeSources(t0 + 0.1, 0.0f, 0.0f, live) == 1);
        assert(std::fabs(live[0].depth - 0.2f) < 1e-4f);         // half way through the ramp
        assert(live[0].depthRate > 0.0f);
        assert(std::fabs(live[0].x - 1.2f) < 1e-4f);             // moved 0.1 s x 2 m/s
        assert(collectWakeSources(t0 + 0.5, 0.0f, 0.0f, live) == 1);
        assert(std::fabs(live[0].depth - 0.4f) < 1e-4f && live[0].depthRate == 0.0f);
        assert(collectWakeSources(t0 + 0.5, 500.0f, 0.0f, live) == 0); // outside the window
        assert(collectWakeSources(t0 + 1.5, 0.0f, 0.0f, live) == 0);   // expired
        assert(registeredWakeSources() == 0);
        assert(rainRingIntensity(0.0f) == 0.0f && rainRingIntensity(50.0f) > 0.99f);
    }

    // 12. Underwater camera submersion, meniscus, exit hook & audio low-pass
    const UnderwaterCameraState underState =
        evaluateUnderwaterCameraState(world, Vec3(25.0f, 1.0f, 0.0f), 0.1f, false);
    assert(underState.isSubmerged);
    assert(underState.justEnteredWater);
    assert(underState.audioLowPassHz < 1000.0f);

    const UnderwaterCameraState exitState =
        evaluateUnderwaterCameraState(world, Vec3(25.0f, 12.0f, 0.0f), 0.1f, true);
    assert(!exitState.isSubmerged);
    assert(exitState.justExitedWater);
    assert(exitState.audioLowPassHz == 20000.0f);

    const GpuWaterUnderwaterPush uwPush =
        packUnderwaterPushConstants(underState, 1920.0f, 1080.0f, 0.1f, 1000.0f, 42.5);
    assert(uwPush.depthNearFarTimeSub[3] > 0.99f);

    // 13. Shore SDF / depth / normal baking from sloped beach heightmap
    ShoreFieldDesc sfDesc;
    sfDesc.width = 16;
    sfDesc.height = 16;
    sfDesc.worldOriginX = 0.0f;
    sfDesc.worldOriginZ = 0.0f;
    sfDesc.worldSizeX = 30.0f;
    sfDesc.worldSizeZ = 30.0f;
    sfDesc.waterElevation = 0.0f;
    std::vector<float> beach(sfDesc.width * sfDesc.height, 0.0f);
    for (uint32_t z = 0; z < sfDesc.height; ++z) {
        for (uint32_t x = 0; x < sfDesc.width; ++x) {
            // West (x=0) = land (+4m), East (x=15) = sea (-4m)
            beach[z * sfDesc.width + x] = 4.0f - (static_cast<float>(x) / 15.0f) * 8.0f;
        }
    }
    const ShoreFieldData sf = buildShoreFieldFromHeightmap(beach.data(), sfDesc);
    assert(sf.valid());
    const ShoreFieldSample landSample = sf.sampleWorld(2.0f, 15.0f);
    const ShoreFieldSample seaSample = sf.sampleWorld(28.0f, 15.0f);
    assert(landSample.signedDistance > 0.0f && landSample.depth == 0.0f);
    assert(seaSample.signedDistance < 0.0f && seaSample.depth > 2.0f);
    assert(landSample.shoreNormalX > 0.5f || seaSample.shoreNormalX > 0.5f); // points toward +X sea
    assert(sf.packRgba32f().size() == static_cast<size_t>(16 * 16 * 4));

    // 14. River ribbon mesh, waterfall detection & plunge-pool emission
    WaterBody wfRiver;
    wfRiver.name = "CascadeFalls";
    wfRiver.kind = WaterBodyKind::River;
    wfRiver.waterfallThresholdSlope = 0.65f;
    wfRiver.riverPoints.push_back(WaterRiverPoint{Vec3(0.0f, 12.0f, 0.0f), Vec3(0.0f), Vec3(0.0f), 6.0f, 1.5f, 10.0f, 2.0f, 0.4f, 0.1f, true});
    wfRiver.riverPoints.push_back(WaterRiverPoint{Vec3(20.0f, 11.0f, 0.0f), Vec3(0.0f), Vec3(0.0f), 6.0f, 1.5f, 10.0f, 2.5f, 0.5f, 0.2f, true});
    wfRiver.riverPoints.push_back(WaterRiverPoint{Vec3(23.0f, 1.0f, 0.0f), Vec3(0.0f), Vec3(0.0f), 8.0f, 2.0f, 10.0f, 6.0f, 1.6f, 0.9f, true});
    wfRiver.riverPoints.push_back(WaterRiverPoint{Vec3(45.0f, 0.5f, 0.0f), Vec3(0.0f), Vec3(0.0f), 10.0f, 2.5f, 10.0f, 2.0f, 0.3f, 0.3f, true});
    const auto wfCurve = buildRiverCurve(wfRiver);
    const WaterRiverMeshData riverMesh = buildRiverRibbonMesh(wfCurve);
    assert(riverMesh.valid());
    assert(riverMesh.indices.size() % 3 == 0);
    assert(riverMesh.totalLengthMeters > 40.0f);
    assert(wfCurve.falls.size() == 1);

    // 15. WaterInteractionQueue ShoreField & API parity
    WaterInteractionQueue& iq = WaterInteractionQueue::global();
    iq.setShoreField(sf);
    nlohmann::json shoreOut;
    assert(rtapi::waterShoreStatus(nlohmann::json::object(), shoreOut).ok);
    assert(shoreOut["has_field"].get<bool>());
    assert(shoreOut["width"].get<uint32_t>() == 16);

    // 16. W1 wave sets: one sea for GPU and CPU.
    {
        // 16a. Integer-seeded h0: 64^2 and 128^2 share every mode they both hold.
        WaterWaveSetKey key;
        key.waves.windSpeedMps = 12.0f;
        key.waves.fetchKm = 300.0f;
        key.depthMeters = 40.0f;
        std::vector<WaterH0Texel> g64(64 * 64), g128(128 * 128);
        for (uint32_t c = 0; c < kWaterSpectrumCascades; ++c) {
            buildWaterH0Grid(key, c, 64, g64.data());
            buildWaterH0Grid(key, c, 128, g128.data());
            for (int iy = -31; iy <= 31; ++iy) {
                for (int ix = -31; ix <= 31; ++ix) {
                    const WaterH0Texel& a64 = g64[((iy + 64) % 64) * 64 + (ix + 64) % 64];
                    const WaterH0Texel& a128 = g128[((iy + 128) % 128) * 128 + (ix + 128) % 128];
                    assert(a64.re == a128.re && a64.im == a128.im && a64.cycles == a128.cycles);
                }
            }
        }
        // Different seed -> different phases, same energy.
        WaterWaveSetKey other = key;
        other.waves.seed = 7;
        std::vector<WaterH0Texel> o128(128 * 128);
        buildWaterH0Grid(other, 2, 128, o128.data());
        buildWaterH0Grid(key, 2, 128, g128.data());
        double e1 = 0.0, e2 = 0.0, diff = 0.0;
        for (size_t i = 0; i < g128.size(); ++i) {
            e1 += g128[i].re * g128[i].re + g128[i].im * g128[i].im;
            e2 += o128[i].re * o128[i].re + o128[i].im * o128[i].im;
            diff += std::abs(g128[i].re - o128[i].re);
        }
        assert(std::abs(e1 - e2) < 1e-6 * e1 && diff > 0.0);

        // 16b. Sets: equal waves share, different waves split, overflow is reported.
        WaterWorld w;
        uint64_t ids[6] = {};
        for (int i = 0; i < 6; ++i) {
            WaterBody lake;
            lake.name = "lake" + std::to_string(i);
            lake.kind = WaterBodyKind::Lake;
            lake.boundsMin = Vec3(i * 100.0f, -10.0f, 0.0f);
            lake.boundsMax = Vec3(i * 100.0f + 50.0f, 1.0f, 50.0f);
            lake.defaultDepth = 8.0f;
            lake.waves.windSpeedMps = (i == 1) ? 4.0f : 4.0f + static_cast<float>(i);
            assert(w.createBody(lake, ids[i]).ok);
        }
        // lake0 = 4 m/s, lake1 = 4 m/s (shares), lakes 2..5 = 6..9 m/s
        const auto table = buildWaterWaveSets(w);
        assert(table->setForBody(ids[0]) == table->setForBody(ids[1]));
        assert(table->sets.size() == kWaterMaxWaveSets);
        const size_t expectedOverflow = 5 - kWaterMaxWaveSets;
        assert(table->overflowBodies.size() == expectedOverflow);
        if (expectedOverflow > 0) assert(table->setForBody(table->overflowBodies[0]) == 0);

        // 16c. CPU query modes vs the full mode sum of cascades 1..3 (what a
        //      128^2 GPU FFT of those cascades gives at the same rest point).
        WaterWorld sea;
        WaterBody ocean;
        ocean.name = "sea";
        ocean.kind = WaterBodyKind::Ocean;
        ocean.isInfinite = true;
        ocean.defaultDepth = 60.0f;
        ocean.waves.windSpeedMps = 15.0f;
        ocean.waves.fetchKm = 400.0f;
        ocean.waves.swellHm0Meters = 1.5f;
        ocean.waves.swellPeriodSeconds = 13.0f;
        ocean.waves.swellDirectionRad = 0.6f;
        uint64_t seaId = 0;
        assert(sea.createBody(ocean, seaId).ok);
        const auto seaSets = buildWaterWaveSets(sea);
        const WaterWaveSet& set = seaSets->sets.at(0);
        assert(set.modeVarianceKept > 0.998);
        std::vector<std::vector<WaterH0Texel>> full(kWaterSpectrumCascades,
                                                    std::vector<WaterH0Texel>(128 * 128));
        for (uint32_t c = 1; c < kWaterSpectrumCascades; ++c) {
            buildWaterH0Grid(set.key, c, 128, full[c].data());
        }
        const double hm0 = set.stats.hm0Grid;
        const double t = 1234.5;
        const double loopT = waterWaveLoopTime(t, set.key.waves.timeScale);
        uint32_t rng = 12345u;
        auto rnd = [&rng]() { rng = rng * 1664525u + 1013904223u; return (rng >> 8) / 16777216.0; };
        double maxErr = 0.0;
        for (int p = 0; p < 256; ++p) {
            const double x = (rnd() - 0.5) * 2000.0;
            const double z = (rnd() - 0.5) * 2000.0;
            double ref = 0.0;
            for (uint32_t c = 1; c < kWaterSpectrumCascades; ++c) {
                const double dk = 6.283185307179586 / kWaterCascadeBands[c].patchSizeMeters;
                for (int y = 0; y < 128; ++y) {
                    const int iy = (y <= 64) ? y : y - 128;
                    for (int xi = 0; xi < 128; ++xi) {
                        const WaterH0Texel& h = full[c][y * 128 + xi];
                        if (h.re == 0.0f && h.im == 0.0f) continue;
                        const int ix = (xi <= 64) ? xi : xi - 128;
                        const double tp = h.cycles * (loopT / kWaterLoopSeconds);
                        const double th = ix * dk * x + iy * dk * z -
                                          6.283185307179586 * (tp - std::floor(tp));
                        ref += 2.0 * (h.re * std::cos(th) - h.im * std::sin(th));
                    }
                }
            }
            WaterWaveEval e;
            evaluateWaveSetAtRest(set, x, z, loopT, e);
            maxErr = (std::max)(maxErr, std::abs(e.height - ref));
        }
        std::cout << "W1 CPU modes " << set.modes.size() << " kept " << set.modeVarianceKept
                  << " max |cpu - full| " << maxErr << " m of Hm0 " << hm0 << " m" << std::endl;
        assert(maxErr < 0.03 * hm0);

        // 16d. Horizontal inversion lands on the requested point.
        const WaterWaveSurface surf = sampleWaveSetSurface(set, 37.0, -81.0, sea.timeSeconds());
        assert(surf.residualMeters < 0.02);
        const WaterQuerySample qs = queryWaterAt(sea, Vec3(37.0f, -50.0f, -81.0f));
        assert(qs.valid && qs.waveSet == 0 && std::abs(qs.waveHeight - surf.height) < 1e-4);
        std::vector<Vec3> pts = {Vec3(37.0f, -50.0f, -81.0f), Vec3(1.0f, 0.0f, 2.0f)};
        std::vector<WaterQuerySample> batch;
        queryWaterBatch(sea, pts, batch);
        assert(batch.size() == 2 && batch[0].waveHeight == qs.waveHeight);

        {
            const auto t0 = std::chrono::steady_clock::now();
            double sink = 0.0;
            const WaterWaveSetSampler sampler(set, t);
            for (int i = 0; i < 200; ++i) {
                sink += sampler.sample(i * 3.1, i * -1.7).height;
            }
            const double us = std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - t0).count() / 200.0;
            const auto t1 = std::chrono::steady_clock::now();
            const WaterWaveSetSampler fresh(set, t + 1.0);
            const double buildUs = std::chrono::duration<double, std::micro>(
                                       std::chrono::steady_clock::now() - t1).count();
            std::cout << "W1 query cost " << us << " us/point + " << buildUs
                      << " us per (set, time) (" << set.modes.size() << " modes) sink "
                      << sink + fresh.set().modes.size() << std::endl;
        }

        // 16e. Swell adds its own Hm0 (deep water, almost no wind).
        WaterWaveSpectrumDesc swellOnly;
        swellOnly.windSpeedMps = 0.5f;
        swellOnly.fetchKm = 1.0f;
        swellOnly.swellHm0Meters = 2.0f;
        swellOnly.swellPeriodSeconds = 12.0f;
        const WaterSpectrumStats ss = computeWaterSpectrumStats(swellOnly, 500.0f, 128u);
        std::cout << "W1 swell-only Hm0 " << ss.hm0Spectrum << " grid " << ss.hm0Grid
                  << " lambda " << ss.swellWavelengthMeters << std::endl;
        assert(std::abs(ss.hm0Spectrum - 2.0) < 0.1);
        assert(ss.hm0Grid > 1.6 && ss.hm0Grid < 2.1);
        assert(std::abs(ss.swellWavelengthMeters - 9.81 * 144.0 / 6.283185307179586) < 5.0);

        // 16f. frequency_scale is gone; seed is an integer in [0, 2^32).
        assert(!sea.updateBody(seaId, {{"waves", {{"frequency_scale", 1.0}}}}).ok);
        assert(sea.updateBody(seaId, {{"waves", {{"seed", 42}}}}).ok);
        assert(sea.findBody(seaId)->waves.seed == 42u);
        assert(!sea.updateBody(seaId, {{"waves", {{"seed", -1}}}}).ok);
        assert(buildWaterWaveSets(sea)->sets[0].contentHash != set.contentHash);
        nlohmann::json v5 = sea.serializeJson();
        v5["version"] = 5;
        for (auto& b : v5["bodies"]) {
            if (b.contains("waves")) b["waves"]["frequency_scale"] = 1.0;
        }
        WaterWorld reloaded;
        assert(reloaded.deserializeJson(v5).ok);
    }

    std::cout << "water_v4_core_test: ALL PASSED\n";
    return 0;
}
