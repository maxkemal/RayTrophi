// Standalone offline verification test for Water V4 core module.
// Build & run (MSVC):
//   cl /std:c++17 /EHsc /UNDEBUG /I RayTrophiStudio/source/include
//      tests/water_v4_core_test.cpp
//      RayTrophiStudio/source/src/Water/WaterWorld.cpp
//      RayTrophiStudio/source/src/Water/WaterQuery.cpp
//      RayTrophiStudio/source/src/Water/WaterCascadeManager.cpp
//      RayTrophiStudio/source/src/Water/WaterInteractionQueue.cpp
//      RayTrophiStudio/source/src/Water/WaterPhysicsBridge.cpp
//      RayTrophiStudio/source/src/Water/WaterRiverMesh.cpp
//      RayTrophiStudio/source/src/Water/WaterShoreField.cpp
//      RayTrophiStudio/source/src/Water/WaterShoreline.cpp
//      RayTrophiStudio/source/src/Water/WaterUnderwater.cpp
//      RayTrophiStudio/source/src/Water/WaterSpectrum.cpp
//      RayTrophiStudio/source/src/Api/RtApiWater.cpp
//      /Fe:water_v4_core_test.exe && water_v4_core_test.exe

#include "Api/RtApiWater.h"
#include "Water/WaterCascadeManager.h"
#include "Water/WaterInteractionQueue.h"
#include "Water/WaterPhysicsBridge.h"
#include "Water/WaterQuery.h"
#include "Water/WaterRiverMesh.h"
#include "Water/WaterShoreField.h"
#include "Water/WaterShoreline.h"
#include "Water/WaterSpectrum.h"
#include "Water/WaterUnderwater.h"
#include "Water/WaterWorld.h"

#include <cassert>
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

    // 10. Shoreline wetness & river dual-phase flow / waterfall detection
    const ShorelineWetnessSample wetBelow = evaluateShorelineWetness(1.0f, 0.2f, 0.8f, 0.5f);
    assert(wetBelow.wetness == 1.0f);
    assert(wetBelow.albedoDarkening < 0.7f);
    assert(wetBelow.roughnessScale < 0.4f);

    const ShorelineWetnessSample wetDry = evaluateShorelineWetness(1.0f, 0.2f, 2.5f, 0.5f);
    assert(wetDry.wetness == 0.0f);
    assert(wetDry.albedoDarkening == 1.0f);

    const WaterRiverPoint rpTop{Vec3(0.0f, 10.0f, 0.0f), Vec3(0.0f), Vec3(0.0f), 4.0f, 1.0f, 8.0f, 4.0f, 1.2f, 0.2f, true};
    const WaterRiverPoint rpBot{Vec3(2.0f, 2.0f, 0.0f), Vec3(0.0f), Vec3(0.0f), 5.0f, 1.5f, 8.0f, 5.0f, 1.4f, 0.3f, true};
    const DualPhaseFlowSample wf = evaluateRiverFlowAndWaterfall(rpTop, rpBot, 0.5f, 1.25, 0.65f, 2.0f);
    assert(wf.isWaterfall);
    assert(wf.mistIntensity > 0.5f);
    assert(wf.foamIntensity > 0.8f);

    // 11. Multi-point buoyancy, river current drag, wake impulses, splash & clip exclusion
    std::vector<WaterBuoyancyPoint> hull;
    hull.push_back(WaterBuoyancyPoint{Vec3(25.0f, 3.8f, 0.0f), Vec3(0.0f, -4.5f, 0.0f), 0.6f, 0.5f, 1.0f, false});
    const WaterBuoyancyResult buoy = evaluateBodyBuoyancy(world, Vec3(25.0f, 4.0f, 0.0f), hull);
    assert(buoy.valid);
    assert(buoy.anySubmerged);
    assert(buoy.totalForce.y > 0.0f);          // Archimedean lift
    assert(buoy.totalForce.x > 0.0f);          // River current downstream drag
    assert(!buoy.splashEvents.empty());        // High-speed entry splash

    std::vector<WaterBuoyancyPoint> clippedHull;
    clippedHull.push_back(WaterBuoyancyPoint{Vec3(103.0f, -1.0f, 102.0f), Vec3(0.0f), 0.5f, 0.5f, 1.0f, false});
    const WaterBuoyancyResult clipBuoy = evaluateBodyBuoyancy(world, Vec3(103.0f, -1.0f, 102.0f), clippedHull);
    assert(!clipBuoy.anySubmerged);
    assert(clipBuoy.totalForce.y == 0.0f);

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

    // 13. Shore SDF / depth / normal / wetness baking from sloped beach heightmap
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
    const WaterRiverMeshData riverMesh = buildRiverRibbonMesh(wfRiver);
    assert(riverMesh.valid());
    assert(riverMesh.indices.size() % 3 == 0);
    assert(riverMesh.totalLengthMeters > 40.0f);
    assert(!riverMesh.plungePools.empty());

    // 15. WaterInteractionQueue wake impulse / splash / ShoreField & API parity
    WaterInteractionQueue& iq = WaterInteractionQueue::global();
    iq.clearEvents();
    nlohmann::json wakeOut;
    assert(rtapi::waterWakeImpulse(Vec3(0.0f, 0.0f, 0.0f), 2.5f, 0.8f, wakeOut).ok);
    assert(wakeOut["queued"].get<bool>());
    assert(iq.pendingWakeCount() == 1);
    std::vector<WaterWakeImpulse> drainedWakes;
    assert(iq.drainWakeImpulses(drainedWakes) == 1);
    std::vector<float> wakeGrid(32 * 32, 0.0f);
    WaterInteractionQueue::rasterizeWakeImpulses(
        drainedWakes.data(), drainedWakes.size(), 0.0f, 0.0f, 16.0f, 32, wakeGrid.data());
    assert(wakeGrid[16 * 32 + 16] > 0.5f);
    iq.setShoreField(sf);
    nlohmann::json shoreOut;
    assert(rtapi::waterShoreStatus(shoreOut).ok);
    assert(shoreOut["has_field"].get<bool>());
    assert(shoreOut["width"].get<uint32_t>() == 16);

    std::cout << "water_v4_core_test: ALL PASSED\n";
    return 0;
}
