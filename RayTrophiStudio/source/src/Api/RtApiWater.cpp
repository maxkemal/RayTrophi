#include "Api/RtApiWater.h"

#include "Water/WaterCascadeManager.h"
#include "Water/WaterInteractionQueue.h"
#include "Water/WaterQuery.h"
#include "Water/WaterRtSurface.h"
#include "Water/WaterShoreBake.h"
#include "Water/WaterShoreField.h"
#include "RtApiInternal.h"
#include "scene_data.h"
#include "Water/WaterVulkanRenderer.h"
#include "Water/WaterSpectrum.h"
#include "Water/WaterWaveSet.h"
#include "Water/WaterWorld.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace rtapi {

namespace {

using json = nlohmann::json;

Result failWith(const Water::WaterError& err, json& out) {
    out = json::object();
    if (!err.code.empty()) {
        out["code"] = err.code;
    }
    if (!err.field.empty()) {
        out["field"] = err.field;
    }
    return Result::fail(err.message.empty() ? "water operation failed" : err.message);
}

bool resolveBodyId(const Water::WaterWorld& world,
                   const json& params,
                   uint64_t& outId,
                   Water::WaterError& outErr) {
    if (!params.is_object()) {
        outErr = Water::WaterError::fail("invalid_parameter", "params", "expected JSON object");
        return false;
    }
    if (params.contains("id")) {
        if (!params["id"].is_number_unsigned() && !params["id"].is_number_integer()) {
            outErr = Water::WaterError::fail("invalid_parameter", "id", "expected integer id");
            return false;
        }
        const int64_t rawId = params["id"].get<int64_t>();
        if (rawId <= 0) {
            outErr = Water::WaterError::fail("invalid_parameter", "id", "id must be > 0");
            return false;
        }
        outId = static_cast<uint64_t>(rawId);
        return true;
    }
    if (params.contains("name") && params["name"].is_string()) {
        const Water::WaterBody* body = world.findBodyByName(params["name"].get<std::string>());
        if (!body) {
            outErr = Water::WaterError::fail("not_found", "name", "water body not found");
            return false;
        }
        outId = body->id;
        return true;
    }
    outErr = Water::WaterError::fail("invalid_parameter", "id", "missing id or name");
    return false;
}

template <size_t N>
json cascadeArray(const std::array<double, N>& a) {
    json j = json::array();
    for (double v : a) j.push_back(v);
    return j;
}

// Read-only derived sea state, reported next to (never stored in) a body.
// ★ This is the number to check after a parameter change: "a bit calm" in the
//   viewport is a measurement problem until hm0_m says what was asked for.
json derivedSeaState(const Water::WaterBody& body) {
    if (body.kind == Water::WaterBodyKind::Volume) {
        return json::object();
    }
    const Water::WaterSpectrumStats st =
        Water::computeWaterSpectrumStats(body.waves, body.defaultDepth, 128u);
    json d = {
        {"hm0_m", st.hm0Spectrum},
        {"hm0_grid_m", st.hm0Grid},
        {"cascade_sigma_m", cascadeArray(st.cascadeSigma)},
        // Capillary/detail band (lambda < 4.5 m): drawn by the GPU, NOT in the
        // CPU wave query - the query's expected error floor.
        {"fine_band_sigma_m", st.cascadeSigma[0]},
        {"peak_period_s", st.peakPeriodSeconds},
        {"peak_wavelength_m", st.peakWavelengthMeters},
        {"swell_wavelength_m", st.swellWavelengthMeters},
        {"grid_resolution", 128}
    };
    const auto sets = Water::acquireWaterWaveSets(Water::WaterWorld::global());
    const Water::WaterWaveSet* set = sets->setFor(body.id);
    d["wave_set"] = set ? static_cast<int>(set->index) : -1;
    if (set) {
        d["wave_set_shared_with"] = set->bodyIds;
        d["wave_set_overflow"] = std::find(sets->overflowBodies.begin(), sets->overflowBodies.end(),
                                           body.id) != sets->overflowBodies.end();
        d["query_modes"] = set->modes.size();
        d["query_variance_kept"] = set->modeVarianceKept;
    }
    return d;
}

json bodyWithDerived(const Water::WaterBody& body) {
    json j = Water::WaterWorld::bodyToJson(body);
    j["derived"] = derivedSeaState(body);
    return j;
}

} // namespace

Result waterStatus(json& out) {
    const Water::WaterWorld& world = Water::WaterWorld::global();
    const Water::WaterCascadeConfig& cfg = world.cascadeConfig();
    out = {
        {"version", 4},
        {"file_version", Water::kWaterFileVersion},
        {"body_count", world.bodies().size()},
        {"time_mode", Water::waterTimeModeToString(world.timeMode())},
        {"time_seconds", world.timeSeconds()},
        {"layout_version", world.layoutVersion()},
        {"cascade", {
            {"slice_count", cfg.sliceCount},
            {"base_scale_meters", cfg.baseScaleMeters},
            {"resolution", cfg.resolution},
            {"quality_tier", Water::waterQualityTierToString(cfg.qualityTier)}
        }}
    };
    // W1 wave sets and the renderer limits (K12: nothing past a limit is
    // dropped silently any more - it is listed here and logged).
    const auto sets = Water::acquireWaterWaveSets(world);
    json setsJson = json::array();
    for (const Water::WaterWaveSet& set : sets->sets) {
        setsJson.push_back({
            {"index", set.index},
            {"body_ids", set.bodyIds},
            {"hm0_grid_m", set.stats.hm0Grid},
            {"query_modes", set.modes.size()},
            {"query_variance_kept", set.modeVarianceKept}
        });
    }
    std::vector<uint64_t> undrawn;
    std::vector<uint64_t> uncarved;
    uint32_t drawn = 0;
    uint32_t clips = 0;
    for (const Water::WaterBody& b : world.bodies()) {
        if (!b.enabled) continue;
        if (b.kind == Water::WaterBodyKind::Volume) {
            if (b.volumeMode == Water::WaterVolumeMode::Clip) {
                if (clips < Water::kWaterMaxClipVolumes) ++clips; else uncarved.push_back(b.id);
            }
            continue;
        }
        if (drawn < Water::kWaterMaxDrawnBodies) ++drawn; else undrawn.push_back(b.id);
    }
    out["wave_sets"] = {
        {"max_sets", Water::kWaterMaxWaveSets},
        {"cascades", Water::kWaterSpectrumCascades},
        {"sets", std::move(setsJson)},
        {"overflow_body_ids", sets->overflowBodies}
    };
    out["limits"] = {
        {"max_drawn_bodies", Water::kWaterMaxDrawnBodies},
        {"max_clip_volumes", Water::kWaterMaxClipVolumes},
        {"undrawn_body_ids", undrawn},
        {"uncarved_clip_ids", uncarved}
    };
    // W2a: what the raster water was last lit by. source "ibl" = the
    // prefiltered environment RayFusion surfaces read; "fallback" = that IBL
    // was not ready (the sea then ignores the sky's colour); "none" = no frame
    // drawn with water yet.
    const Water::WaterSkyLighting sky = Water::lastRasterWaterSky();
    out["raster_sky"] = {
        {"source", sky.source ? sky.source : "none"},
        {"sun_dir", {sky.sunDir.x, sky.sunDir.y, sky.sunDir.z}},
        {"sun_radiance", {sky.sunRadiance.x, sky.sunRadiance.y, sky.sunRadiance.z}},
        {"env_intensity", sky.envIntensity},
        {"fallback_sky", {sky.fallbackSky.x, sky.fallbackSky.y, sky.fallbackSky.z}}
    };
    return Result::success();
}

Result waterList(json& out) {
    const Water::WaterWorld& world = Water::WaterWorld::global();
    json items = json::array();
    for (const Water::WaterBody& body : world.bodies()) {
        items.push_back(bodyWithDerived(body));
    }
    out = {
        {"layout_version", world.layoutVersion()},
        {"count", items.size()},
        {"bodies", std::move(items)}
    };
    return Result::success();
}

Result waterGet(const json& params, json& out) {
    const Water::WaterWorld& world = Water::WaterWorld::global();
    uint64_t id = 0;
    Water::WaterError err;
    if (!resolveBodyId(world, params, id, err)) {
        return failWith(err, out);
    }
    const Water::WaterBody* body = world.findBody(id);
    if (!body) {
        return failWith(Water::WaterError::fail("not_found", "id", "water body not found"), out);
    }
    out = {
        {"layout_version", world.layoutVersion()},
        {"body", bodyWithDerived(*body)}
    };
    return Result::success();
}

Result waterCreate(const json& spec, json& out) {
    Water::WaterBody body;
    const Water::WaterError parseErr = Water::WaterWorld::bodyFromJson(spec, body);
    if (!parseErr.ok) {
        return failWith(parseErr, out);
    }
    Water::WaterWorld& world = Water::WaterWorld::global();
    uint64_t id = 0;
    const Water::WaterError createErr = world.createBody(body, id);
    if (!createErr.ok) {
        return failWith(createErr, out);
    }
    const Water::WaterBody* created = world.findBody(id);
    out = {
        {"layout_version", world.layoutVersion()},
        {"body", created ? bodyWithDerived(*created) : json::object()}
    };
    return Result::success();
}

Result waterUpdate(const json& params, json& out) {
    Water::WaterWorld& world = Water::WaterWorld::global();
    uint64_t id = 0;
    Water::WaterError err;
    if (!resolveBodyId(world, params, id, err)) {
        return failWith(err, out);
    }
    const json& patch = params.contains("patch") ? params["patch"] : params;
    const Water::WaterError updateErr = world.updateBody(id, patch);
    if (!updateErr.ok) {
        return failWith(updateErr, out);
    }
    const Water::WaterBody* updated = world.findBody(id);
    out = {
        {"layout_version", world.layoutVersion()},
        {"body", updated ? bodyWithDerived(*updated) : json::object()}
    };
    return Result::success();
}

Result waterRemove(const json& params, json& out) {
    Water::WaterWorld& world = Water::WaterWorld::global();
    uint64_t id = 0;
    Water::WaterError err;
    if (!resolveBodyId(world, params, id, err)) {
        return failWith(err, out);
    }
    const Water::WaterError remErr = world.removeBody(id);
    if (!remErr.ok) {
        return failWith(remErr, out);
    }
    out = {
        {"removed_id", id},
        {"layout_version", world.layoutVersion()}
    };
    return Result::success();
}

Result waterSetPreset(const json& params, json& out) {
    Water::WaterWorld& world = Water::WaterWorld::global();
    uint64_t id = 0;
    Water::WaterError err;
    if (!resolveBodyId(world, params, id, err)) {
        return failWith(err, out);
    }
    if (!params.contains("preset") || !params["preset"].is_string()) {
        return failWith(Water::WaterError::fail("invalid_parameter", "preset",
                                                "expected preset string"), out);
    }
    Water::WaterPreset preset = Water::WaterPreset::Custom;
    if (!Water::parseWaterPreset(params["preset"].get<std::string>(), preset)) {
        return failWith(Water::WaterError::fail("invalid_parameter", "preset",
                                                "unknown water preset"), out);
    }
    const Water::WaterError setErr = world.setBodyPreset(id, preset);
    if (!setErr.ok) {
        return failWith(setErr, out);
    }
    const Water::WaterBody* updated = world.findBody(id);
    out = {
        {"layout_version", world.layoutVersion()},
        {"body", updated ? bodyWithDerived(*updated) : json::object()}
    };
    return Result::success();
}

Result waterSetCascade(const json& params, json& out) {
    if (!params.is_object()) {
        return failWith(Water::WaterError::fail("invalid_parameter", "params",
                                                "expected JSON object"), out);
    }
    Water::WaterWorld& world = Water::WaterWorld::global();
    Water::WaterCascadeConfig cfg = world.cascadeConfig();
    if (params.contains("slice_count")) {
        if (!params["slice_count"].is_number_integer()) {
            return failWith(Water::WaterError::fail("invalid_parameter", "slice_count",
                                                    "expected integer"), out);
        }
        cfg.sliceCount = params["slice_count"].get<int>();
    }
    if (params.contains("base_scale_meters")) {
        if (!params["base_scale_meters"].is_number()) {
            return failWith(Water::WaterError::fail("invalid_parameter", "base_scale_meters",
                                                    "expected number"), out);
        }
        cfg.baseScaleMeters = params["base_scale_meters"].get<float>();
    }
    if (params.contains("resolution")) {
        if (!params["resolution"].is_number_integer()) {
            return failWith(Water::WaterError::fail("invalid_parameter", "resolution",
                                                    "expected integer"), out);
        }
        cfg.resolution = params["resolution"].get<int>();
    }
    if (params.contains("quality_tier")) {
        if (!params["quality_tier"].is_string() ||
            !Water::parseWaterQualityTier(params["quality_tier"].get<std::string>(),
                                          cfg.qualityTier)) {
            return failWith(Water::WaterError::fail("invalid_parameter", "quality_tier",
                                                    "expected cinematic_rt, game_raster, or mobile"),
                            out);
        }
    }
    const Water::WaterError err = world.setCascadeConfig(cfg);
    if (!err.ok) {
        return failWith(err, out);
    }
    return waterStatus(out);
}

Result waterSetTime(const json& params, json& out) {
    if (!params.is_object()) {
        return failWith(Water::WaterError::fail("invalid_parameter", "params",
                                                "expected JSON object"), out);
    }
    Water::WaterWorld& world = Water::WaterWorld::global();
    if (params.contains("time_mode")) {
        Water::WaterTimeMode mode = world.timeMode();
        if (!params["time_mode"].is_string() ||
            !Water::parseWaterTimeMode(params["time_mode"].get<std::string>(), mode)) {
            return failWith(Water::WaterError::fail("invalid_parameter", "time_mode",
                                                    "expected realtime, timeline, or static"),
                            out);
        }
        world.setTimeMode(mode);
    }
    // ★ In Timeline mode the timeline frame owns the clock and overwrites any
    //   value set here on the next frame. Accepting it would "work" for one
    //   frame and then silently snap back, so it is refused instead.
    const bool setsTime = params.contains("time_seconds") || params.contains("advance_seconds");
    if (setsTime && world.timeMode() == Water::WaterTimeMode::Timeline) {
        return failWith(Water::WaterError::fail(
                            "invalid_state", "time_mode",
                            "timeline mode: water time follows the timeline frame (frame / fps); "
                            "set time_mode to static or realtime to set time directly"),
                        out);
    }
    if (params.contains("time_seconds")) {
        if (!params["time_seconds"].is_number()) {
            return failWith(Water::WaterError::fail("invalid_parameter", "time_seconds",
                                                    "expected number"), out);
        }
        world.setTimeSeconds(params["time_seconds"].get<double>());
    }
    if (params.contains("advance_seconds")) {
        if (!params["advance_seconds"].is_number()) {
            return failWith(Water::WaterError::fail("invalid_parameter", "advance_seconds",
                                                    "expected number"), out);
        }
        // An explicit step: valid in Static (frame-stepping a frozen sea) and
        // in Realtime (on top of wall time).
        world.setTimeSeconds(world.timeSeconds() + params["advance_seconds"].get<double>());
    }
    return waterStatus(out);
}

Result waterQuery(const Vec3& worldPos,
                  uint64_t expectedLayoutVersion,
                  bool includeWaves,
                  bool respectClipVolumes,
                  json& out) {
    const Water::WaterWorld& world = Water::WaterWorld::global();
    Water::WaterQueryOptions opts;
    opts.expectedLayoutVersion = expectedLayoutVersion;
    opts.includeWaves = includeWaves;
    opts.respectClipVolumes = respectClipVolumes;
    const Water::WaterQuerySample s = Water::queryWaterAt(world, worldPos, opts);
    out = {
        {"valid", s.valid},
        {"layout_mismatch", s.layoutMismatch},
        {"layout_version", world.layoutVersion()},
        {"submerged", s.submerged},
        {"clipped", s.clipped},
        {"body_id", s.bodyId},
        {"body_kind", Water::waterBodyKindToString(s.bodyKind)},
        {"surface_elevation", s.surfaceElevation},
        {"wave_height", s.waveHeight},
        {"wave_set", s.waveSet},
        {"height", s.height},
        {"depth", s.depth},
        {"foam", s.foam},
        {"normal", {s.normal.x, s.normal.y, s.normal.z}},
        {"flow_velocity", {s.flowVelocity.x, s.flowVelocity.y, s.flowVelocity.z}}
    };
    return Result::success();
}

Result waterQueryBatch(const json& params, json& out) {
    if (!params.is_object() || !params.contains("points") || !params["points"].is_array()) {
        return failWith(Water::WaterError::fail("invalid_parameter", "points",
                                                "expected points: [[x, y, z], ...]"), out);
    }
    const json& pts = params["points"];
    if (pts.size() > 4096) {
        return failWith(Water::WaterError::fail("invalid_parameter", "points",
                                                "at most 4096 points per call"), out);
    }
    std::vector<Vec3> positions;
    positions.reserve(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
        const json& p = pts[i];
        if (!p.is_array() || p.size() != 3 || !p[0].is_number() || !p[1].is_number() ||
            !p[2].is_number()) {
            return failWith(Water::WaterError::fail("invalid_parameter",
                                                    "points[" + std::to_string(i) + "]",
                                                    "expected [x, y, z]"), out);
        }
        positions.emplace_back(p[0].get<float>(), p[1].get<float>(), p[2].get<float>());
    }
    const Water::WaterWorld& world = Water::WaterWorld::global();
    Water::WaterQueryOptions opts;
    if (params.contains("expected_layout_version")) {
        if (!params["expected_layout_version"].is_number_unsigned()) {
            return failWith(Water::WaterError::fail("invalid_parameter", "expected_layout_version",
                                                    "expected unsigned integer"), out);
        }
        opts.expectedLayoutVersion = params["expected_layout_version"].get<uint64_t>();
    }
    if (params.contains("include_waves") && !params["include_waves"].is_boolean()) {
        return failWith(Water::WaterError::fail("invalid_parameter", "include_waves",
                                                "expected bool"), out);
    }
    if (params.contains("respect_clip_volumes") && !params["respect_clip_volumes"].is_boolean()) {
        return failWith(Water::WaterError::fail("invalid_parameter", "respect_clip_volumes",
                                                "expected bool"), out);
    }
    opts.includeWaves = params.value("include_waves", true);
    opts.respectClipVolumes = params.value("respect_clip_volumes", true);
    std::vector<Water::WaterQuerySample> samples;
    Water::queryWaterBatch(world, positions, samples, opts);
    // Columns, not one object per point: a 1000-point hull stays small.
    json valid = json::array(), height = json::array(), waveHeight = json::array(),
         submerged = json::array(), bodyIds = json::array(), waveSets = json::array(),
         foam = json::array(), normals = json::array(), depth = json::array();
    for (const Water::WaterQuerySample& q : samples) {
        valid.push_back(q.valid);
        height.push_back(q.height);
        waveHeight.push_back(q.waveHeight);
        submerged.push_back(q.submerged);
        bodyIds.push_back(q.bodyId);
        waveSets.push_back(q.waveSet);
        foam.push_back(q.foam);
        depth.push_back(q.depth);
        normals.push_back({q.normal.x, q.normal.y, q.normal.z});
    }
    out = {
        {"count", samples.size()},
        {"layout_version", world.layoutVersion()},
        {"layout_mismatch", !samples.empty() && samples.front().layoutMismatch},
        {"time_seconds", world.timeSeconds()},
        {"valid", std::move(valid)},
        {"height", std::move(height)},
        {"wave_height", std::move(waveHeight)},
        {"submerged", std::move(submerged)},
        {"body_id", std::move(bodyIds)},
        {"wave_set", std::move(waveSets)},
        {"foam", std::move(foam)},
        {"depth", std::move(depth)},
        {"normal", std::move(normals)}
    };
    return Result::success();
}

Result waterCascadeInfo(const Vec3& cameraPos, json& out) {
    const Water::WaterWorld& world = Water::WaterWorld::global();
    const Water::WaterCascadeManager manager;
    const Water::WaterCascadeFrame frame = manager.buildFrame(world, cameraPos);

    json slicesJson = json::array();
    for (const Water::GpuWaterCascadeSlice& s : frame.slices) {
        slicesJson.push_back({
            {"index", s.meta[0]},
            {"active", s.meta[1] != 0u},
            {"overlap_count", s.meta[2]},
            {"origin_x", s.originSpanTexel[0]},
            {"origin_z", s.originSpanTexel[1]},
            {"span_meters", s.originSpanTexel[2]},
            {"texel_size_meters", s.originSpanTexel[3]}
        });
    }

    out = {
        {"layout_version", world.layoutVersion()},
        {"time_seconds", frame.timeSeconds},
        {"active_slices", frame.activeSliceCount},
        {"culled_slices", frame.culledSliceCount},
        {"packed_bodies", frame.packedBodyCount},
        {"slices", std::move(slicesJson)}
    };
    return Result::success();
}

Result waterWakeImpulse(const Vec3& worldPos,
                        float radiusMeters,
                        float strength,
                        json& out) {
    if (radiusMeters <= 0.0f || std::abs(strength) <= 1e-6f) {
        return failWith(
            Water::WaterError::fail("invalid_parameter", "radius_meters",
                                    "radius_meters must be > 0 and strength non-zero"),
            out);
    }
    Water::WaterWakeImpulse w;
    w.worldPos = worldPos;
    w.radiusMeters = radiusMeters;
    w.strength = strength;
    Water::WaterInteractionQueue::global().pushWakeImpulse(w);
    out = {
        {"queued", true},
        {"pending_wakes", Water::WaterInteractionQueue::global().pendingWakeCount()}
    };
    return Result::success();
}

Result waterRtStatus(json& out) {
    const Water::WaterRtSurfaceStats st = Water::waterRtSurfaceStats();
    out = {
        {"hardware_rt", st.hardwareRt},
        {"waves_live", st.wavesLive},
        {"displace_ready", st.displaceReady},
        {"bodies", st.bodies},
        {"body_count", st.bodies.size()},
        {"skipped_bodies", st.skippedBodies},
        {"vertex_count_per_body", st.vertexCountPerBody},
        {"triangle_count_per_body", st.triangleCountPerBody},
        {"prepass_count", st.prepassCount},
        {"tlas_rebuilds", st.tlasRebuilds},
        {"last_prepass_water_time", st.lastPrepassWaterTime},
        {"water_time", Water::WaterWorld::global().timeSeconds()},
        {"last_issue", st.lastIssue}
    };
    return Result::success();
}

Result waterShoreStatus(const json& params, json& out) {
    Water::WaterInteractionQueue& iq = Water::WaterInteractionQueue::global();
    const Water::ShoreFieldStatus st = iq.shoreFieldStatus();
    const Water::WaterShoreBakeStats bake = Water::shoreBakeStats();
    out = {
        {"has_field", st.hasField},
        {"version", st.version},
        {"width", st.width},
        {"height", st.height},
        {"world_origin", {st.worldOriginX, st.worldOriginZ}},
        {"world_size", {st.worldSizeX, st.worldSizeZ}},
        {"water_elevation", st.waterElevation},
        {"pending_wakes", iq.pendingWakeCount()},
        {"pending_splashes", iq.pendingSplashCount()},
        // Moving-object wakes (W4b) are the SWE's consumer; until then the
        // SWE does not run and queued wakes are only counted (capped).
        {"swe_running", false},
        {"bake", {
            {"bakes", bake.bakes},
            {"field_version", bake.fieldVersion},
            {"has_field", bake.hasField},
            {"body_id", bake.bodyId},
            {"water_elevation", bake.waterElevation},
            {"cell_m", bake.cellMeters},
            {"origin", {bake.originX, bake.originZ}},
            {"size", {bake.sizeX, bake.sizeZ}},
            {"region_clamped", bake.regionClamped},
            {"meshes_scanned", bake.meshesScanned},
            {"meshes_skipped", bake.meshesSkipped},
            {"triangles_used", bake.trianglesUsed},
            {"contour_segments", bake.contourSegments},
            {"land_nodes", bake.landNodes},
            {"water_nodes", bake.waterNodes},
            {"ms", bake.milliseconds},
            {"terrains_sampled", bake.terrainsSampled},
            {"last_issue", bake.lastIssue}
        }}
    };
    // The surf the shaders draw for the field's body (water_shore_field.glsl).
    {
        const Water::WaterWorld& world = Water::WaterWorld::global();
        const Water::WaterBody* body = world.findBody(bake.bodyId);
        json surf = json::object();
        if (body) {
            const auto sets = Water::acquireWaterWaveSets(world);
            if (const Water::WaterWaveSet* set = sets->setFor(body->id)) {
                const Water::ShoreWaveParams sw =
                    Water::shoreWaveParams(*body, set->stats, world.timeSeconds());
                surf = {{"breaker_height_m", sw.breakerHeight}, {"period_s", sw.period},
                        {"runup_m", sw.runup}, {"runup_cap_m", Water::kShoreRunupCapMeters},
                        {"inherit_atmosphere", body->waves.inheritAtmosphere},
                        {"wind_speed_mps", body->waves.windSpeedMps},
                        {"wind_direction_rad", body->waves.windDirectionRad}};
            }
        }
        out["surf"] = std::move(surf);
    }
    const auto pts = params.find("points");
    if (pts != params.end() && pts->is_array()) {
        if (pts->size() > 4096) {
            return Result::fail("water.shore_status: at most 4096 points");
        }
        Water::ShoreFieldData field;
        uint64_t version = 0;
        const bool have = iq.copyShoreFieldIfNewer(0, field, version);
        json samples = json::array();
        for (const json& p : *pts) {
            if (!p.is_array() || p.size() != 2 || !p[0].is_number() || !p[1].is_number()) {
                return Result::fail("water.shore_status: points are [x, z] number pairs");
            }
            const float x = p[0].get<float>();
            const float z = p[1].get<float>();
            if (!have) {
                samples.push_back({{"x", x}, {"z", z}, {"in_field", false}});
                continue;
            }
            const bool inside = x >= field.desc.worldOriginX && z >= field.desc.worldOriginZ &&
                                x <= field.desc.worldOriginX + field.desc.worldSizeX &&
                                z <= field.desc.worldOriginZ + field.desc.worldSizeZ;
            const Water::ShoreFieldSample smp = field.sampleWorld(x, z);
            samples.push_back({{"x", x}, {"z", z}, {"in_field", inside},
                               {"depth", smp.depth}, {"sdf", smp.signedDistance},
                               {"normal", {smp.shoreNormalX, smp.shoreNormalZ}},
                               {"wetness", smp.wetness}});
        }
        out["samples"] = std::move(samples);
    }
    return Result::success();
}

Result waterRebuildShore(json& out) {
    if (!g_ctx) return Result::fail("water.rebuild_shore: no scene bound");
    Water::bakeShoreFieldFromScene(g_ctx->scene);
    return waterShoreStatus(json::object(), out);
}

namespace {

// Bilinear REPEAT sample of one probed layer, as the GPU sampler reads it
// (texel j centred at uv (j + 0.5) / N). Returns (dx, h, dz).
void sampleProbeLayer(const std::vector<float>& texels, uint32_t n, uint32_t layer,
                      double patch, double x, double z, double out[3]) {
    const double u = x / patch * n - 0.5;
    const double v = z / patch * n - 0.5;
    const double fu = std::floor(u);
    const double fv = std::floor(v);
    const double tu = u - fu;
    const double tv = v - fv;
    const int64_t ni = static_cast<int64_t>(n);
    auto wrap = [ni](int64_t i) { return static_cast<size_t>(((i % ni) + ni) % ni); };
    const size_t x0 = wrap(static_cast<int64_t>(fu)), x1 = wrap(static_cast<int64_t>(fu) + 1);
    const size_t y0 = wrap(static_cast<int64_t>(fv)), y1 = wrap(static_cast<int64_t>(fv) + 1);
    const size_t base = static_cast<size_t>(layer) * n * n;
    auto at = [&](size_t xi, size_t yi, int ch) {
        return static_cast<double>(texels[(base + yi * n + xi) * 4u + static_cast<size_t>(ch)]);
    };
    for (int ch = 0; ch < 3; ++ch) {
        const double a = at(x0, y0, ch) * (1.0 - tu) + at(x1, y0, ch) * tu;
        const double b = at(x0, y1, ch) * (1.0 - tu) + at(x1, y1, ch) * tu;
        out[ch] = a * (1.0 - tv) + b * tv;
    }
}

// Height of the GPU surface over world (x, z) from cascades [c0, cascades):
// horizontal displacement inverted like the CPU query does.
double probeSurfaceHeight(const Water::WaterWaveProbeResult& r, uint32_t c0, double x, double z) {
    auto evalAt = [&](double px, double pz, double sum[3]) {
        sum[0] = sum[1] = sum[2] = 0.0;
        for (uint32_t c = c0; c < r.cascades; ++c) {
            double v[3];
            sampleProbeLayer(*r.texels, r.resolution, c,
                             Water::kWaterCascadeBands[c].patchSizeMeters, px, pz, v);
            sum[0] += v[0];
            sum[1] += v[1];
            sum[2] += v[2];
        }
    };
    double x0 = x, z0 = z, d[3];
    evalAt(x0, z0, d);
    for (int i = 0; i < 4; ++i) {
        x0 = x - d[0];
        z0 = z - d[2];
        evalAt(x0, z0, d);
    }
    return d[1];
}

} // namespace

Result waterWaveProbe(const json& params, json& out) {
    if (!params.is_object()) {
        return failWith(Water::WaterError::fail("invalid_parameter", "params",
                                                "expected JSON object"), out);
    }
    Water::WaterWaveProbeMailbox& box = Water::WaterWaveProbeMailbox::global();
    const Water::WaterWorld& world = Water::WaterWorld::global();
    const auto sets = Water::acquireWaterWaveSets(world);
    if (params.value("arm", false)) {
        if (sets->sets.empty()) {
            return failWith(Water::WaterError::fail("invalid_state", "arm",
                                                    "no ocean/lake body: no wave set is computed"),
                            out);
        }
        uint32_t setIndex = 0;
        if (params.contains("id") || params.contains("name")) {
            uint64_t id = 0;
            Water::WaterError err;
            if (!resolveBodyId(world, params, id, err)) return failWith(err, out);
            const int s = sets->setForBody(id);
            if (s < 0) {
                return failWith(Water::WaterError::fail("invalid_parameter", "id",
                                                        "body has no wave set (river, volume or disabled)"),
                                out);
            }
            setIndex = static_cast<uint32_t>(s);
        }
        out = {{"armed", true}, {"request", box.arm(setIndex)}, {"wave_set", setIndex}};
        return Result::success();
    }
    std::string lastError;
    const Water::WaterWaveProbeResult r = box.latest(&lastError);
    out = {
        {"pending", box.pending()},
        {"armed_request", box.armedRequest()},
        {"valid", r.valid},
        {"last_error", lastError}
    };
    if (!r.valid) {
        return Result::success();
    }
    // Expected numbers for the set the GPU layers belong to.
    const Water::WaterWaveSet* set =
        r.waveSet < sets->sets.size() ? &sets->sets[r.waveSet] : nullptr;
    json expected = json::object();
    if (set) {
        const Water::WaterSpectrumStats st = Water::computeWaterSpectrumStats(
            set->key.waves, set->key.depthMeters, r.resolution);
        expected = {
            {"body_ids", set->bodyIds},
            {"hm0_grid_m", st.hm0Grid},
            {"hm0_m", st.hm0Spectrum},
            {"cascade_sigma_m", cascadeArray(st.cascadeSigma)}
        };
    }
    char hashText[17];
    std::snprintf(hashText, sizeof(hashText), "%016llx",
                  static_cast<unsigned long long>(r.hash));
    json sigma = json::array(), mn = json::array(), mx = json::array(), foam = json::array();
    for (uint32_t c = 0; c < r.cascades; ++c) {
        sigma.push_back(r.heightSigma[c]);
        mn.push_back(r.heightMin[c]);
        mx.push_back(r.heightMax[c]);
        foam.push_back(r.foamCoverage[c]);
    }
    out["serial"] = r.serial;
    out["recorded_frame"] = r.recordedFrame;
    out["time_seconds"] = r.timeSeconds;
    out["loop_time_seconds"] = r.loopTimeSeconds;
    out["layout_version"] = r.layoutVersion;
    out["layout_current"] = r.layoutVersion == world.layoutVersion();
    out["resolution"] = r.resolution;
    out["wave_set"] = r.waveSet;
    out["waves_computed_this_frame"] = r.wavesComputedThisFrame;
    out["hm0_measured_m"] = r.hm0Measured;
    out["cascade_sigma_m"] = std::move(sigma);
    out["cascade_min_m"] = std::move(mn);
    out["cascade_max_m"] = std::move(mx);
    out["foam_coverage"] = std::move(foam);
    out["hash"] = hashText;
    out["expected"] = std::move(expected);

    // W1 acceptance: CPU wave query vs the GPU buffer at the probe's time.
    if (params.contains("points")) {
        const json& pts = params["points"];
        if (!pts.is_array() || pts.size() > 1024) {
            return failWith(Water::WaterError::fail("invalid_parameter", "points",
                                                    "expected up to 1024 [x, z] pairs"), out);
        }
        if (!set || !r.texels || r.layoutVersion != world.layoutVersion()) {
            return failWith(Water::WaterError::fail("invalid_state", "points",
                                                    "probe is stale (layout changed): arm again"),
                            out);
        }
        const Water::WaterWaveSetSampler sampler(*set, r.timeSeconds);
        json cpu = json::array(), gpu = json::array(), gpuLong = json::array();
        double maxAll = 0.0, maxLong = 0.0, sumAll = 0.0, sumLong = 0.0;
        for (size_t i = 0; i < pts.size(); ++i) {
            const json& p = pts[i];
            if (!p.is_array() || p.size() != 2 || !p[0].is_number() || !p[1].is_number()) {
                return failWith(Water::WaterError::fail("invalid_parameter",
                                                        "points[" + std::to_string(i) + "]",
                                                        "expected [x, z]"), out);
            }
            const double x = p[0].get<double>();
            const double z = p[1].get<double>();
            const double hc = sampler.sample(x, z).height;
            const double hg = probeSurfaceHeight(r, 0, x, z);
            const double hl = probeSurfaceHeight(r, 1, x, z);
            cpu.push_back(hc);
            gpu.push_back(hg);
            gpuLong.push_back(hl);
            maxAll = (std::max)(maxAll, std::fabs(hc - hg));
            maxLong = (std::max)(maxLong, std::fabs(hc - hl));
            sumAll += (hc - hg) * (hc - hg);
            sumLong += (hc - hl) * (hc - hl);
        }
        const double n = (std::max)(static_cast<double>(pts.size()), 1.0);
        const double hm0 = (std::max)(set->stats.hm0Grid, 1e-6);
        out["compare"] = {
            {"cpu_height_m", std::move(cpu)},
            {"gpu_height_m", std::move(gpu)},            // all 4 cascades
            {"gpu_long_height_m", std::move(gpuLong)},   // cascades 1..3 = what the CPU sums
            {"max_error_m", maxAll},
            {"rms_error_m", std::sqrt(sumAll / n)},
            {"max_error_long_m", maxLong},
            {"rms_error_long_m", std::sqrt(sumLong / n)},
            {"rms_error_rel_hm0", std::sqrt(sumAll / n) / hm0},
            {"max_error_long_rel_hm0", maxLong / hm0},
            {"fine_band_sigma_m", set->stats.cascadeSigma[0]},
            {"hm0_grid_m", set->stats.hm0Grid}
        };
    }
    return Result::success();
}

Result waterImportLegacy(const json& legacyWaterArray,
                         const json& legacyRiversObject,
                         json& out) {
    Water::WaterWorld& world = Water::WaterWorld::global();
    const size_t waterImported = world.importLegacyWaterJson(legacyWaterArray);
    const size_t riversImported = world.importLegacyRiversJson(legacyRiversObject);
    out = {
        {"imported_water", waterImported},
        {"imported_rivers", riversImported},
        {"layout_version", world.layoutVersion()}
    };
    return Result::success();
}

} // namespace rtapi
