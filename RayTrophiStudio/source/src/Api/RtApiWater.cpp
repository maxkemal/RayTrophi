#include "Api/RtApiWater.h"

#include "Water/WaterCascadeManager.h"
#include "Water/WaterInteractionQueue.h"
#include "Water/WaterQuery.h"
#include "Water/WaterSpectrum.h"
#include "Water/WaterWorld.h"

#include <cstdio>
#include <string>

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

// Read-only derived sea state, reported next to (never stored in) a body.
// ★ This is the number to check after a parameter change: "a bit calm" in the
//   viewport is a measurement problem until hm0_m says what was asked for.
json derivedSeaState(const Water::WaterBody& body) {
    if (body.kind == Water::WaterBodyKind::Volume) {
        return json::object();
    }
    const Water::WaterSpectrumStats st =
        Water::computeWaterSpectrumStats(body.waves, body.defaultDepth, 128u);
    return {
        {"hm0_m", st.hm0Spectrum},
        {"hm0_grid_m", st.hm0Grid},
        {"cascade_sigma_m", {st.cascadeSigma[0], st.cascadeSigma[1], st.cascadeSigma[2]}},
        {"peak_period_s", st.peakPeriodSeconds},
        {"peak_wavelength_m", st.peakWavelengthMeters},
        {"grid_resolution", 128}
    };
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
        {"height", s.height},
        {"depth", s.depth},
        {"foam", s.foam},
        {"normal", {s.normal.x, s.normal.y, s.normal.z}},
        {"flow_velocity", {s.flowVelocity.x, s.flowVelocity.y, s.flowVelocity.z}}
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

Result waterShoreStatus(json& out) {
    Water::WaterInteractionQueue& iq = Water::WaterInteractionQueue::global();
    const Water::ShoreFieldStatus st = iq.shoreFieldStatus();
    out = {
        {"has_field", st.hasField},
        {"version", st.version},
        {"width", st.width},
        {"height", st.height},
        {"world_origin", {st.worldOriginX, st.worldOriginZ}},
        {"world_size", {st.worldSizeX, st.worldSizeZ}},
        {"water_elevation", st.waterElevation},
        {"pending_wakes", iq.pendingWakeCount()},
        {"pending_splashes", iq.pendingSplashCount()}
    };
    return Result::success();
}

Result waterWaveProbe(const json& params, json& out) {
    if (!params.is_object()) {
        return failWith(Water::WaterError::fail("invalid_parameter", "params",
                                                "expected JSON object"), out);
    }
    Water::WaterWaveProbeMailbox& box = Water::WaterWaveProbeMailbox::global();
    const Water::WaterWorld& world = Water::WaterWorld::global();
    if (params.value("arm", false)) {
        if (world.bodies().empty()) {
            return failWith(Water::WaterError::fail("invalid_state", "arm",
                                                    "no water bodies: nothing is computed"),
                            out);
        }
        out = {{"armed", true}, {"request", box.arm()}};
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
    // Expected numbers for the SAME body the GPU used (the first one).
    json expected = json::object();
    if (!world.bodies().empty()) {
        const Water::WaterBody& primary = world.bodies().front();
        const Water::WaterSpectrumStats st = Water::computeWaterSpectrumStats(
            primary.waves, primary.defaultDepth, r.resolution);
        expected = {
            {"body_id", primary.id},
            {"hm0_grid_m", st.hm0Grid},
            {"hm0_m", st.hm0Spectrum},
            {"cascade_sigma_m", {st.cascadeSigma[0], st.cascadeSigma[1], st.cascadeSigma[2]}}
        };
    }
    char hashText[17];
    std::snprintf(hashText, sizeof(hashText), "%016llx",
                  static_cast<unsigned long long>(r.hash));
    out["serial"] = r.serial;
    out["recorded_frame"] = r.recordedFrame;
    out["time_seconds"] = r.timeSeconds;
    out["loop_time_seconds"] = r.loopTimeSeconds;
    out["layout_version"] = r.layoutVersion;
    out["layout_current"] = r.layoutVersion == world.layoutVersion();
    out["resolution"] = r.resolution;
    out["waves_computed_this_frame"] = r.wavesComputedThisFrame;
    out["hm0_measured_m"] = r.hm0Measured;
    out["cascade_sigma_m"] = {r.heightSigma[0], r.heightSigma[1], r.heightSigma[2]};
    out["cascade_min_m"] = {r.heightMin[0], r.heightMin[1], r.heightMin[2]};
    out["cascade_max_m"] = {r.heightMax[0], r.heightMax[1], r.heightMax[2]};
    out["foam_coverage"] = {r.foamCoverage[0], r.foamCoverage[1], r.foamCoverage[2]};
    out["hash"] = hashText;
    out["expected"] = std::move(expected);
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
