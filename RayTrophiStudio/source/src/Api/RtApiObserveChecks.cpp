/*
 * =========================================================================
 * Project:       RayTrophi Studio
 * File:          Api/RtApiObserveChecks.cpp
 * License:       MIT
 * =========================================================================
 *
 * observe.check_invariants (measured checks), observe.snapshot and
 * agent.get_diagnostics.
 *
 * Rule for every check here: a value that could not be measured is reported as
 * `measured: false` with a reason and is EXCLUDED from `ok`. It is never
 * replaced by a default that happens to pass.
 */

#include "Api/RtApiObserve.h"

#include "Api/RtApiGame.h"
#include "Api/RtApiPresentationTier.h"
#include "Core/PlayerCharacterController.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>
#include "Api/RtApiPerf.h"
#include "Api/RtApiScene.h"
#include "Api/RtApiViewport.h"
#include "Api/RtApiCore.h"

namespace rtapi {

namespace {

constexpr float kPi = 3.14159265358979323846f;

bool readVec3(const nlohmann::json& v, Vec3& out) {
    if (!v.is_array() || v.size() != 3) return false;
    for (const auto& c : v) {
        if (!c.is_number()) return false;
    }
    out = Vec3(v[0].get<float>(), v[1].get<float>(), v[2].get<float>());
    return observe_detail::isFiniteVec3(out);
}

bool decodeBase64(const std::string& in, std::vector<unsigned char>& out) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    uint32_t acc = 0;
    int bits = 0;
    for (char c : in) {
        if (c == '=') break;
        const int v = val(c);
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<unsigned char>((acc >> bits) & 0xFF));
        }
    }
    return !out.empty();
}

// ---------------------------------------------------------------------------
// reachable_from_spawn
// ---------------------------------------------------------------------------
struct CheckOutcome {
    nlohmann::json result = nlohmann::json::object();
    bool measured = true;
    bool skipped = false;
};

// Straight-line ground probe. NOT a navmesh: it samples the ground height along
// the horizontal segment spawn -> target and rejects the first sample where the
// height jump or slope exceeds the limits, or where no ground is found. It
// cannot see walls thinner than the sampling step, capsule clearance or doors.
CheckOutcome checkReachableFromSpawn(const nlohmann::json& config,
                                     const std::function<void(const std::string&,
                                                              const std::string&)>& violate,
                                     std::string& error) {
    CheckOutcome out;
    out.result["method"] = "straight_line_ground_probe";

    if (!config.contains("target")) {
        error = "reachable_from_spawn requires a target (vec3 or object name)";
        return out;
    }
    Vec3 target;
    const auto& tv = config.at("target");
    if (tv.is_string()) {
        ObjectInfo info;
        if (!getObjectInfo(tv.get<std::string>(), info).ok || !info.has_bounds) {
            error = "reachable_from_spawn target object not found or has no bounds: " +
                    tv.get<std::string>();
            return out;
        }
        target = (info.world_min + info.world_max) * 0.5f;
    } else if (!readVec3(tv, target)) {
        error = "reachable_from_spawn target must be [x,y,z] numbers or an object name";
        return out;
    }

    Vec3 from;
    bool have_from = false;
    std::string character;
    float self_radius = 0.35f;
    {
        const auto& cfg = AppRuntime::characterController().config();
        character = cfg.character;
        self_radius = cfg.capsule_radius;
        if (config.contains("from")) {
            if (!readVec3(config.at("from"), from)) {
                error = "reachable_from_spawn from must be [x,y,z] numbers";
                return out;
            }
            have_from = true;
            out.result["from_source"] = "param";
        } else if (cfg.has_spawn) {
            from = cfg.spawn;
            have_from = true;
            out.result["from_source"] = "character_spawn";
        }
    }
    if (!have_from) {
        out.measured = false;
        out.result["reason"] =
            "no character controller spawn configured and no `from` given; nothing to start from";
        return out;
    }

    const float step = std::clamp(config.value("sample_step", 0.5f), 0.05f, 50.0f);
    const float max_step = (std::max)(0.0f, config.value("max_step", 0.45f));
    const float max_slope_deg = std::clamp(config.value("max_slope_deg", 45.0f), 1.0f, 89.0f);
    const float probe_height = (std::max)(0.1f, config.value("probe_height", 1.0f));
    const int max_samples = std::clamp(config.value("max_samples", 4096), 2, 65536);

    const float dx = target.x - from.x;
    const float dz = target.z - from.z;
    const float dist = std::sqrt(dx * dx + dz * dz);
    const int segments = (std::max)(1, static_cast<int>(std::ceil(dist / step)));
    if (segments + 1 > max_samples) {
        error = "reachable_from_spawn needs " + std::to_string(segments + 1) +
                " samples; raise sample_step or max_samples";
        return out;
    }

    // The spawn is a feet position, so the first sample is taken as ground
    // unless a probe at the spawn column finds something else.
    float prev_ground = from.y;
    float prev_dist = 0.0f;
    float max_rise = 0.0f;
    float max_slope_seen = 0.0f;
    int samples = 1;
    int self_hits = 0;
    bool violated = false;

    for (int i = 1; i <= segments && !violated; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(segments);
        const float x = from.x + dx * t;
        const float z = from.z + dz * t;
        const float along = dist * t;
        const Vec3 origin(x, prev_ground + probe_height, z);
        RaycastHit hit;
        const Result r = raycastScene(origin, Vec3(0.0f, -1.0f, 0.0f), "mesh_and_terrain", hit);
        ++samples;
        if (!r.ok) {
            out.measured = false;
            out.result["reason"] = "raycast failed: " + r.error;
            return out;
        }
        if (hit.hit && !character.empty() && hit.object == character &&
            along <= self_radius + 0.25f) {
            // The player's own mesh near the spawn is not ground; keep the
            // previous height instead of fabricating a rise.
            ++self_hits;
            continue;
        }
        if (!hit.hit || hit.distance > probe_height + 50.0f) {
            violated = true;
            violate("reachable_from_spawn",
                    "no ground found at (" + std::to_string(x) + ", " + std::to_string(z) +
                        "), " + std::to_string(along) + " m along the path");
            out.result["first_violation"] = {{"kind", "no_ground"},
                                             {"distance_along", along},
                                             {"x", x},
                                             {"z", z}};
            break;
        }
        const float ground = hit.position.y;
        const float dh = ground - prev_ground;
        const float seg_len = (std::max)(1e-4f, along - prev_dist);
        const float slope_deg = std::atan2(std::fabs(dh), seg_len) * 180.0f / kPi;
        max_rise = (std::max)(max_rise, std::fabs(dh));
        max_slope_seen = (std::max)(max_slope_seen, slope_deg);
        if (std::fabs(dh) > max_step || slope_deg > max_slope_deg) {
            violated = true;
            violate("reachable_from_spawn",
                    "height change " + std::to_string(dh) + " m (slope " +
                        std::to_string(slope_deg) + " deg) at " + std::to_string(along) +
                        " m along the path exceeds max_step " + std::to_string(max_step) +
                        " / max_slope_deg " + std::to_string(max_slope_deg));
            out.result["first_violation"] = {{"kind", std::fabs(dh) > max_step ? "step" : "slope"},
                                             {"distance_along", along},
                                             {"height_change", dh},
                                             {"slope_deg", slope_deg},
                                             {"x", x},
                                             {"z", z},
                                             {"blocking_object", hit.object}};
            break;
        }
        prev_ground = ground;
        prev_dist = along;
    }

    out.result["reachable"] = !violated;
    out.result["horizontal_distance"] = dist;
    out.result["samples"] = samples;
    out.result["self_hits_skipped"] = self_hits;
    out.result["max_height_change_seen"] = max_rise;
    out.result["max_slope_deg_seen"] = max_slope_seen;
    out.result["limits"] = {{"sample_step", step},
                            {"max_step", max_step},
                            {"max_slope_deg", max_slope_deg},
                            {"probe_height", probe_height}};
    out.result["limitation"] =
        "ground heights only; no navmesh, no capsule clearance, walls thinner than "
        "sample_step can be missed";
    return out;
}

// ---------------------------------------------------------------------------
// light_luminance_ok
// ---------------------------------------------------------------------------
CheckOutcome checkLightLuminance(const nlohmann::json& config,
                                 const std::function<void(const std::string&,
                                                          const std::string&)>& violate) {
    CheckOutcome out;
    const float min_luma = config.value("min_luma", 0.02f);
    const float max_luma = config.value("max_luma", 0.98f);
    out.result["range"] = {min_luma, max_luma};

    const ViewportProbeInfo p = probeViewportFrame(ViewportProbeRegion{}, 0.001f);
    if (!p.available) {
        out.measured = false;
        out.result["reason"] =
            "no captured viewport frame; enable viewport.capture and render a frame first";
        return out;
    }
    out.result["mean_luminance"] = p.mean_luminance;
    out.result["min_luminance"] = p.min_luminance;
    out.result["max_luminance"] = p.max_luminance;
    out.result["black_fraction"] = p.black_fraction;
    out.result["nan_fraction"] = p.nan_fraction;
    out.result["pixels"] = p.pixels;
    out.result["source"] = "viewport_frame_probe";

    if (p.mean_luminance < min_luma) {
        violate("light_luminance_ok",
                "mean luminance " + std::to_string(p.mean_luminance) + " is below min_luma " +
                    std::to_string(min_luma));
    } else if (p.mean_luminance > max_luma) {
        violate("light_luminance_ok",
                "mean luminance " + std::to_string(p.mean_luminance) + " is above max_luma " +
                    std::to_string(max_luma));
    }
    if (p.nan_fraction > 0.0f) {
        violate("light_luminance_ok",
                "non-finite pixel fraction " + std::to_string(p.nan_fraction));
    }
    return out;
}

// ---------------------------------------------------------------------------
// zero_raster_as_invariant
// ---------------------------------------------------------------------------
CheckOutcome checkZeroRaster(const nlohmann::json& config,
                             const std::function<void(const std::string&,
                                                      const std::string&)>& violate) {
    CheckOutcome out;
    nlohmann::json status;
    const Result r = getPresentationStatus(status);
    if (!r.ok) {
        out.measured = false;
        out.result["reason"] = "presentation status unavailable: " + r.error;
        return out;
    }
    const std::string active = status.value("active_tier", std::string());
    out.result["active_tier"] = active;
    if (active != "fast_raster") {
        out.skipped = true;
        out.result["skipped"] = true;
        out.result["reason"] = "presentation tier is not fast_raster (Tier 0)";
        return out;
    }
    if (!status.contains("tlas_recorded_refreshes") ||
        !status.at("tlas_recorded_refreshes").is_number_unsigned()) {
        out.measured = false;
        out.result["reason"] = "presentation status has no tlas_recorded_refreshes counter";
        return out;
    }
    const uint64_t total = status.at("tlas_recorded_refreshes").get<uint64_t>();
    const uint64_t baseline = config.value("zero_raster_baseline", static_cast<uint64_t>(0));
    const uint64_t refreshes = total >= baseline ? total - baseline : total;
    out.result["tlas_recorded_refreshes"] = total;
    out.result["baseline"] = baseline;
    out.result["refreshes_since_baseline"] = refreshes;
    out.result["note"] =
        "counter is cumulative since the scene AS was created; pass zero_raster_baseline "
        "(a previous reading) to measure a window";
    if (refreshes != 0) {
        violate("zero_raster_as_invariant",
                "fast_raster tier but " + std::to_string(refreshes) +
                    " RayFusion TLAS recorded refreshes counted");
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
Result observeCheckInvariants(const nlohmann::json& config, nlohmann::json& output) {
    UIContext* ctx = boundContext();
    if (!ctx) {
        return Result::fail("rtapi is not bound to an active scene context");
    }
    if (!config.is_object()) {
        return Result::fail("observe.check_invariants requires a JSON object");
    }

    std::vector<std::string> requested;
    if (config.contains("checks")) {
        if (!config.at("checks").is_array()) {
            return Result::fail("checks must be an array of strings");
        }
        for (const auto& entry : config.at("checks")) {
            if (entry.is_string()) requested.push_back(entry.get<std::string>());
        }
    }
    const bool defaults = requested.empty();
    if (defaults) {
        requested = {"bounds_finite", "grounded_on_terrain", "no_interpenetration"};
    }
    auto wants = [&requested](const char* key) {
        return std::find(requested.begin(), requested.end(), key) != requested.end();
    };

    static const char* const kBase[] = {"bounds_finite", "grounded_on_terrain",
                                        "no_interpenetration"};
    static const char* const kExtra[] = {"reachable_from_spawn", "light_luminance_ok",
                                         "zero_raster_as_invariant"};
    nlohmann::json unknown = nlohmann::json::array();
    for (const auto& name : requested) {
        bool known = false;
        for (const char* k : kBase) known = known || name == k;
        for (const char* k : kExtra) known = known || name == k;
        if (!known) unknown.push_back(name);
    }

    // Base checks keep their own implementation; hand them only their subset.
    nlohmann::json base_checks = nlohmann::json::array();
    for (const char* k : kBase) {
        if (wants(k)) base_checks.push_back(k);
    }
    nlohmann::json checked = nlohmann::json::array();
    nlohmann::json violations = nlohmann::json::array();
    const int max_violations = std::clamp(config.value("max_violations", 64), 1, 512);
    if (!base_checks.empty()) {
        nlohmann::json base_config = config;
        base_config["checks"] = base_checks;
        nlohmann::json base_out;
        const Result r = observeCheckInvariantsBase(base_config, base_out);
        if (!r.ok) return r;
        checked = base_out.value("checked", nlohmann::json::array());
        violations = base_out.value("violations", nlohmann::json::array());
    }

    auto violate = [&](const std::string& check, const std::string& detail) {
        if (static_cast<int>(violations.size()) < max_violations) {
            violations.push_back({{"check", check}, {"entity", "scene"}, {"detail", detail}});
        }
    };

    nlohmann::json results = nlohmann::json::object();
    nlohmann::json not_measured = nlohmann::json::array();
    nlohmann::json skipped = nlohmann::json::array();
    auto record = [&](const char* name, CheckOutcome&& o) {
        o.result["measured"] = o.measured;
        results[name] = std::move(o.result);
        if (o.skipped) {
            skipped.push_back(name);
        } else if (!o.measured) {
            not_measured.push_back(name);
        } else {
            checked.push_back(name);
        }
    };

    if (wants("reachable_from_spawn")) {
        std::string error;
        auto o = checkReachableFromSpawn(config, violate, error);
        if (!error.empty()) return Result::fail(error);
        record("reachable_from_spawn", std::move(o));
    }
    if (wants("light_luminance_ok")) {
        record("light_luminance_ok", checkLightLuminance(config, violate));
    }
    if (wants("zero_raster_as_invariant")) {
        record("zero_raster_as_invariant", checkZeroRaster(config, violate));
    }

    output = {
        {"ok", violations.empty()},
        {"checked", std::move(checked)},
        {"violation_count", static_cast<int>(violations.size())},
        {"violations", std::move(violations)},
        {"results", std::move(results)},
        {"not_measured", std::move(not_measured)},
        {"skipped", std::move(skipped)},
        {"unknown_checks", std::move(unknown)}
    };
    return Result::success();
}

// ---------------------------------------------------------------------------
Result observeSnapshot(const nlohmann::json& config, nlohmann::json& output) {
    if (!boundContext()) {
        return Result::fail("rtapi is not bound to an active scene context");
    }
    if (!config.is_object()) {
        return Result::fail("observe.snapshot requires a JSON object");
    }
    for (const char* key : {"camera", "view", "preset", "angle", "pose", "poses",
                            "custom_poses"}) {
        if (config.contains(key)) {
            return Result::fail(std::string("observe.snapshot does not support camera presets "
                                            "or poses yet (got '") + key +
                                "'); it captures the current viewport frame");
        }
    }
    if (!config.contains("path") || !config.at("path").is_string() ||
        config.at("path").get<std::string>().empty()) {
        return Result::fail("observe.snapshot requires a string path");
    }
    const std::filesystem::path path(config.at("path").get<std::string>());
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext != ".jpg" && ext != ".jpeg") {
        return Result::fail("observe.snapshot writes JPEG only; path must end in .jpg or .jpeg");
    }
    std::error_code ec;
    if (!path.has_parent_path() || !std::filesystem::is_directory(path.parent_path(), ec)) {
        return Result::fail("observe.snapshot parent directory does not exist");
    }
    if (std::filesystem::exists(path, ec) && !config.value("overwrite", false)) {
        return Result::fail("observe.snapshot path exists; pass overwrite=true to replace it");
    }

    const ViewportProbeInfo probe = probeViewportFrame(ViewportProbeRegion{}, 0.001f);
    if (!probe.available) {
        return Result::fail("Frame capture is not enabled or no frame available. "
                            "Run viewport.capture(enabled=True) first.");
    }
    // probeViewportFrame over the whole frame reports the frame size.
    const int fw = probe.width;
    const int fh = probe.height;
    for (const char* key : {"width", "height"}) {
        if (!config.contains(key)) continue;
        if (!config.at(key).is_number_integer()) {
            return Result::fail(std::string(key) + " must be an integer");
        }
        const int want = config.at(key).get<int>();
        const int have = (std::string(key) == "width") ? fw : fh;
        if (want != have) {
            return Result::fail(std::string("observe.snapshot cannot resize: captured frame is ") +
                                std::to_string(fw) + "x" + std::to_string(fh) + ", requested " +
                                key + "=" + std::to_string(want));
        }
    }

    const std::string b64 = getViewportScreenshotAsBase64();
    std::vector<unsigned char> bytes;
    if (b64.empty() || !decodeBase64(b64, bytes)) {
        return Result::fail("viewport frame could not be encoded");
    }
    {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        if (!file) return Result::fail("observe.snapshot could not open the output file");
        file.write(reinterpret_cast<const char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
        if (!file) return Result::fail("observe.snapshot write failed");
    }

    output = {
        {"path", path.string()},
        {"format", "jpeg"},
        {"bytes", bytes.size()},
        {"width", fw},
        {"height", fh},
        {"source", "viewport_frame"},
        {"probe", {{"mean_luminance", probe.mean_luminance},
                   {"min_luminance", probe.min_luminance},
                   {"max_luminance", probe.max_luminance},
                   {"black_fraction", probe.black_fraction},
                   {"nan_fraction", probe.nan_fraction},
                   {"pixels", probe.pixels}}}
    };
    return Result::success();
}

// ---------------------------------------------------------------------------
Result agentGetDiagnostics(const nlohmann::json& config, nlohmann::json& output) {
    UIContext* ctx = boundContext();
    if (!ctx) {
        return Result::fail("rtapi is not bound to an active scene context");
    }
    if (!config.is_object()) {
        return Result::fail("agent.get_diagnostics requires a JSON object");
    }
    const int max_perf = std::clamp(config.value("max_perf_sections", 64), 0, 1024);

    nlohmann::json out = nlohmann::json::object();
    nlohmann::json unavailable = nlohmann::json::array();
    auto missing = [&](const char* field, const std::string& why) {
        unavailable.push_back({{"field", field}, {"reason", why}});
    };

    // Perf counters (newest write first).
    {
        const auto sections = perfSections();
        nlohmann::json list = nlohmann::json::array();
        for (size_t i = 0; i < sections.size() && static_cast<int>(i) < max_perf; ++i) {
            const auto& s = sections[i];
            list.push_back({{"name", s.name},
                            {"last_ms", s.last_ms},
                            {"max_ms", s.max_ms},
                            {"total_ms", s.total_ms},
                            {"count", s.count}});
        }
        out["perf"] = {{"section_count", sections.size()}, {"sections", std::move(list)}};
    }

    // Rules v2 trigger counts.
    {
        nlohmann::json rules;
        const Result r = gameRulesV2Command("status", nlohmann::json::object(), rules);
        if (r.ok && rules.is_object()) {
            uint64_t total = 0;
            nlohmann::json list = nlohmann::json::array();
            for (const auto& rule : rules.value("rules", nlohmann::json::array())) {
                const uint64_t n = rule.value("trigger_count", static_cast<uint64_t>(0));
                total += n;
                list.push_back({{"id", rule.value("id", std::string())},
                                {"enabled", rule.value("enabled", false)},
                                {"trigger_count", n}});
            }
            out["rules_v2"] = {{"count", rules.value("count", static_cast<size_t>(0))},
                               {"pending_delayed", rules.value("pending_delayed", static_cast<size_t>(0))},
                               {"total_triggers", total},
                               {"rules", std::move(list)}};
        } else {
            missing("rules_v2", r.error.empty() ? "no status returned" : r.error);
        }
    }

    // Playtest state.
    {
        nlohmann::json playtest;
        const Result r = gamePlaytest("status", playtest);
        if (r.ok) {
            out["playtest"] = std::move(playtest);
        } else {
            missing("playtest", r.error);
        }
    }

    // Counts straight from the scene.
    {
        size_t enabled = 0;
        for (const auto& rb : ctx->scene.rigid_bodies) {
            if (rb.enabled) ++enabled;
        }
        out["rigid_bodies"] = {{"total", ctx->scene.rigid_bodies.size()}, {"enabled", enabled}};
        out["scene_object_count"] = listObjects().size();
    }

    // Presentation tier + AS refresh counter.
    {
        nlohmann::json status;
        const Result r = getPresentationStatus(status);
        if (r.ok) {
            nlohmann::json p = nlohmann::json::object();
            for (const char* key : {"requested_tier", "active_tier", "hardware_rt",
                                    "tlas_recorded_refreshes", "tlas_sync_rebuilds",
                                    "rayfusion_scene_as"}) {
                if (status.contains(key)) p[key] = status.at(key);
            }
            out["presentation"] = std::move(p);
        } else {
            missing("presentation", r.error);
        }
    }

    // VRAM: only when the driver reported it.
    {
        const GpuMemoryReport mem = gpuMemoryReport();
        if (mem.vram_measured) {
            out["vram"] = {{"usage_bytes", mem.vram_usage_bytes},
                           {"budget_bytes", mem.vram_budget_bytes},
                           {"tracked_device_local_bytes", mem.tracked_device_local_bytes}};
        } else {
            missing("vram", "driver did not report VRAM (VK_EXT_memory_budget unavailable)");
        }
    }

    out["unavailable"] = std::move(unavailable);
    output = std::move(out);
    return Result::success();
}

} // namespace rtapi
