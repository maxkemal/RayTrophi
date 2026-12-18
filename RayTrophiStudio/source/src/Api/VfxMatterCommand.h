#pragma once

#include "VfxGpuBake.h"
#include "Fluid/VfxMatterBake.h"
#include "VfxStreamRecorder.inl"

namespace rtapi::vfxbake {
inline Result matterCommand(SceneData& scene, const std::string& operation,
                            const Json& cfg, Json& output) {
    namespace Bake = RayTrophiSim::MatterBake;
    std::lock_guard<std::mutex> lock(Bake::mutex);
    auto& job = Bake::current;
    if (job.ticket && Bake::Clock::now() >= job.expires) {
        job = {};
    }
    if (operation.rfind("stream_", 0) == 0) {
        return stream5::command(operation, cfg, output, job);
    }
    if (operation == "matter_arm") {
        if (job.ticket) {
            return Result::fail("vfx_matter_busy");
        }
        if (cfg.size() != 9 + cfg.count("isolated") ||
            !cfg.contains("domain") || !cfg["domain"].is_string() ||
            !cfg.contains("lane") || (cfg["lane"] != "liquid" && cfg["lane"] != "dem" &&
                                      cfg["lane"] != "mpm") ||
            !cfg.contains("format") || (cfg["format"] != "points" && cfg["format"] != "surface") ||
            !cfg.contains("edge") || !cfg["edge"].is_number_integer() ||
            cfg["edge"] < 8 || cfg["edge"] > 512 || cfg["edge"].get<int>() % 8 ||
            !cfg.contains("center") || !cfg["center"].is_array() || cfg["center"].size() != 3 ||
            (cfg.contains("isolated") && !cfg["isolated"].is_boolean())) {
            return Result::fail("vfx_matter_invalid_config");
        }
        Bake::Request request;
        request.domain = cfg["domain"].get<std::string>();
        request.dem = cfg["lane"] == "dem";
        request.mpm = cfg["lane"] == "mpm";
        request.isolated = cfg.value("isolated", false);
        auto& pc = request.push;
        pc.edge = cfg["edge"].get<uint32_t>();
        pc.mode = cfg["format"] == "surface" ? 1u : 0u;
        if (request.domain.empty() || (request.isolated && !request.dem) ||
            (pc.mode && (request.dem || request.mpm || pc.edge != 128))) {
            return Result::fail("vfx_matter_invalid_lane_or_format");
        }
        for (size_t i = 0; i < 3; ++i) {
            const auto& value = cfg["center"][i];
            if (!value.is_number() || !std::isfinite(value.get<float>())) {
                return Result::fail("vfx_matter_invalid_center");
            }
            pc.center[i] = value.get<float>();
        }
        for (const auto key : {"half_extent_m", "radius_m", "dt", "foam_gain"}) {
            if (!cfg.contains(key) || !cfg[key].is_number() ||
                !std::isfinite(cfg[key].get<float>())) {
                return Result::fail("vfx_matter_invalid_scale");
            }
        }
        pc.half = cfg["half_extent_m"].get<float>();
        pc.radius = cfg["radius_m"].get<float>();
        pc.dt = cfg["dt"].get<float>();
        pc.foam = cfg["foam_gain"].get<float>();
        if (pc.half < 1e-6f || pc.radius < pc.half * 1e-6f || pc.radius > pc.half ||
            (pc.mode && pc.radius > pc.half * .25f) ||
            pc.dt <= 0 || pc.dt > .1f || pc.foam < 0 || pc.foam > 100.f) {
            return Result::fail("vfx_matter_invalid_scale");
        }
        const auto system = scene.getParticleSimulationSystem();
        if (!system) {
            return Result::fail("vfx_solver_no_active_system");
        }
        size_t matches = 0;
        for (const auto& domain : system->gridDomains()) {
            if (domain.name == request.domain) {
                ++matches;
            }
        }
        if (matches != 1) {
            return Result::fail(matches ? "vfx_solver_ambiguous_domain" :
                                          "vfx_solver_domain_not_found");
        }
        request.owner = system;
        request.expires = Bake::Clock::now() + std::chrono::seconds(120);
        request.ticket = ++Bake::sequence;
        job = std::move(request);
        output = {{"ticket", job.ticket}};
        return Result::success();
    }
    if (!job.ticket || cfg.size() != 1 || !cfg.contains("ticket") ||
        !cfg["ticket"].is_number_integer() || cfg["ticket"] != job.ticket) {
        return Result::fail("vfx_matter_invalid_ticket");
    }
    if (operation == "matter_cancel") {
        job = {};
        output = {{"cancelled", true}};
        return Result::success();
    }
    if (!job.done) {
        return Result::fail("vfx_matter_no_completed_gpu_step");
    }
    if (!job.error.empty()) {
        return Result::fail(job.error);
    }
    std::string hex;
    hex.reserve(job.bytes.size() * 2);
    constexpr char digits[] = "0123456789abcdef";
    for (auto byte : job.bytes) {
        hex.push_back(digits[byte >> 4]);
        hex.push_back(digits[byte & 15]);
    }
    output = {{"ticket", job.ticket}, {"lane", job.lane()},
              {"format", job.push.mode ? "surface" : "points"}, {"edge", job.push.edge},
              {"count", job.push.count}, {"bytes", job.bytes.size()},
              {"crc32", payloadCrc(job.bytes)}, {"dispatch_readback_ms", job.ms},
              {"payload_hex", std::move(hex)}};
    job = {};
    return Result::success();
}
} // namespace rtapi::vfxbake
