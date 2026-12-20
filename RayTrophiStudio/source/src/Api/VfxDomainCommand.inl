#include "VfxDomainFrames.inl"
#include "VfxDomainPublish.inl"

namespace rtapi::domainfx {
static std::unique_ptr<Capture> active;
static Json status = {{"state", "idle"}};

static void release(SceneData& scene) {
    auto job = std::move(active);
    auto& compute = scene.simulation_world.compute();
    if (job && job->backend == &compute.backend()) {
        compute.synchronize();
        job->runtime.releaseComputeResources(compute, false);
    }
}

static void start(SceneData& scene, const Json& cfg) {
    for (const auto& item : cfg.items()) {
        const auto& k = item.key();
        if (k != "domain" && k != "name" && k != "frames" && k != "fps" && k != "loop") {
            throw std::runtime_error("vfx_capture_unknown_field: " + k);
        }
    }
    auto job = std::make_unique<Capture>();
    job->project = currentProjectPath();
    if (job->project.empty()) {
        throw std::runtime_error("Save the project before creating VFX.");
    }
    if (!cfg.contains("domain") || !cfg["domain"].is_string() ||
        (cfg.contains("name") && !cfg["name"].is_string()) ||
        (cfg.contains("loop") && !cfg["loop"].is_boolean())) {
        throw std::runtime_error("Expected domain and optional name strings, boolean loop.");
    }
    job->domain = cfg.at("domain").get<std::string>();
    job->name = cfg.value("name", std::string());
    const std::string allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-";
    if (job->name.empty()) {
        for (const auto c : job->domain) {
            if (allowed.find(c) != std::string::npos && job->name.size() < 48) {
                job->name += c;
            }
        }
        job->name += "_fx";
    }
    if (job->name.size() > 56 || job->name.find_first_not_of(allowed) != std::string::npos) {
        throw std::runtime_error("Use up to 56 letters A-Z, digits, underscore or hyphen.");
    }
    if ((cfg.contains("frames") && (!cfg["frames"].is_number_integer() ||
         cfg["frames"] < 3 || cfg["frames"] > 80)) ||
        (cfg.contains("fps") && (!cfg["fps"].is_number_integer() ||
         cfg["fps"] < 10 || cfg["fps"] > 60))) {
        throw std::runtime_error("Choose 3-80 frames and 10-60 fps.");
    }
    job->frames = cfg.value("frames", 32);
    job->dt = 1.f / cfg.value("fps", 30);
    job->loop = cfg.value("loop", false);
    auto& compute = scene.simulation_world.compute();
    if (compute.backendType() != ComputeBackendType::VulkanCompute || !compute.supportsDispatch()) {
        throw std::runtime_error("Select Vulkan compute for domain capture.");
    }
    job->backend = &compute.backend();
    auto source = scene.getParticleSimulationSystem();
    if (!source || job->domain.empty()) {
        throw std::runtime_error("Select an active simulation domain.");
    }
    job->source = source;
    const auto& domains = source->gridDomains();
    int index = -1;
    for (size_t i = 0; i < domains.size(); ++i) {
        if (domains[i].name == job->domain) {
            if (index >= 0) {
                throw std::runtime_error("Give the selected domain a unique name.");
            }
            index = int(i);
        }
    }
    if (index < 0 || !domains[index].enabled) {
        throw std::runtime_error("Select an enabled domain in the active system.");
    }
    auto& runtime = job->runtime;
    scene.configureParticleRuntime(runtime);
    runtime.setEnabled(true);
    runtime.physicsSettings() = source->physicsSettings();
    runtime.worldThermal() = source->worldThermal();
    runtime.colliders() = source->colliders();
    auto& desc = runtime.addGridDomain(domains[index]);
    if (desc.backend != SimulationDomainBackend::GPU_Vulkan) {
        throw std::runtime_error("Choose GPU (Vulkan) in the domain settings.");
    }
    if (!desc.fire_enabled) {
        job->volume.kind = "smoke";
        job->volume.code = 1;
    }
    job->gas = simulationDomainHasGas(desc);
    job->matter = simulationDomainHasLiquid(desc);
    if (!job->gas && !job->matter) {
        throw std::runtime_error("Enable gas or liquid transport.");
    }
    const auto maxBytes = job->frames * ((job->gas ? job->volume.stride() : 0) +
        (job->matter ? job->water.stride() + job->grains.stride() : 0));
    if (maxBytes > (64ull << 20)) {
        throw std::runtime_error("Shorten capture to fit 64 MiB.");
    }
    desc.fluid_pending_seed = desc.fluid_pending_seed || desc.fluid_reseed_on_reset ||
        desc.fluid_seed_mode == FluidSeedMode::FillLevel || desc.matter_seed_sources_enabled;
    desc.matter_seed_sources_applied_hash = 0;
    for (auto flow : source->flowSources()) {
        if (flow.domain_index == index) {
            flow.domain_index = 0;
            runtime.flowSources().push_back(std::move(flow));
        }
    }
    runtime.clear();
    job->center = (desc.bounds_min + desc.bounds_max) * .5f;
    const auto span = desc.bounds_max - desc.bounds_min;
    job->half = .5f * (std::max)({span.x, span.y, span.z});
    if (!(job->half >= .05f && job->half <= 50.f && desc.voxel_size > 0)) {
        throw std::runtime_error("Use a domain with a 0.05-50 m half extent.");
    }
    job->radius = (std::min)(desc.voxel_size * .5f, job->half * .25f);
    status = {{"state", "recording"}, {"domain", job->domain}, {"frames", job->frames},
              {"frame", 0}, {"name", job->name}, {"gas", job->gas}, {"matter", job->matter},
              {"max_clip_bytes", maxBytes}, {"project", job->project}};
    active = std::move(job);
}

static Result command(SceneData& scene, const std::string& operation, const Json& cfg, Json& out) {
    if (operation != "capture.start" && !cfg.empty()) {
        return Result::fail("vfx_capture_unexpected_config");
    }
    if (operation == "capture.start") {
        if (active || Game::playtestActive()) {
            return Result::fail("Finish capture or stop Playtest first.");
        }
        start(scene, cfg);
    } else if (operation == "capture.cancel") {
        if (active) {
            release(scene);
            status["state"] = "cancelled";
        }
    } else if (operation == "capture.tick") {
        if (active) {
            try {
                auto& job = *active;
                if (job.project != currentProjectPath() || job.source.expired() ||
                    job.source.lock() != scene.getParticleSimulationSystem() ||
                    job.backend != &scene.simulation_world.compute().backend() ||
                    Game::playtestActive() || renderJobActive()) {
                    throw std::runtime_error("Scene or backend changed. Restart capture.");
                }
                job.advance(scene);
                status["frame"] = job.frame;
                if (job.frame == job.frames) {
                    status = publish(job);
                    release(scene);
                }
            } catch (const std::exception& e) {
                release(scene);
                status["state"] = "failed";
                status["error"] = e.what();
            }
        }
    } else if (operation != "capture.status") {
        return Result::fail("Unknown domain capture operation.");
    }
    if (!active && status.contains("project") && status.at("project") != currentProjectPath()) {
        status = {{"state", "idle"}};
    }
    out = status;
    return Result::success();
}
} // namespace rtapi::domainfx
