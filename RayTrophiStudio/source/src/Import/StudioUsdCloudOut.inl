void loadVolumeBytes(const std::string& file, DensityVolume& dst, ExportScene& scene) {
    std::ifstream input(file, std::ios::binary | std::ios::ate);
    const auto length = input.tellg();
    if (!input || length <= 0 || length > (512ll << 20) ||
        scene.volumeBytes + uint64_t(length) > (1024ull << 20) || scene.volumes.size() >= 256) {
        throw std::runtime_error("Missing or oversized USD volume: " + file);
    }
    dst.bytes.resize(size_t(length));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(dst.bytes.data()), length)) {
        throw std::runtime_error("Cannot read USD volume: " + file);
    }
    scene.volumeBytes += dst.bytes.size();
}

// A fixed-cost preview of the current atmosphere, independent of the editable
// cloud recipe. Grid order matches exportDenseGridToVDB (x fastest).
std::string bakeClouds(UIContext& ctx, ExportScene& scene) {
    const auto& world = ctx.renderer.world;
    const auto& state = world.getClouds();
    auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(::g_backend.get());
    if (!vk) {
        vk = dynamic_cast<Backend::VulkanBackendAdapter*>(::g_viewport_backend.get());
    }
    if (!vk) {
        return "settings_only_no_vulkan";
    }
    float low = 1.e9f, high = -1.e9f;
    for (const auto& layer : state.layers) {
        if (layer.enabled) {
            low = std::min(low, layer.base_altitude_m);
            high = std::max(high, layer.base_altitude_m + layer.thickness_m);
        }
    }
    if (high <= low) {
        return "settings_only_no_density_layer";
    }
    constexpr int nx = 96, ny = 48, nz = 96;
    const float h = std::max(100.f, (high - low) / (ny - 2));
    const auto camera = ctx.scene.camera ? ctx.scene.camera->lookfrom : Vec3(0.f);
    const float x = camera.x - .5f * (nx - 1) * h;
    const float y = low - world.getNishitaParams().altitude - .5f * h;
    const float z = camera.z - .5f * (nz - 1) * h;
    vk->setCloudState(state, world.getCloudTime(), world.cloudWindOffset(),
                      world.cloudWindVelocity());
    std::vector<float> density;
    density.reserve(nx * ny * nz);
    std::vector<Backend::CloudQueryGPU> queries(nx * ny * 12);
    bool occupied = false;
    for (int k = 0; k < nz; k += 12) {
        for (size_t i = 0; i < queries.size(); ++i) {
            auto& q = queries[i];
            q.a[0] = x + h * float(i % nx);
            q.a[1] = y + h * float(i / nx % ny);
            q.a[2] = z + h * float(k + i / (nx * ny));
        }
        std::vector<float> result;
        std::string why;
        if (!vk->sampleClouds(0, 1, queries, result, why) || result.size() != queries.size()) {
            SCENE_LOG_WARN("USD cloud bake unavailable: " + why);
            return "settings_only_sampler_unavailable";
        }
        for (float value : result) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("Invalid GPU cloud density");
            }
            occupied |= value > 1.e-6f;
            density.push_back(std::max(0.f, value));
        }
    }
    if (!occupied) {
        return "settings_only_empty_region";
    }
    namespace fs = std::filesystem;
    auto temp = fs::temp_directory_path() / ("usd-cloud-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(temp)) {
        throw std::runtime_error("Cannot stage cloud field");
    }
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove(path / "density.vdb", ec);
            fs::remove(path, ec);
        }
    } cleanup{temp};
    const auto file = (temp / "density.vdb").string();
    if (!VDBVolumeManager::exportDenseGridToVDB(file, nx, ny, nz, h, x, y, z,
                                                density.data(), nullptr, nullptr, nullptr)) {
        throw std::runtime_error("OpenVDB cloud bake failed");
    }
    DensityVolume snapshot;
    loadVolumeBytes(file, snapshot, scene);
    snapshot.name = "Atmosphere density";
    snapshot.cloudSnapshot = true;
    scene.volumes.push_back(std::move(snapshot));
    return "settings_and_vdb";
}

std::string exportClouds(UIContext& ctx, ExportScene& scene) {
    for (const auto& source : ctx.scene.vdb_volumes) {
        if (!source || !source->visible || source->transient || !source->isLoaded() ||
            source->isProceduralVolume()) {
            continue;
        }
        DensityVolume field;
        field.name = source->name;
        field.placement = rowMajor(source->getTransform());
        field.densityScale = source->density_scale;
        field.grid = activeDensityGrid(source->getFilePath(), {});
        loadVolumeBytes(source->getFilePath(), field, scene);
        scene.volumes.push_back(std::move(field));
    }
    auto settings = ctx.renderer.world.getClouds();
    if (!settings.anyEnabled()) {
        return "none";
    }
    settings.shelter_material_id = -1;
    nlohmann::json recipe;
    atmosphere::cloudsToJson(settings, recipe);
    scene.cloudSettings = recipe.dump();
    auto status = bakeClouds(ctx, scene);
    if (status != "settings_and_vdb") {
        SCENE_LOG_WARN("USD cloud export: " + status);
    }
    return status;
}
