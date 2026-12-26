// Project files retain the source path. Keep imported grids under the Studio
// profile and never trust USD layer names as destination file paths.
struct CloudImport {
    UIContext& ctx;
    std::vector<std::shared_ptr<VDBVolume>> staged;
    std::filesystem::path directory;
    atmosphere::CloudState settings;
    std::string status = "none";
    bool restore = false;
    bool committed = false;
    bool cpuOnly = false;
    bool changed = false;
    atmosphere::CloudState previous;

    ~CloudImport() {
        if (!committed) {
            for (auto& vol : staged) {
                vol->unload();
            }
            if (!directory.empty()) {
                std::error_code ignored;
                std::filesystem::remove_all(directory, ignored);
            }
        }
    }

    void createCache() {
        std::unique_ptr<char, decltype(&SDL_free)> pref(
            SDL_GetPrefPath("RayTrophi", "Studio"), &SDL_free);
        if (!pref) {
            throw std::runtime_error("Cannot locate the Studio volume directory");
        }
        auto parent = std::filesystem::path(
            std::u8string_view(reinterpret_cast<const char8_t*>(pref.get()))) / "UsdVolumes";
        std::filesystem::create_directories(parent);
        std::random_device random;
        auto path = parent / (std::to_string(random()) + "_" + std::to_string(random()));
        if (!std::filesystem::create_directory(path)) {
            throw std::runtime_error("Cannot reserve a Studio volume directory");
        }
        directory = path;
    }

    void prepare(const Model& model) {
        if (!model.cloudSettings.empty()) {
            std::string error;
            auto json = Json::parse(model.cloudSettings);
            if (!json.is_object() || !atmosphere::cloudsFromJson(json, settings, &error)) {
                throw std::runtime_error("Invalid USD cloud recipe: " + error);
            }
            settings.shelter_material_id = -1;
            // Import is additive. Do not replace the destination weather system.
            previous = ctx.renderer.world.getClouds();
            restore = !previous.anyEnabled();
            status = restore ? "editable" : "existing_sky_kept";
        }
        staged.reserve(model.volumes.size());
        for (const auto& field : model.volumes) {
            if (restore && field.cloudSnapshot) {
                continue;
            }
            if (directory.empty()) {
                createCache();
            }
            auto path = directory / ("V" + std::to_string(staged.size()) + ".vdb");
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(field.bytes.data()), field.bytes.size());
            file.close();
            if (!file.good()) {
                throw std::runtime_error("Cannot store imported VDB");
            }
            activeDensityGrid(path.string(), field.grid);
            auto& vol = staged.emplace_back(std::make_shared<VDBVolume>());
            if (!vol->loadVDB(path.string())) {
                throw std::runtime_error("Cannot decode USD density: " + field.name);
            }
            vol->name = field.name;
            vol->setTransform(engineMatrix(field.placement));
            vol->density_scale = field.densityScale;
            vol->setShader(vol->hasGrid("temperature") ? VolumeShader::createFirePreset()
                                                       : VolumeShader::createSmokePreset());
            if (!vol->uploadToGPU()) {
                cpuOnly = true;
            }
            if (field.cloudSnapshot) {
                status = "snapshot";
            }
        }
        ctx.scene.vdb_volumes.reserve(ctx.scene.vdb_volumes.size() + staged.size());
    }

    void rollback() {
        if (changed) {
            ctx.renderer.world.setClouds(previous);
            ::markWorldDirty();
        }
    }

    void publish(const std::string& prefix) {
        if (restore) {
            std::string error;
            if (!ctx.renderer.world.setClouds(settings, &error)) {
                throw std::runtime_error("Cannot apply USD clouds: " + error);
            }
            changed = true;
            ::markWorldDirty();
        }
        for (size_t i = 0; i < staged.size(); ++i) {
            auto& vol = staged[i];
            vol->name = prefix + "_Volume" + std::to_string(i) + "_" + vol->name;
            ctx.scene.addVDBVolume(vol);
            ctx.scene.world.objects.push_back(vol);
        }
        if (!staged.empty()) {
            g_gas_volumes_dirty = true;
            g_vulkan_rebuild_pending = true;
            g_optix_rebuild_pending = true;
            g_viewport_raster_rebuild_pending = true;
        }
    }
};

CloudImport* importingClouds = nullptr;
