namespace rtapi::domainfx {
struct Publication {
    fs::path folder;
    std::vector<fs::path> files;
    bool committed = false;

    ~Publication() {
        if (!committed && !folder.empty()) {
            std::error_code ec;
            for (const auto& file : files) {
                fs::remove(file, ec);
            }
            fs::remove(folder, ec);
        }
    }

    std::string reserve(const Capture& job) {
        const auto root = fs::canonical(AppRuntime::projectPathFromUtf8(job.project)).parent_path();
        const auto fx = root / "fx";
        fs::create_directory(fx);
        if (fs::canonical(fx) != fx) {
            throw std::runtime_error("vfx_asset_outside_project");
        }
        for (int i = 1; i <= 9999; ++i) {
            const auto id = job.name + (i == 1 ? "" : "_" + std::to_string(i));
            const auto candidate = fx / ("capture_" + id);
            if (!Game::authoredEffects().contains(id) && fs::create_directory(candidate)) {
                folder = candidate;
                return id;
            }
        }
        throw std::runtime_error("vfx_capture_choose_another_name");
    }

    std::string write(const Capture& job, Track& track) {
        track.data.resize(job.frames * track.stride(), 0);
        const auto digest = rtutil::Sha256::hash(track.data.data(), track.data.size());
        constexpr char hex[] = "0123456789abcdef";
        std::string hash;
        for (auto byte : digest) {
            hash += hex[byte >> 4];
            hash += hex[byte & 15];
        }
        const Json recipe = {{"domain", job.domain}, {"dt", job.dt},
                             {"center", {job.center.x, job.center.y, job.center.z}},
                             {"half_extent_m", job.half}, {"radius_m", job.radius}};
        const auto meta = Json{{"kind", track.kind}, {"duration_s", job.frames * job.dt},
                               {"recipe", recipe}, {"sha256", hash}}.dump();
        if (meta.size() > 16384) {
            throw std::runtime_error("vfx_capture_metadata_too_long");
        }
        const auto crc = Fx::assetCrc(track.data.data(), track.data.size(),
            Fx::assetCrc(reinterpret_cast<const uint8_t*>(meta.data()), meta.size()));
        std::array<uint8_t, 32> header{};
        std::memcpy(header.data(), "RTVFX004", 8);
        const uint32_t words[] = {track.edge, uint32_t(job.frames), crc, track.code,
                                  track.format | (job.loop ? 65536u : 0u), uint32_t(meta.size())};
        for (size_t i = 0; i < 6; ++i) {
            for (size_t j = 0; j < 4; ++j) {
                header[8 + 4 * i + j] = uint8_t(words[i] >> (8 * j));
            }
        }
        const auto file = folder / (std::string(track.kind) + ".rtvfx");
        files.push_back(file);
        std::ofstream out(file, std::ios::binary);
        out.write(reinterpret_cast<const char*>(header.data()), header.size());
        out.write(meta.data(), meta.size());
        out.write(reinterpret_cast<const char*>(track.data.data()), track.data.size());
        out.close();
        if (!out) {
            throw std::runtime_error("vfx_capture_check_free_space");
        }
        const auto path = "fx/" + folder.filename().string() + "/" + file.filename().string();
        std::shared_ptr<const Fx::Asset> check;
        if (auto issue = Fx::openAsset(path, check, true)) {
            throw std::runtime_error(issue);
        }
        return path;
    }
};

Json publish(Capture& job) {
    if (job.matter && job.water.data.empty() && job.grains.data.empty()) {
        throw std::runtime_error("Add a liquid or DEM source, or disable the empty liquid lane.");
    }
    if (job.gas && std::none_of(job.volume.data.begin(), job.volume.data.end(),
                                [](uint8_t value) { return value != 0; })) {
        throw std::runtime_error("Add a gas source or disable the empty gas lane.");
    }
    Publication transaction;
    const auto id = transaction.reserve(job);
    Json layers = Json::array(), paths = Json::array();
    for (auto* track : {&job.volume, &job.water, &job.grains}) {
        if (!track->data.empty()) {
            const auto path = transaction.write(job, *track);
            paths.push_back(path);
            Json action = {{"type", "vfx.spawn"}, {"kind", track->kind},
                           {"playback", "cache"}, {"cache_asset", path},
                           {"position", "$position"}, {"radius", job.half},
                           {"duration_s", job.frames * job.dt}};
            layers.push_back({{"action", std::move(action)}});
        }
    }
    const Json group = {{"type", "vfx.spawn"}, {"kind", "layers"}, {"layers", layers}};
    const auto before = Game::authoredEffects();
    auto after = before;
    after[id] = {{"description", "Recorded domain visuals. No live physics."},
                 {"actions", Json::array({group})}};
    Json result = {{"state", "complete"}, {"ok", true}, {"id", id}, {"clips", paths},
                   {"frame", job.frame}, {"frames", job.frames}, {"project", job.project}};
    std::string error;
    if (!Game::setAuthoredEffects(after, error)) {
        throw std::runtime_error(error);
    }
    try {
        Game::recordDesignEdit(g_history, "Create VFX", before, after, Game::setAuthoredEffects);
        ProjectManager::getInstance().markModified();
    } catch (...) {
        Game::setAuthoredEffects(before, error);
        throw;
    }
    transaction.committed = true;
    return result;
}
} // namespace rtapi::domainfx
