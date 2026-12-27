// Included by PlayerAtmosphere.cpp. Studio uses the same validated commands,
// clock, field and checkpoints. No Player display host or direct file writer.
namespace {
struct StudioClock {
    bool running = false;
    bool started = false;
    bool inPlaytest = false;
    bool previewBeforePlaytest = false;
    float last = 0.0f;
    float offset = 0.0f;
    float wind = -1.0f;
    double elapsed = 0;
    std::uint64_t geometry = 0;
    std::uint64_t clouds = 0;
    std::optional<Json> playbackUndo;
};

StudioClock studio;
Json studioProfiles = Json::object();
std::uint64_t studioRevision = 0;

void ensureStudioSession(UIContext& ctx) {
    if (session.owner == &ctx && session.project == ctx.active_model_path) {
        return;
    }
    studio = {};
    ++studioRevision;
    openPlayerAtmosphere(ctx, Json::object());
}

Json startupSettings(UIContext& ctx) {
    // World already serializes authored climate, clouds, surface and sky.
    // Store only the dynamic controls so later World edits are not masked.
    const auto& s = session.current;
    Json settings = {{"auto_surface", s.autoSurface}};
    if (ctx.renderer.world.getMode() == WORLD_MODE_NISHITA) {
        settings["cycle"] = s.cycle;
        settings["day_minutes"] = s.dayMinutes;
        if (s.cycle) {
            settings["hour"] = s.hour;
            settings["peak"] = s.peak;
            settings["noon_azimuth"] = s.noonAzimuth;
            settings["sun_intensity"] = s.daylight;
        }
    }
    return settings;
}

// Snow and frost ramps adapted from ProcThreeTree src/phenology.js (MIT).
// Copyright 2026 SamG-Coder and contributors. See assets/licenses/procthreetree.
// The temperature endpoints are a Studio temperate-climate art preset.
Json seasonWeatherPatch(const Json& config) {
    require(config.size() == 1 && config.contains("day") &&
            config.at("day").is_number_integer() && config.at("day") >= 1 &&
            config.at("day") <= 365, "Expected a whole day from 1 to 365");
    const int day = config.at("day").get<int>();
    const auto ramp = [](int d, int first, int last) {
        return std::clamp(double(d - first) / (last - first), 0.0, 1.0);
    };
    const int winter = day > 180 ? day - 365 : day;
    const double cover = ramp(winter, -31, 16) * (1 - ramp(winter, 49, 85));
    const double snow = cover * cover * (3 - 2 * cover);
    const double frost = day > 288 ? ramp(day, 288, 330) : 1 - ramp(day, 60, 104);
    const double summer = ramp(day, 95, 175) * (1 - ramp(day, 230, 300));
    return {{"temperature_c", 9.0 + 14.0 * summer - 15.0 * frost},
            {"surface", snow > 0 ? "snow" : "none"}, {"amount", snow},
            {"auto_surface", true}};
}
} // namespace

void invalidateStudioAtmosphere() {
    session.owner = nullptr;
    studio = {};
}

float studioWindTime() {
    return studio.wind;
}

float studioAtmosphereFrame(UIContext& ctx, float timeline, float dt, bool allowPreview,
                            bool& redraw) {
    ensureStudioSession(ctx);
    auto& world = ctx.renderer.world;
    const auto& scene = ctx.scene;
    const bool playtest = Game::playtestActive();
    if (playtest && !studio.inPlaytest) {
        studio.previewBeforePlaytest = studio.running;
        studio.inPlaytest = true;
        studio.offset = 0.0f;
        studio.last = timeline;
        studio.started = true;
    } else if (!playtest && studio.inPlaytest) {
        studio.inPlaytest = false;
        studio.running = studio.previewBeforePlaytest;
        studio.previewBeforePlaytest = false;
        studio.offset = 0.0f;
        studio.last = timeline;
        studio.started = true;
        if (!studio.running) {
            studio.wind = -1.0f;
        }
    }
    const float change = studio.started ? timeline - studio.last : 0.0f;
    const bool seek = change < 0 || change > 0.25f;
    const bool manual = !playtest && (change != 0 || !allowPreview);
    if (manual) {
        studio.running = false;
        studio.offset = 0;
    }
    const bool previewTick = !playtest && studio.running;
    const float delta =
        previewTick ? std::clamp(dt, 0.0f, 0.25f) : (seek ? 0.0f : change);
    if (previewTick) {
        studio.elapsed += delta;
        studio.offset += delta;
        redraw = true;
    } else if (playtest && delta > 0.0f) {
        redraw = true;
    }
    const float time = timeline + studio.offset;
    const float previousWind = studio.wind;
    if (manual) {
        studio.wind = -1.0f;
    } else if ((previewTick || (playtest && delta > 0.0f)) &&
               (studio.wind < 0 || stepPlayerWind(delta))) {
        studio.wind = time;
    }
    const auto generation = g_scene_geometry_generation.load(std::memory_order_acquire);
    const bool changed = (delta == 0 && generation != studio.geometry) ||
        (delta == 0 && world.cloudRevision() != studio.clouds);
    const auto previous = atmosphere::surface::snapshot();
    if (seek || changed || !scene.camera) {
        if (previous) {
            atmosphere::surface::reset();
        }
    }
    if (delta > 0) {
        tickPlayerAtmosphere(ctx, delta);
    } else if (scene.camera) {
        // Keep manual edits and paused camera scrolling visible without
        // integrating deposition, drying or the day/night clock.
        const auto& eye = scene.camera->lookfrom;
        atmosphere::surface::step(world, eye.x, eye.z, 0, session.current.autoSurface,
                                  session.current.effective == "low", scene.world);
    }
    redraw |= previous != atmosphere::surface::snapshot() || previousWind != studio.wind;
    studio.geometry = generation;
    // pushCloudState sees the same timestamp and skips a second packet update.
    // Account for the clock's revision here so Pause preserves the wet field.
    world.setCloudTime(time);
    studio.clouds = world.cloudRevision();
    studio.started = true;
    studio.last = timeline;
    return time;
}

Json studioAtmosphereCommand(UIContext& ctx, const std::string& operation, const Json& patch) {
    require(patch.is_object(), "Expected a configuration object");
    ensureStudioSession(ctx);
    const bool preview = operation == "preview";
    const bool startup = operation == "startup";
    const bool season = operation == "season";
    const bool field = operation == "field_capture" || operation == "field_restore" ||
                       operation == "field_object_snow" || operation == "field_sample";
    const bool profile = operation == "profile_save" || operation == "profile_delete" ||
                         operation == "profile_list" || operation == "profile_load";
    const bool edit = operation == "apply" || operation == "preset" ||
                      operation == "reset" || operation == "undo" || operation == "profile_load";
    const bool lens = operation == "lens_set" || operation == "lens_clear" ||
                      operation == "lens_undo";
    require(preview || startup || season || field || profile || edit || lens || operation == "status",
            "Unknown Studio atmosphere operation");
    if (preview || startup) {
        require(patch.size() == 1 && patch.contains("enabled") && patch.at("enabled").is_boolean(),
                "Supply enabled as a boolean");
        if (preview) {
            studio.running = patch.at("enabled").get<bool>();
            if (studio.inPlaytest) {
                studio.previewBeforePlaytest = studio.running;
            }
        } else {
            studio.playbackUndo = ctx.renderer.world.atmosphere_playback;
            session.undo = Checkpoint{capture(ctx), session.current, thunderConfig(ctx)};
            ctx.renderer.world.atmosphere_playback =
                patch.at("enabled").get<bool>() ? startupSettings(ctx) : Json(nullptr);
        }
    }
    const auto command = preview || startup ? "status" : season ? "apply" : operation;
    const auto config = preview || startup ? Json::object() :
                        season ? seasonWeatherPatch(patch) : patch;
    auto out = playerAtmosphereCommand(ctx, "atmosphere." + command, config,
                                       studioProfiles, [] {});
    if (edit || season) {
        if (operation == "undo" && studio.playbackUndo) {
            ctx.renderer.world.atmosphere_playback = *studio.playbackUndo;
            out["has_playback"] = !studio.playbackUndo->is_null();
        }
        studio.playbackUndo.reset();
    }
    if (field) {
        return out;
    }
    if (operation == "reset" || operation == "undo") {
        atmosphere::surface::reset();
        studio.running = false;
        studio.wind = -1;
        studio.offset = 0;
        studio.elapsed = 0;
        out["surface_field"] = atmosphere::surface::status();
    }
    out["preview"] = studio.running;
    out["preview_seconds"] = studio.elapsed;
    out["studio_revision"] = studioRevision;
    return out;
}
