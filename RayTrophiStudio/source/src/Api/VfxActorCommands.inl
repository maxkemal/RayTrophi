namespace {
Result readVfxLibrary(const nlohmann::json& config, nlohmann::json& output) {
    if (!config.empty() && (config.size() != 1 || !config.contains("id") ||
                            !config.at("id").is_string())) {
        return Result::fail("vfx_library_invalid_config");
    }
    const auto& items = Game::VfxActors::catalog();
    if (config.empty()) {
        output = {{"items", items}};
        return Result::success();
    }
    for (const auto& item : items) {
        if (item.at("id") == config.at("id")) {
            output = item;
            return Result::success();
        }
    }
    return Result::fail("vfx_library_unknown_id");
}

Result vfxActorCommand(const std::string& operation, const nlohmann::json& config,
                       nlohmann::json& output) {
    namespace Actors = Game::VfxActors;
    if (operation == "actor.playback") {
        if (!config.empty()) {
            return Result::fail("vfx_actor_invalid_fields");
        }
        output = {{"playback", Game::TransientVfx::actorPlayback()}};
        return Result::success();
    }
    if (operation == "actor.samples") {
        if (!config.empty()) {
            return Result::fail("vfx_actor_invalid_fields");
        }
        auto samples = nlohmann::json::array();
        Game::TransientVfx::sampleActors(&samples);
        output = {{"samples", std::move(samples)}};
        return Result::success();
    }
    if (operation == "actor.list") {
        if (!config.empty()) {
            return Result::fail("vfx_actor_invalid_fields");
        }
    } else {
#ifdef RT_PLAYER
        return Result::fail("vfx_actor_studio_only");
#else
        if (Game::playtestActive()) {
            return Result::fail("stop Playtest before editing VFX actors");
        }
        if (operation == "actor.play" || operation == "actor.pause" ||
            operation == "actor.stop" || operation == "actor.seek" || operation == "actor.step") {
            std::string error;
            if (!Game::TransientVfx::controlActor(operation, config, error)) {
                return Result::fail(error);
            }
            output = {{"playback", Game::TransientVfx::actorPlayback()}};
            return Result::success();
        }
        if (operation == "actor.focus") {
            if (config.size() != 1 || !config.contains("id") || !config.at("id").is_string() ||
                !g_ctx->scene.camera) {
                return Result::fail("vfx_actor_invalid_focus");
            }
            const auto& actors = Actors::document().at("actors");
            const auto id = config.at("id").get<std::string>();
            if (!actors.contains(id)) {
                return Result::fail("vfx_actor_not_found");
            }
            const auto& actor = actors.at(id);
            const auto p = actor.at("position").get<std::array<float, 3>>();
            const Vec3 center(p[0], p[1], p[2]);
            const auto& camera = *g_ctx->scene.camera;
            const auto direction = camera.lookfrom - camera.lookat;
            if (direction.length_squared() < 1.e-8f) {
                return Result::fail("vfx_actor_invalid_camera");
            }
            const float distance = (std::max)(.5f, 4.f * Actors::extent(actor));
            auto moved = setCameraPosition(center + direction.normalize() * distance);
            if (!moved.ok) {
                return moved;
            }
            moved = setCameraTarget(center);
            if (!moved.ok) {
                return moved;
            }
        } else {
            const auto before = Actors::document();
            std::string error;
            if (!Actors::command(operation, config, error)) {
                return Result::fail(error.empty() ? "vfx_actor_invalid_fields" : error);
            }
            if (!Actors::selection().empty() && (operation == "actor.create" ||
                operation == "actor.select" || operation == "actor.duplicate")) {
                g_ctx->selection.clearSelection();
                g_ctx->selection.show_gizmo = true;
            }
            const auto& after = Actors::document();
            if (before != after) {
                Game::recordDesignEdit(g_history, "VFX " + operation, before, after, Actors::apply);
                ProjectManager::getInstance().markModified();
            }
        }
#endif
    }
    output = Actors::document();
    output["selected"] = Actors::selection();
    return Result::success();
}
} // namespace
