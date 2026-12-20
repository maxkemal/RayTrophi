// Owned by the game.effects module. Playback time stays out of the RTP.
namespace VfxActors {
const Json& catalog() {
#include "VfxLibrary.inl"
    static const bool valid = [] {
        for (const auto& item : items) {
            auto action = item.at("preset").at("actions").front();
            std::string reason;
            if (!TransientVfx::validateAction(action, reason)) {
                SCENE_LOG_ERROR("VFX Library " + item.at("id").get<std::string>() + ": " + reason);
                return false;
            }
        }
        return true;
    }();
    static const Json empty = Json::array();
    return valid ? items : empty;
}

namespace {
Json emptyDocument() {
    return {{"actors", Json::object()}, {"favorites", Json::array()}};
}

Json authored = emptyDocument();
std::string selected;

const Json* lookup(const Json& presets, const std::string& source, const std::string& name) {
    if (source == "project" && presets.contains(name)) {
        return &presets.at(name);
    }
    if (source == "builtin") {
        for (const auto& item : catalog()) {
            if (item.at("id") == name) {
                return &item.at("preset");
            }
        }
    }
    return nullptr;
}

bool resolve(const Json& doc, const Json& presets, std::string& error) {
    if (!doc.is_object() || doc.size() != 2 || !doc.contains("actors") ||
        !doc.at("actors").is_object() || doc.at("actors").size() > 256 ||
        !doc.contains("favorites") || !doc.at("favorites").is_array() ||
        doc.at("favorites").size() > 512) {
        error = "vfx_actor_invalid_document";
        return false;
    }
    for (const auto& key : doc.at("favorites")) {
        if (!key.is_string() || key.get_ref<const std::string&>().size() > 80) {
            error = "vfx_invalid_favorite";
            return false;
        }
    }
    Json resolved = Json::object();
    for (const auto& entry : doc.at("actors").items()) {
        const auto& a = entry.value();
        if (!validPresetName(entry.key()) || !a.is_object() || !jsonOnlyKeys(a,
                {"source", "preset", "enabled", "position", "rotation", "scale",
                 "speed", "brightness", "tint", "loop"}, error) ||
            !a.contains("source") || !a.at("source").is_string() ||
            !a.contains("preset") || !a.at("preset").is_string() ||
            !a.contains("enabled") || !a.at("enabled").is_boolean() ||
            !a.contains("position") || !jsonVector(a.at("position"), 3, -1.e6, 1.e6) ||
            !a.contains("rotation") || !jsonVector(a.at("rotation"), 3, -36000., 36000.) ||
            !a.contains("scale") || !jsonScalar(a.at("scale"), .01f, 100.)) {
            error = "vfx_actor_invalid_transform: " + entry.key();
            return false;
        }
        if ((a.contains("speed") && !jsonScalar(a.at("speed"), .01f, 8.)) ||
            (a.contains("brightness") && !jsonScalar(a.at("brightness"), 0., 8.)) ||
            (a.contains("tint") && !jsonVector(a.at("tint"), 3, 0., 1.)) ||
            (a.contains("loop") && !a.at("loop").is_boolean())) {
            error = "vfx_actor_invalid_settings: expected speed 0.01..8, brightness 0..8, "
                    "tint RGB 0..1 and boolean loop for " + entry.key();
            return false;
        }
        const auto name = a.at("preset").get<std::string>();
        const auto* preset = lookup(presets, a.at("source").get<std::string>(), name);
        if (!preset) {
            error = "vfx_actor_missing_preset: " + name + " (" + entry.key() + ")";
            return false;
        }
        const auto& actions = preset->at("actions");
        if (actions.size() != 1 || actions.front().at("type") != "vfx.spawn") {
            error = "vfx_actor_requires_one_vfx_action: " + name;
            return false;
        }
        const auto& action = actions.front();
        Json layers = action.at("kind") == "layers" ? action.at("layers") :
                      Json::array({Json{{"action", action}}});
        for (const auto& layer : layers) {
            const auto& child = layer.at("action");
            // Cached volume/point clips have the same authored transform and duration
            // contract as procedural layers, so they can be placed and scrubbed as
            // actors. Projectile layers still need target/velocity simulation and
            // cannot be represented by an actor transform alone.
            if (child.at("kind") == "plasma") {
                error = "vfx_actor_requires_procedural_non_projectile: " + name;
                return false;
            }
        }
        if (a.at("enabled").get<bool>()) {
            resolved[entry.key()] = a;
            resolved[entry.key()]["layers"] = std::move(layers);
        }
    }
    return TransientVfx::installActors(resolved, error);
}
} // namespace

float extent(const Json& actor) {
    const auto* preset = lookup(authoredEffects(), actor.value("source", ""),
                                actor.value("preset", ""));
    if (!preset) {
        return 1.f;
    }
    const auto& action = preset->at("actions").front();
    float radius = .05f;
    const auto include = [&](const Json& child, float peak) {
        const auto defaults = TransientVfx::defaults(child.at("kind").get<std::string>());
        float offset = 0.f;
        if (child.contains("offset")) {
            for (const auto& c : child.at("offset")) {
                offset = (std::max)(offset, std::abs(c.get<float>()));
            }
        }
        radius = (std::max)(radius, offset + peak * child.value("radius", defaults.radius));
    };
    if (action.at("kind") == "layers") {
        for (const auto& layer : action.at("layers")) {
            if (!layer.value("enabled", true)) {
                continue;
            }
            float peak = (std::max)(1.f, layer.value("end_scale", 1.f));
            if (layer.contains("curves") && layer.at("curves").contains("scale")) {
                peak = 0.f;
                for (const auto& key : layer.at("curves").at("scale").at("keys")) {
                    peak = (std::max)(peak, key[1].get<float>());
                }
            }
            include(layer.at("action"), peak);
        }
    } else {
        include(action, 1.f);
    }
    return radius * actor.value("scale", 1.f);
}

const Json& document() {
    return authored;
}

const std::string& selection() {
    return selected;
}

bool select(const std::string& id, std::string& error) {
    if (!id.empty() && !authored.at("actors").contains(id)) {
        error = "vfx_actor_not_found";
        return false;
    }
    selected = id;
    return true;
}

bool apply(const Json& doc, std::string& error) {
    if (!resolve(doc, authoredEffects(), error)) {
        return false;
    }
    authored = doc;
    if (!authored.at("actors").contains(selected)) {
        selected.clear();
    }
    return true;
}

bool refresh(const Json& presets, std::string& error) {
    return authored.at("actors").empty() || resolve(authored, presets, error);
}

void reset() {
    std::string error;
    VfxActors::apply(emptyDocument(), error);
    selected.clear();
}

void save(Json& fragment) {
    if (!authored.at("actors").empty() || !authored.at("favorites").empty()) {
        fragment["vfx_actors"] = authored;
    }
}

void load(const Json& design, std::string& error) {
    if (design.contains("vfx_actors")) {
        VfxActors::apply(design.at("vfx_actors"), error);
    }
}

bool command(const std::string& op, const Json& config, std::string& error) {
    if (config.contains("id") && !config.at("id").is_string()) {
        error = "vfx_actor_invalid_id";
        return false;
    }
    const auto id = config.value("id", std::string());
    if (op == "actor.select") {
        return config.size() == 1 && config.contains("id") && select(id, error);
    }
    Json doc = authored;
    auto& actors = doc["actors"];
    std::string next = selected;
    if (op == "library.favorite") {
        if (config.size() != 3 || !config.contains("source") || !config.contains("preset") ||
            !config.contains("value") || !config.at("source").is_string() ||
            !config.at("preset").is_string() || !config.at("value").is_boolean()) {
            error = "vfx_invalid_favorite";
            return false;
        }
        const auto source = config.at("source").get<std::string>();
        const auto name = config.at("preset").get<std::string>();
        const auto key = source + ":" + name;
        auto& favorites = doc["favorites"];
        const auto it = std::find(favorites.begin(), favorites.end(), key);
        if (config.at("value").get<bool>()) {
            if (!lookup(authoredEffects(), source, name)) {
                error = "vfx_library_unknown_id";
                return false;
            }
            if (it == favorites.end()) {
                favorites.push_back(key);
            }
        } else if (it != favorites.end()) {
            favorites.erase(it);
        }
    } else {
        const bool create = op == "actor.create";
        const bool duplicate = op == "actor.duplicate";
        if (!create && !actors.contains(id)) {
            error = "vfx_actor_not_found";
            return false;
        }
        if (create || duplicate) {
            Json actor;
            if (duplicate) {
                if (config.size() != 1) {
                    error = "vfx_actor_invalid_fields";
                    return false;
                }
                actor = actors.at(id);
            } else {
                if (config.contains("id") || !config.contains("preset") ||
                    !jsonOnlyKeys(config, {"preset", "source", "position", "rotation",
                                           "scale", "enabled", "speed", "brightness",
                                           "tint", "loop"}, error)) {
                    error = "vfx_actor_invalid_fields";
                    return false;
                }
                actor = {{"source", "builtin"}, {"position", {0, 0, 0}},
                         {"rotation", {0, 0, 0}}, {"scale", 1.0}, {"enabled", true}};
                actor.update(config);
            }
            for (int n = 1; ; ++n) {
                next = "vfx_" + std::to_string(n);
                if (!actors.contains(next)) {
                    break;
                }
            }
            actors[next] = std::move(actor);
        } else if (op == "actor.update") {
            if (config.size() < 2 || !jsonOnlyKeys(config, {"id", "position", "rotation",
                    "scale", "enabled", "source", "preset", "speed", "brightness",
                    "tint", "loop"}, error)) {
                error = "vfx_actor_invalid_fields";
                return false;
            }
            for (const auto& field : config.items()) {
                if (field.key() != "id") {
                    actors[id][field.key()] = field.value();
                }
            }
        } else if (op == "actor.delete" && config.size() == 1) {
            actors.erase(id);
            if (id == selected) {
                next.clear();
            }
        } else {
            error = "vfx_actor_invalid_command";
            return false;
        }
    }
    if (!VfxActors::apply(doc, error)) {
        return false;
    }
    selected = next;
    return true;
}
} // namespace VfxActors
