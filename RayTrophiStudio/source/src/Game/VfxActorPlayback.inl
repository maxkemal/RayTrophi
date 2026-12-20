// Compiled on authoring changes. The raster thread sees only numeric layer data.
namespace {
struct ActorPose {
    std::array<float, 3> position{};
    std::array<float, 3> rotation{};
    float scale = 1.f;
    Matrix4x4 basis;
    std::array<float, 3> tint{1.f, 1.f, 1.f};
    float brightness = 1.f;
    float speed = 1.f;

    void set(const Json& actor) {
        tint = actor.value("tint", std::array<float, 3>{1.f, 1.f, 1.f});
        brightness = actor.value("brightness", 1.f);
        speed = actor.value("speed", 1.f);
        position = actor.at("position").get<std::array<float, 3>>();
        rotation = actor.at("rotation").get<std::array<float, 3>>();
        scale = actor.at("scale").get<float>();
        basis = Matrix4x4::composeTRS(Vec3(0, 0, 0), Vec3(rotation[0], rotation[1], rotation[2]),
                                     Vec3(scale, scale, scale));
    }
};

enum class Transport { Playing, Paused, Stopped };

struct ActorLoop {
    std::string source;
    std::string preset;
    bool loop = true;
    bool portal = false;
    Transport state = Transport::Playing;
    double elapsed = 0.;
    double anchor = 0.;

    void advance(double now) {
        if (state == Transport::Playing) {
            elapsed += (now - anchor) * current.speed;
            if (elapsed >= duration) {
                if (loop) {
                    elapsed = std::fmod(elapsed, duration);
                } else {
                    elapsed = 0.;
                    state = Transport::Stopped;
                }
            }
        }
        anchor = now;
    }

    std::string id;
    ActorPose pose;
    ActorPose current;
    std::vector<LiveInstance> layers;
    float duration = 0.f;
};

std::vector<ActorLoop> placed;
std::atomic<bool> actorsActive{false};
Clock::time_point editStart = Clock::now();
double gameTime = 0.;
#ifdef RT_PLAYER
bool simulationClock = true;
#else
bool simulationClock = false;
#endif

double actorTime() {
    return simulationClock ? gameTime :
        std::chrono::duration<double>(Clock::now() - editStart).count();
}
} // namespace

Json actorPlayback() {
    std::lock_guard<std::mutex> lock(guard);
    Json result = Json::object();
    const double now = actorTime();
    for (auto& actor : placed) {
        actor.advance(now);
        const char* state = actor.state == Transport::Playing ? "playing" :
                            actor.state == Transport::Paused ? "paused" : "stopped";
        result[actor.id] = {{"state", state}, {"time_s", actor.elapsed},
                            {"duration_s", actor.duration}, {"portal", actor.portal},
                            {"loop", actor.loop}};
    }
    return result;
}

bool controlActor(const std::string& operation, const Json& config, std::string& error) {
    const bool seek = operation == "actor.seek";
    const bool step = operation == "actor.step";
    if (config.size() != (seek || step ? 2u : 1u) ||
        !config.contains("id") || !config.at("id").is_string()) {
        error = "vfx_actor_invalid_fields";
        return false;
    }
    if (step && (!config.contains("frames") || !config.at("frames").is_number_integer() ||
                 std::abs(config.at("frames").get<double>()) != 1.)) {
        error = "vfx_actor_invalid_step: frames must be -1 or 1";
        return false;
    }
    const auto& id = config.at("id").get_ref<const std::string&>();
    std::lock_guard<std::mutex> lock(guard);
    for (auto& actor : placed) {
        if (actor.id != id) {
            continue;
        }
        if (seek && (!config.contains("time_s") ||
                     !jsonScalar(config.at("time_s"), 0., actor.duration))) {
            error = "vfx_actor_invalid_time: time_s must be between zero and duration_s";
            return false;
        }
        actor.advance(actorTime());
        if (seek || step) {
            // The draw interval is half-open. Keep the endpoint visible without wrapping.
            constexpr double frameSeconds = 1. / 60.;
            const double target = seek ? config.at("time_s").get<double>() :
                actor.elapsed + config.at("frames").get<int>() * frameSeconds;
            const double last = std::nextafter(actor.duration, 0.f);
            actor.elapsed = std::clamp(target, 0., last);
            actor.state = Transport::Paused;
        } else if (operation == "actor.stop") {
            actor.elapsed = 0.;
            actor.state = Transport::Stopped;
        } else if (operation == "actor.pause") {
            if (actor.state == Transport::Playing) {
                actor.state = Transport::Paused;
            }
        } else if (operation == "actor.play") {
            actor.state = Transport::Playing;
        } else {
            error = "vfx_actor_invalid_command";
            return false;
        }
        return true;
    }
    error = "vfx_actor_missing_or_disabled";
    return false;
}

void actorClock(bool simulation) {
    std::lock_guard<std::mutex> lock(guard);
    simulationClock = simulation;
    gameTime = 0.;
    editStart = Clock::now();
    for (auto& actor : placed) {
        actor.current = actor.pose;
        actor.anchor = 0.;
        actor.elapsed = 0.;
        actor.state = Transport::Playing;
    }
}

bool installActors(const Json& resolved, std::string& error) {
    std::vector<ActorLoop> staged;
    size_t count = 0;
    for (const auto& item : resolved.items()) {
        ActorLoop actor;
        actor.id = item.key();
        actor.source = item.value().at("source").get<std::string>();
        actor.preset = item.value().at("preset").get<std::string>();
        actor.loop = item.value().value("loop", true);
        actor.pose.set(item.value());
        actor.current = actor.pose;
        int index = -1;
        for (const auto& layer : item.value().at("layers")) {
            ++index;
            if (!layer.value("enabled", true)) {
                continue;
            }
#ifdef __ANDROID__
            // Standalone clips need desktop texture arrays. Keep unrelated actors alive.
            if (layer.at("action").contains("cache_asset")) {
                continue;
            }
#endif
            if (++count > sharedLimit) {
                error = "vfx_actor_layer_limit: disable a layer or actor (12 active layers)";
                return false;
            }
            auto child = layer.at("action");
            // Authored position belongs to the actor. Layer offsets are local.
            actor.portal |= child.at("kind") == "portal";
            child["position"] = "$position";
            Event event;
            event.normal[1] = 0.f;
            if (!spawn(child, event, true, error, nullptr, &actor.layers)) {
                return false;
            }
            auto& fx = actor.layers.back();
            if (fx.asset && !item.value().contains("loop")) {
                actor.loop = actor.loop && fx.asset->loop;
            }
            fx.preview = false;
            fx.layer = index;
            fx.endScale = layer.value("end_scale", 1.f);
            fx.endEmission = layer.value("end_emission", -1.f);
            fx.style.load(layer);
            actor.duration = (std::max)(actor.duration, fx.duration - fx.age);
        }
        if (!actor.layers.empty()) {
            staged.push_back(std::move(actor));
        }
    }
    std::lock_guard<std::mutex> lock(guard);
    if (placed.empty()) {
        editStart = Clock::now();
        gameTime = 0.;
    }
    const double now = actorTime();
    for (auto& actor : staged) {
        actor.anchor = now;
        for (auto& previous : placed) {
            if (previous.id == actor.id && previous.preset == actor.preset &&
                previous.source == actor.source) {
                previous.advance(now);
                actor.elapsed = previous.state == Transport::Paused ?
                    (std::min)(previous.elapsed, double(std::nextafter(actor.duration, 0.f))) :
                    previous.elapsed;
                actor.state = previous.state;
                actor.advance(now);
                break;
            }
        }
    }
    placed.swap(staged);
    actorsActive.store(!placed.empty());
    return true;
}

void previewActorTransform(const std::string& id, const Json& transform) {
    std::lock_guard<std::mutex> lock(guard);
    for (auto& actor : placed) {
        if (actor.id == id) {
            actor.advance(actorTime());
            if (transform.empty()) {
                actor.current = actor.pose;
            } else {
                actor.current.set(transform);
            }
            break;
        }
    }
}

std::vector<ActorSample> sampleActors(Json* samples) {
    std::vector<ActorSample> result;
    if (!actorsActive.load()) {
        return result;
    }
    std::lock_guard<std::mutex> lock(guard);
    const double now = actorTime();
    for (auto& actor : placed) {
        actor.advance(now);
        if (actor.state == Transport::Stopped) {
            continue;
        }
        const auto& pose = actor.current;
        const float time = static_cast<float>(actor.elapsed);
        for (const auto& layer : actor.layers) {
            const float age = time + layer.age;
            if (age < 0.f || age >= layer.duration) {
                continue;
            }
            Instance draw = layer;
            draw.age = age;
            Json row;
            const bool portal = draw.kind == 10u;
            const bool tinted = portal && pose.tint != Curves::RGB{1.f, 1.f, 1.f};
            applyLayerStyle(layer, draw, samples ? &row : nullptr, tinted ? &pose.tint : nullptr);
            if (portal) {
                draw.emission *= pose.brightness;
            }
            const auto& c = layer.center;
            const auto offset = pose.basis.transform_vector(Vec3(c[0], c[1], c[2]));
            draw.center = {pose.position[0] + offset.x, pose.position[1] + offset.y,
                           pose.position[2] + offset.z};
            draw.radius *= pose.scale;
            if (samples) {
                row["id"] = actor.id;
                row["layer"] = layer.layer;
                row["age_s"] = age;
                row["position"] = draw.center;
                row["rotation"] = pose.rotation;
                row["radius"] = draw.radius;
                row["emission"] = draw.emission;
                row["bloom"] = draw.bloom;
                samples->push_back(std::move(row));
            } else {
                result.push_back({std::move(draw), pose.rotation});
            }
        }
    }
    return result;
}
