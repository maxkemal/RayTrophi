bool validLayerCurves(const Json& curves, bool energy) {
    if (!curves.is_object() || curves.empty()) {
        return false;
    }
    size_t known = 0;
    for (int i = 0; i < (energy ? Curves::Count : Curves::Emission); ++i) {
        const auto name = Curves::names[i];
        if (!curves.contains(name)) {
            continue;
        }
        ++known;
        const auto& curve = curves.at(name);
        if (!curve.is_object() || curve.size() != 2 || !curve.contains("mode") ||
            !curve.contains("keys")) {
            return false;
        }
        const auto& mode = curve.at("mode");
        const auto& keys = curve.at("keys");
        if ((mode != "linear" && mode != "smooth" && mode != "step") ||
            !keys.is_array() || keys.size() < 2 || keys.size() > Curves::limit) {
            return false;
        }
        float previous = -1.f;
        for (const auto& key : keys) {
            if (!key.is_array() || key.size() != 2 || !jsonScalar(key[0], 0., 1.) ||
                !(key[0].get<float>() > previous)) {
                return false;
            }
            previous = key[0].get<float>();
            if (i == Curves::Color ? !jsonVector(key[1], 3, 0., 1.) :
                !jsonScalar(key[1], i == Curves::Scale ? .05 : 0., Curves::maximum[i])) {
                return false;
            }
        }
        if (keys.front()[0] != 0 || keys.back()[0] != 1) {
            return false;
        }
    }
    return known == curves.size();
}

// Private to TransientVfx.cpp. Keep presentation data out of the shared Instance ABI.
bool validate(Json& action, std::string& error) {
    if (!action.is_object() || !action.contains("kind") || action["kind"] != "layers") {
        return validateSingle(action, error);
    }
    if (!jsonOnlyKeys(action, {"type", "kind", "layers"}, error) ||
        !action.contains("type") || action["type"] != "vfx.spawn" ||
        !action.contains("layers") || !action["layers"].is_array() ||
        action["layers"].empty() || action["layers"].size() > sharedLimit) {
        error = "vfx_invalid_layers";
        return false;
    }
    for (auto& entry : action["layers"]) {
        if (!entry.is_object() || !jsonOnlyKeys(entry, {"enabled", "action", "end_scale",
                "end_emission", "color", "curves"}, error) ||
            (entry.contains("enabled") && !entry["enabled"].is_boolean()) ||
            !entry.contains("action") || !entry["action"].is_object()) {
            error = "vfx_invalid_layer";
            return false;
        }
        auto& child = entry["action"];
        if (!validateSingle(child, error)) {
            return false;
        }
        const bool energy = child["kind"] == "plasma" || child["kind"] == "portal";
        if (entry.contains("curves") && !validLayerCurves(entry["curves"], energy)) {
            error = "vfx_invalid_layer_curve";
            return false;
        }
        if ((entry.contains("end_scale") && !jsonScalar(entry["end_scale"], .05, 4.)) ||
            (entry.contains("end_emission") &&
             (!energy || !jsonScalar(entry["end_emission"], 0., 8.))) ||
            (entry.contains("color") && (!energy || !jsonVector(entry["color"], 3, 0., 1.)))) {
            error = "vfx_invalid_layer_style";
            return false;
        }
    }
    return true;
}

void applyLayerStyle(const LiveInstance& fx, Instance& draw, Json* status = nullptr,
                     const Curves::RGB* multiplier = nullptr) {
    if (fx.layer < 0 || (fx.kind == 2u && fx.projectile.hitTime >= 0.f)) {
        return;
    }
    const float u = std::clamp(draw.age / fx.duration, 0.f, 1.f);
    const float t = u * u * (3.f - 2.f * u);
    const auto& style = fx.style;
    draw.radius *= style.scalar(Curves::Scale, u, 1.f + t * (fx.endScale - 1.f));
    draw.bloom = style.scalar(Curves::Bloom, u, draw.bloom);
    if (fx.endEmission >= 0.f) {
        draw.emission += (fx.endEmission - draw.emission) * t;
    }
    draw.emission = style.scalar(Curves::Emission, u, draw.emission);
    const auto& color = style.channels[Curves::Color];
    if (style.custom || !color.keys.empty() || multiplier) {
        auto tint = style.custom ? style.tint : Curves::RGB{1.f, 1.f, 1.f};
        if (!color.keys.empty()) {
            tint = color.sample(u);
        }
        if (multiplier) {
            for (unsigned k = 0; k < 3; ++k) {
                tint[k] *= (*multiplier)[k];
            }
        }
        if (status) {
            (*status)["draw_color"] = tint;
        }
        draw.seed = (fx.seed & 255u) | 0x80000000u;
        for (unsigned k = 0; k < 3; ++k) {
            draw.seed |= static_cast<uint32_t>(127.f * tint[k] + .5f) << (8 + k * 7);
        }
    }
}

// Check capacity before replacing the previous timeline. A rejected edit leaves it intact.
bool publishBatch(std::vector<LiveInstance>& batch, bool replacePreview, std::string& error) {
    std::lock_guard<std::mutex> lock(guard);
    refreshPreview();
    const auto replace = [replacePreview](const LiveInstance& fx) {
        return replacePreview && fx.preview && fx.layer >= 0;
    };
    size_t used = 0;
    size_t ordinary = 0;
    const auto count = [&](const LiveInstance& fx) {
        ++used;
        if (!fx.fractureEffect) {
            ++ordinary;
        }
    };
    for (const auto& fx : instances) {
        if (!replace(fx)) {
            count(fx);
        }
    }
    for (const auto& fx : batch) {
        count(fx);
    }
    if (ordinary > sharedLimit || used > limit) {
        ++rejected;
        error = "vfx_instance_limit";
        return false;
    }
    if (replacePreview) {
        instances.erase(std::remove_if(instances.begin(), instances.end(), replace), instances.end());
    }
    if (instances.empty()) {
        gpuIssue.clear();
    }
    for (auto& fx : batch) {
        instances.push_back(std::move(fx));
    }
    updateWakeTime();
    return true;
}

bool playLayers(const Json& group, const Event& event, bool preview, std::string& error,
                const SceneData* scene, const Json* config = nullptr) {
    const auto& layers = group.at("layers");
    Event origin = event;
    if (config && (!jsonOnlyKeys(*config, {"action", "time_s", "solo", "origin"}, error) ||
        (config->contains("time_s") && !jsonScalar(config->at("time_s"), 0., 631.)) ||
        (config->contains("solo") && (!config->at("solo").is_number_integer() ||
         !jsonScalar(config->at("solo"), 0., double(layers.size() - 1)))) ||
        (config->contains("origin") && !jsonVector(config->at("origin"), 3, -1.e6, 1.e6)))) {
        error = "vfx_invalid_layer_preview";
        return false;
    }
    if (config && config->contains("origin")) {
        for (int k = 0; k < 3; ++k) {
            origin.position[k] = config->at("origin")[k].get<float>();
        }
    }
    const int solo = config ? config->value("solo", -1) : -1;
    const bool frozen = config && config->contains("time_s");
    std::vector<LiveInstance> batch;
    batch.reserve(layers.size());
    for (size_t index = 0; index < layers.size(); ++index) {
        const auto& entry = layers[index];
        if (solo >= 0 ? int(index) != solo : !entry.value("enabled", true)) {
            continue;
        }
        const auto& child = entry.at("action");
        Event trigger = origin;
        if (config && child.at("kind") == "flash" && child.contains("wind")) {
            trigger.normal[1] = 0.f;
        }
        const size_t before = batch.size();
        if (!spawn(child, trigger, preview, error, scene, &batch)) {
            return false;
        }
        if (batch.size() == before) {
            continue; // Event filter, e.g. below an impact threshold.
        }
        auto& fx = batch.back();
        fx.layer = static_cast<int>(index);
        fx.frozen = frozen;
        fx.endScale = entry.value("end_scale", 1.f);
        fx.endEmission = entry.value("end_emission", -1.f);
        fx.style.load(entry);
        if (frozen) {
            fx.age += config->at("time_s").get<float>();
            if (fx.kind == 11u) {
                fx.projectile.step(fx, 0.f, scene);
            }
            if (fx.age < 0.f || fx.age >= fx.duration) {
                batch.pop_back();
            }
        }
    }
    return publishBatch(batch, config != nullptr, error);
}
