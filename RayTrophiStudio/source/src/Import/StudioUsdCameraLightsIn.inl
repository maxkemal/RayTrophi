Vec3 viewAxis(const ViewMatrix& m, int column) {
    return Vec3(m[column], m[column + 4], m[column + 8]);
}

struct ImportedViews {
    std::vector<std::shared_ptr<Camera>> cameras;
    std::vector<std::shared_ptr<Light>> lights;
    std::map<std::string, ObjectAnimationTrack> tracks;
    size_t oldCameras = 0, oldLights = 0, oldActive = 0;
    std::shared_ptr<Camera> prior;
    std::vector<std::string> trackNames;

    void prepare(SceneData& scene, const Model& model, const std::string& prefix) {
        oldCameras = scene.cameras.size();
        oldLights = scene.lights.size();
        oldActive = scene.active_camera_index;
        prior = scene.camera;
        auto frameAt = [&](double t) {
            const double f = t * std::max(1, render_settings.animation_fps) /
                             model.timeCodesPerSecond;
            if (!std::isfinite(f) || std::abs(f) > 10000000.) {
                throw std::runtime_error("USD camera/light key outside timeline range");
            }
            return int(std::round(f));
        };
        auto key = [&](const std::string& name, double time) -> Keyframe& {
            auto& track = tracks[name];
            track.object_name = name;
            const int f = frameAt(time);
            if (track.keyframes.empty() || track.keyframes.back().frame != f) {
                track.keyframes.emplace_back(f);
            }
            return track.keyframes.back();
        };
        for (const auto& src : model.cameras) {
            const auto& lens = src.lens;
            auto eye = viewAxis(lens.pose, 3);
            auto target = eye - viewAxis(lens.pose, 2) * lens.targetDistance;
            auto cam = std::make_shared<Camera>(
                eye, target, viewAxis(lens.pose, 1), lens.verticalFov, lens.aspect,
                0.f, lens.focus, std::clamp(src.blades, 3, 64));
            cam->nodeName = prefix + "_Camera" + std::to_string(cameras.size()) + "_" + src.name;
            cam->aspect = cam->aspect_ratio = lens.aspect;
            cam->fov = cam->vfov = lens.verticalFov;
            cam->orthographic = lens.ortho;
            cam->ortho_height = lens.orthoHeight;
            cam->near_dist = lens.nearClip;
            cam->far_dist = lens.farClip;
            cam->focal_length_mm = lens.focalMm;
            if (!lens.ortho) {
                cam->sensor_height_mm = float(2. * lens.focalMm *
                    std::tan(lens.verticalFov * 3.141592653589793 / 360.));
                cam->sensor_width_mm = cam->sensor_height_mm * lens.aspect;
            }
            float aperture = lens.fStop > 0 ? lens.fStop : src.storedFStop;
            if (aperture > 0) {
                cam->setFNumber(aperture);
            }
            cam->depth_of_field = lens.fStop > 0;
            cam->update_camera_vectors();
            cam->save_initial_state();
            for (const auto& [time, sample] : src.keys) {
                auto& k = key(cam->nodeName, time);
                k.has_camera = true;
                k.camera.position = viewAxis(sample.pose, 3);
                k.camera.target = k.camera.position - viewAxis(sample.pose, 2) *
                                  sample.targetDistance;
                k.camera.fov = sample.verticalFov;
                k.camera.focus_distance = sample.focus;
                k.camera.lens_radius = sample.fStop > 0 ?
                    .5f * Camera::apertureForFNumber(sample.fStop) : 0;
            }
            cameras.push_back(cam);
        }
        for (const auto& src : model.lights) {
            const auto& m = src.value.pose;
            auto pos = viewAxis(m, 3);
            auto direction = -viewAxis(m, 2);
            auto color = vec(src.value.color);
            auto energy = color * src.value.power;
            std::shared_ptr<Light> light;
            switch (src.shape) {
            case LampShape::Point:
                light = std::make_shared<PointLight>(pos, energy, src.radius);
                break;
            case LampShape::Spot: {
                auto spot = std::make_shared<SpotLight>(pos, direction, energy, src.cone,
                                                        src.radius);
                spot->setFalloff(src.softness);
                light = spot;
                break;
            }
            case LampShape::Sun:
                light = std::make_shared<DirectionalLight>(direction, energy, src.radius);
                break;
            case LampShape::Rectangle:
                light = std::make_shared<AreaLight>(pos, viewAxis(m, 0), -viewAxis(m, 1),
                                                   src.width, src.height, energy);
                break;
            }
            light->nodeName = prefix + "_Light" + std::to_string(lights.size()) + "_" + src.name;
            light->position = pos;
            light->direction = light->initialDirection = direction;
            light->cast_shadows = src.shadows;
            light->color = color;
            light->intensity = src.value.power;
            for (const auto& [time, sample] : src.keys) {
                auto& k = key(light->nodeName, time);
                k.has_light = true;
                k.light.position = viewAxis(sample.pose, 3);
                k.light.color = vec(sample.color);
                k.light.intensity = sample.power;
                k.light.direction = -viewAxis(sample.pose, 2);
                k.light.has_direction = src.shape == LampShape::Spot ||
                                        src.shape == LampShape::Sun;
            }
            lights.push_back(light);
        }
        for (const auto& [name, track] : tracks) {
            if (scene.timeline.tracks.count(name)) {
                throw std::runtime_error("Existing timeline track: " + name);
            }
            trackNames.push_back(name);
        }
        scene.cameras.reserve(oldCameras + cameras.size());
        scene.lights.reserve(oldLights + lights.size());
    }

    void publish(SceneData& scene) {
        for (auto& cam : cameras) {
            scene.addCamera(cam);
        }
        scene.lights.insert(scene.lights.end(), lights.begin(), lights.end());
        scene.timeline.tracks.merge(tracks);
    }

    void rollback(SceneData& scene) {
        scene.cameras.resize(oldCameras);
        scene.lights.resize(oldLights);
        scene.active_camera_index = oldActive;
        scene.camera = prior;
        for (const auto& name : trackNames) {
            scene.timeline.tracks.erase(name);
        }
    }
};

void syncViews(UIContext& ctx, const Model& model, size_t before, size_t active) {
    auto& scene = ctx.scene;
    // ProjectManager may select the last camera during append. Keep an existing shot.
    if (before > 0) {
        scene.setActiveCamera(active);
    } else if (!model.cameras.empty()) {
        size_t selected = 0;
        for (size_t i = 0; i < model.cameras.size(); ++i) {
            if (model.cameras[i].active) {
                selected = i;
                break;
            }
        }
        scene.setActiveCamera(selected);
        g_camera_dirty = true;
    }
    if (!model.lights.empty()) {
        g_lights_dirty = true;
        if (ctx.backend_ptr) {
            ctx.backend_ptr->setLights(scene.lights);
        }
    }
    if (!model.cameras.empty() || !model.lights.empty()) {
        if (ctx.backend_ptr) {
            ctx.backend_ptr->resetAccumulation();
        }
        ctx.renderer.resetCPUAccumulation();
        ctx.start_render = true;
    }
}
