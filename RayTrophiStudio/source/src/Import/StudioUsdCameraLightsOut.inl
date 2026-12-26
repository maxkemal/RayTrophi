ViewMatrix viewFrame(const Vec3& position, Vec3 direction, Vec3 up) {
    if (direction.length_squared() < 1.e-10f) {
        direction = Vec3(0, 0, -1);
    }
    const auto z = -direction.normalize();
    auto x = Vec3::cross(up, z);
    if (x.length_squared() < 1.e-10f) {
        up = std::abs(z.y) > .99f ? Vec3(0, 0, z.y > 0 ? -1.f : 1.f) : Vec3(0, 1, 0);
        x = Vec3::cross(up, z);
    }
    x = x.normalize();
    const auto y = Vec3::cross(z, x).normalize();
    return {x.x, y.x, z.x, position.x,
            x.y, y.y, z.y, position.y,
            x.z, y.z, z.z, position.z,
            0, 0, 0, 1};
}

// Evaluate copies only. Partial tracks inherit all other channels from the scene.
template<class Fn>
void viewTrack(const SceneData& scene, ExportScene& out, const std::string& name,
               bool camera, Fn record) {
    auto it = scene.timeline.tracks.find(name);
    if (name.empty() || it == scene.timeline.tracks.end()) {
        return;
    }
    int first = INT_MAX, last = INT_MIN;
    for (const auto& key : it->second.keyframes) {
        if (camera ? key.has_camera : key.has_light) {
            first = std::min(first, key.frame);
            last = std::max(last, key.frame);
        }
    }
    if (last < first) {
        return;
    }
    auto count = size_t(int64_t(last) - first + 1);
    if (count > 100000 - out.viewSamples) {
        throw std::runtime_error("USD camera and light timeline exceeds 100000 samples");
    }
    out.viewSamples += count;
    for (int64_t f = first; f <= last; ++f) {
        record(int(f), it->second.evaluate(int(f)));
    }
}

void exportViews(const SceneData& scene, ExportScene& out) {
    auto capture = [&](const std::shared_ptr<Camera>& src) {
        if (!src || !src->visible || scene.isEditorPendingDeleteObjectName(src->nodeName)) {
            return;
        }
        auto& cam = out.cameras.emplace_back();
        cam.name = src->nodeName;
        cam.active = scene.camera == src;
        cam.blades = src->blade_count;
        cam.storedFStop = src->fNumber();
        CameraKeyframe base;
        base.position = src->lookfrom;
        base.target = src->lookat;
        base.fov = src->vfov;
        base.focus_distance = src->focus_dist;
        base.lens_radius = src->lens_radius;
        auto sample = [&](const CameraKeyframe& key) {
            LensSample v;
            auto aim = key.target - key.position;
            v.pose = viewFrame(key.position, aim, src->vup);
            v.targetDistance = std::max(.0001f, aim.length());
            v.verticalFov = key.fov;
            v.focus = key.focus_distance;
            v.aspect = src->aspect_ratio;
            v.focalMm = src->focal_length_mm;
            v.nearClip = src->near_dist;
            v.farClip = src->far_dist;
            v.ortho = src->orthographic;
            v.orthoHeight = src->ortho_height;
            if (src->depth_of_field) {
                v.fStop = key.lens_radius == base.lens_radius ? cam.storedFStop :
                          Camera::fNumberForAperture(2.f * key.lens_radius);
            }
            return v;
        };
        cam.lens = sample(base);
        viewTrack(scene, out, src->nodeName, true, [&](int frame, const Keyframe& key) {
            auto values = base;
            for (int c = 0; c < CURVE_CAM_CHANNEL_COUNT; ++c) {
                if (key.has_camera && key.camera.channelKeyed(c)) {
                    values.setChannelValue(c, key.camera.channelValue(c));
                }
            }
            cam.keys[frame] = sample(values);
        });
    };
    for (const auto& cam : scene.cameras) {
        capture(cam);
    }
    if (scene.cameras.empty()) {
        capture(scene.camera);
    }
    for (const auto& src : scene.lights) {
        if (!src || !src->visible || scene.isEditorPendingDeleteObjectName(src->nodeName)) {
            continue;
        }
        auto& dst = out.lights.emplace_back();
        dst.name = src->nodeName;
        dst.shadows = src->cast_shadows;
        dst.radius = src->getRadius();
        LightKeyframe base;
        base.position = src->position;
        base.color = src->color;
        base.intensity = src->intensity;
        Vec3 up(0, 1, 0);
        switch (src->type()) {
        case LightType::Point:
            base.direction = Vec3(0, 0, -1);
            break;
        case LightType::Spot: {
            const auto& spot = dynamic_cast<const SpotLight&>(*src);
            dst.shape = LampShape::Spot;
            dst.cone = spot.getAngleDegrees();
            dst.softness = spot.getFalloff();
            base.direction = src->direction;
            break;
        }
        case LightType::Directional:
            dst.shape = LampShape::Sun;
            base.direction = src->direction;
            break;
        case LightType::Area: {
            const auto& panel = dynamic_cast<const AreaLight&>(*src);
            dst.shape = LampShape::Rectangle;
            dst.width = panel.getWidth();
            dst.height = panel.getHeight();
            base.direction = Vec3::cross(panel.getU(), panel.getV());
            up = -panel.getV();
            break;
        }
        }
        auto sample = [&](const LightKeyframe& key) {
            LampSample lamp;
            lamp.pose = viewFrame(key.position, key.direction, up);
            lamp.color = xyz(key.color);
            lamp.power = key.intensity;
            return lamp;
        };
        dst.value = sample(base);
        viewTrack(scene, out, src->nodeName, false, [&](int frame, const Keyframe& key) {
            auto values = base;
            for (int c = 0; c < CURVE_LIGHT_CHANNEL_COUNT; ++c) {
                if (key.has_light && key.light.channelKeyed(c)) {
                    values.setChannelValue(c, key.light.channelValue(c));
                }
            }
            dst.keys[frame] = sample(values);
        });
    }
}
