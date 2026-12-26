constexpr double lensPi = 3.141592653589793;

template<class T>
T viewAttr(const UsdAttribute& attr, UsdTimeCode time, T fallback) {
    if (attr) {
        attr.Get(&fallback, time);
    }
    return fallback;
}

ViewMatrix viewPose(const GfMatrix4d& world) {
    // Preserve forward and roll under scaled parent Xforms.
    auto z = world.GetRow3(2).GetNormalized();
    auto x = GfCross(world.GetRow3(1), z).GetNormalized();
    auto y = GfCross(z, x);
    check(y.GetLength() > .99, "Degenerate USD camera or light axes");
    GfMatrix4d frame(1);
    frame.SetRow3(0, x);
    frame.SetRow3(1, y);
    frame.SetRow3(2, z);
    frame.SetTranslateOnly(world.ExtractTranslation());
    return studioMatrix(frame);
}

LensSample readLens(const UsdGeomCamera& cam, const GfMatrix4d& world, float meters,
                    UsdTimeCode time) {
    LensSample v;
    v.pose = viewPose(world);
    auto projection = viewAttr(cam.GetProjectionAttr(), time, UsdGeomTokens->perspective);
    v.ortho = projection == UsdGeomTokens->orthographic;
    float width = viewAttr(cam.GetHorizontalApertureAttr(), time, 20.955f);
    float height = viewAttr(cam.GetVerticalApertureAttr(), time, 15.2908f);
    float focal = viewAttr(cam.GetFocalLengthAttr(), time, 50.f);
    auto clip = viewAttr(cam.GetClippingRangeAttr(), time, GfVec2f(1.f, 1000000.f));
    check(width > 0 && height > 0 && focal > 0 && clip[1] > clip[0],
          "Invalid camera aperture, focal length or clipping range");
    v.verticalFov = float(std::atan2(height, 2. * focal) * 360 / lensPi);
    v.aspect = width / height;
    v.focalMm = focal * 100.f * meters;
    v.orthoHeight = height * meters * .1f;
    v.nearClip = std::max(.00001f, clip[0] * meters);
    v.farClip = clip[1] * meters;
    v.fStop = viewAttr(cam.GetFStopAttr(), time, 0.f);
    v.focus = viewAttr(cam.GetFocusDistanceAttr(), time, 0.f) * meters;
    if (v.focus <= 0) {
        v.focus = 10;
    }
    auto attr = cam.GetPrim().GetAttribute(TfToken("raytrophi:targetDistance"));
    v.targetDistance = viewAttr(attr, time, v.focus / meters) * meters;
    check(std::isfinite(v.verticalFov + v.aspect + v.focalMm + v.orthoHeight + v.nearClip +
                        v.farClip + v.fStop + v.focus + v.targetDistance) &&
          v.farClip > v.nearClip && v.targetDistance > 0 && v.fStop >= 0,
          "Invalid USD camera optics");
    return v;
}

LampSample readLamp(const UsdPrim& p, const GfMatrix4d& world, UsdTimeCode t, ViewLamp& light) {
    auto api = UsdLuxLightAPI(p);
    LampSample v;
    v.pose = viewPose(world);
    float sx = float(world.GetRow3(0).GetLength());
    float sy = float(world.GetRow3(1).GetLength());
    float sz = float(world.GetRow3(2).GetLength());
    double size = 1;
    if (auto sun = UsdLuxDistantLight(p)) {
        light.shape = LampShape::Sun;
        float angle = viewAttr(sun.GetAngleAttr(), t, .53f);
        check(angle >= 0 && angle < 180, "DistantLight angle outside Studio range");
        const double half = angle * lensPi / 360;
        light.radius = float(1000 * std::tan(half));
        if (angle > 0) {
            size = lensPi * std::sin(half) * std::sin(half);
        }
    } else if (auto rect = UsdLuxRectLight(p)) {
        light.shape = LampShape::Rectangle;
        light.width = sx * viewAttr(rect.GetWidthAttr(), t, 1.f);
        light.height = sy * viewAttr(rect.GetHeightAttr(), t, 1.f);
        size = double(light.width) * light.height;
    } else if (auto disk = UsdLuxDiskLight(p)) {
        light.shape = LampShape::Rectangle;
        float side = float(std::sqrt(lensPi)) * viewAttr(disk.GetRadiusAttr(), t, .5f);
        light.width = sx * side;
        light.height = sy * side;
        size = double(light.width) * light.height;
    } else {
        auto sphere = UsdLuxSphereLight(p);
        bool point = viewAttr(sphere.GetTreatAsPointAttr(), t, false);
        light.radius = point ? 0 : (sx + sy + sz) / 3 *
                       viewAttr(sphere.GetRadiusAttr(), t, .5f);
        if (light.radius > 0) {
            size = 4 * lensPi * light.radius * light.radius;
        }
        if (p.HasAPI<UsdLuxShapingAPI>()) {
            auto cone = UsdLuxShapingAPI(p);
            light.shape = LampShape::Spot;
            light.cone = viewAttr(cone.GetShapingConeAngleAttr(), t, 90.f);
            light.softness = viewAttr(cone.GetShapingConeSoftnessAttr(), t, 0.f);
        }
    }
    if (p.HasAPI<UsdLuxShadowAPI>()) {
        light.shadows = viewAttr(UsdLuxShadowAPI(p).GetShadowEnableAttr(), t, true);
    }
    auto rgb = viewAttr(api.GetColorAttr(), t, GfVec3f(1));
    if (viewAttr(api.GetEnableColorTemperatureAttr(), t, false)) {
        auto kelvin = viewAttr(api.GetColorTemperatureAttr(), t, 6500.f);
        check(std::isfinite(kelvin), "Invalid USD light temperature");
        auto tint = UsdLuxBlackbodyTemperatureAsRgb(kelvin);
        for (int i = 0; i < 3; ++i) {
            rgb[i] *= tint[i];
        }
    }
    v.color = {rgb[0], rgb[1], rgb[2]};
    auto power = viewAttr(api.GetIntensityAttr(), t, 1.f);
    auto exposure = viewAttr(api.GetExposureAttr(), t, 0.f);
    bool normalized = viewAttr(api.GetNormalizeAttr(), t, false);
    v.power = float(power * std::exp2(double(exposure)) * (normalized ? 1. : size));
    check(light.width > 0 && light.height > 0 && light.radius >= 0 && v.power >= 0 &&
          std::isfinite(light.width + light.height + light.radius + light.cone +
                        light.softness + rgb[0] + rgb[1] + rgb[2] + v.power),
          "Invalid USD light: " + p.GetPath().GetString());
    return v;
}

void readViews(const UsdStageRefPtr& stage, const GfMatrix4d& basis, Model& model,
               const std::set<SdfPath>& targets) {
    const float meters = float(UsdGeomGetStageMetersPerUnit(stage));
    const auto start = UsdTimeCode(stage->GetStartTimeCode());
    UsdGeomXformCache xf(start);
    for (auto p : UsdPrimRange::Stage(stage, UsdTraverseInstanceProxies())) {
        const auto cam = UsdGeomCamera(p);
        if ((!cam && !p.HasAPI<UsdLuxLightAPI>()) ||
            MotionReader::prototype(p.GetPath(), targets) ||
            UsdGeomImageable(p).ComputeVisibility(start) == UsdGeomTokens->invisible) {
            continue;
        }
        if (!cam && !p.IsA<UsdLuxDistantLight>() && !p.IsA<UsdLuxRectLight>() &&
            !p.IsA<UsdLuxDiskLight>() && !p.IsA<UsdLuxSphereLight>()) {
            ++model.unsupportedLights;
            continue;
        }
        check(model.cameras.size() + model.lights.size() < 4096, "Too many USD cameras/lights");
        auto name = p.GetDisplayName();
        if (name.empty()) {
            name = p.GetName().GetString();
        }
        auto keys = MotionReader::times(p);
        for (auto attr : p.GetAuthoredAttributes()) {
            if (attr.ValueMightBeTimeVarying()) {
                std::vector<double> times;
                attr.GetTimeSamples(&times);
                keys.insert(times.begin(), times.end());
            }
        }
        check(keys.size() <= 100000 - model.viewSamples, "Too many camera/light samples");
        model.viewSamples += keys.size();
        xf.SetTime(start);
        auto world = xf.GetLocalToWorldTransform(p) * basis;
        if (cam) {
            auto& view = model.cameras.emplace_back();
            view.name = name;
            view.lens = readLens(cam, world, meters, start);
            view.active = viewAttr(p.GetAttribute(TfToken("raytrophi:active")), start, false);
            view.blades = viewAttr(p.GetAttribute(TfToken("raytrophi:blades")), start, 6);
            view.storedFStop = viewAttr(p.GetAttribute(TfToken("raytrophi:storedFStop")),
                                        start, 0.f);
            check(std::isfinite(view.storedFStop), "Invalid camera f-stop");
            for (double time : keys) {
                xf.SetTime(UsdTimeCode(time));
                view.keys[time] = readLens(cam, xf.GetLocalToWorldTransform(p) * basis,
                                           meters, xf.GetTime());
            }
        } else {
            auto& light = model.lights.emplace_back();
            light.name = name;
            light.value = readLamp(p, world, start, light);
            for (double time : keys) {
                xf.SetTime(UsdTimeCode(time));
                ViewLamp dimensions;
                light.keys[time] = readLamp(p, xf.GetLocalToWorldTransform(p) * basis,
                                            xf.GetTime(), dimensions);
            }
        }
    }
}
