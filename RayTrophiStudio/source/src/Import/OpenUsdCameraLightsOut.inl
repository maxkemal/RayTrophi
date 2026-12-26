constexpr double viewPi = 3.141592653589793;

void writeViews(const UsdStageRefPtr& stage, const ExportScene& scene, MotionWriter& motion) {
    size_t index = 0;
    for (const auto& src : scene.cameras) {
        SdfPath path("/World/Camera" + std::to_string(index++) + "_" +
                     TfMakeValidIdentifier(src.name));
        auto camera = UsdGeomCamera::Define(stage, path);
        auto prim = camera.GetPrim();
        prim.SetDisplayName(src.name);
        auto op = camera.AddTransformOp();
        auto target = prim.CreateAttribute(TfToken("raytrophi:targetDistance"),
                                           SdfValueTypeNames->Float);
        require(prim.CreateAttribute(TfToken("raytrophi:active"), SdfValueTypeNames->Bool)
                    .Set(src.active) &&
                prim.CreateAttribute(TfToken("raytrophi:blades"), SdfValueTypeNames->Int)
                    .Set(src.blades) &&
                prim.CreateAttribute(TfToken("raytrophi:storedFStop"), SdfValueTypeNames->Float)
                    .Set(src.storedFStop), "Cannot write camera settings");
        auto sample = [&](const LensSample& v, UsdTimeCode time) {
            require(v.nearClip > 0 && v.farClip > v.nearClip && v.focus >= 0 && v.fStop >= 0 &&
                    v.focalMm > 0 && v.aspect > 0 && v.targetDistance > 0 &&
                    (v.ortho ? v.orthoHeight > 0 : v.verticalFov > 0 && v.verticalFov < 180) &&
                    std::isfinite(v.nearClip + v.farClip + v.focus + v.fStop + v.focalMm +
                                  v.aspect + v.targetDistance + v.orthoHeight + v.verticalFov),
                    "Invalid camera optics: " + src.name);
            // USD apertures and focal length use tenths of a stage unit.
            float focal = v.focalMm * .01f;
            float gate = v.ortho ? 10.f * v.orthoHeight :
                         float(2 * focal * std::tan(v.verticalFov * viewPi / 360));
            require(op.Set(matrix(v.pose), time) && target.Set(v.targetDistance, time) &&
                    camera.CreateProjectionAttr().Set(v.ortho ? UsdGeomTokens->orthographic
                                                               : UsdGeomTokens->perspective, time) &&
                    camera.CreateFocalLengthAttr().Set(focal, time) &&
                    camera.CreateVerticalApertureAttr().Set(gate, time) &&
                    camera.CreateHorizontalApertureAttr().Set(gate * v.aspect, time) &&
                    camera.CreateClippingRangeAttr().Set(GfVec2f(v.nearClip, v.farClip), time) &&
                    camera.CreateFocusDistanceAttr().Set(v.focus, time) &&
                    camera.CreateFStopAttr().Set(v.fStop, time), "Cannot write USD camera");
        };
        sample(src.lens, UsdTimeCode::Default());
        for (const auto& [frame, value] : src.keys) {
            motion.record(frame);
            sample(value, UsdTimeCode(frame));
        }
    }
    index = 0;
    for (const auto& src : scene.lights) {
        SdfPath path("/World/Light" + std::to_string(index++) + "_" +
                     TfMakeValidIdentifier(src.name));
        UsdPrim prim;
        require(std::isfinite(src.width + src.height + src.radius + src.cone + src.softness) &&
                src.radius >= 0, "Invalid USD light dimensions: " + src.name);
        if (src.shape == LampShape::Rectangle) {
            auto area = UsdLuxRectLight::Define(stage, path);
            prim = area.GetPrim();
            require(src.width > 0 && src.height > 0 &&
                    area.CreateWidthAttr().Set(src.width) && area.CreateHeightAttr().Set(src.height),
                    "Invalid area light: " + src.name);
        } else if (src.shape == LampShape::Sun) {
            auto sun = UsdLuxDistantLight::Define(stage, path);
            prim = sun.GetPrim();
            float angle = float(360 / viewPi * std::atan2(src.radius, 1000.));
            require(sun.CreateAngleAttr().Set(angle), "Cannot write distant light");
        } else {
            auto bulb = UsdLuxSphereLight::Define(stage, path);
            prim = bulb.GetPrim();
            require(bulb.CreateRadiusAttr().Set(src.radius) &&
                    bulb.CreateTreatAsPointAttr().Set(src.radius == 0), "Cannot write point light");
            if (src.shape == LampShape::Spot) {
                auto shaping = UsdLuxShapingAPI::Apply(prim);
                require(shaping.CreateShapingConeAngleAttr().Set(src.cone) &&
                        shaping.CreateShapingConeSoftnessAttr().Set(src.softness),
                        "Cannot write light cone");
            }
        }
        prim.SetDisplayName(src.name);
        auto api = UsdLuxLightAPI(prim);
        auto shadow = UsdLuxShadowAPI::Apply(prim);
        require(shadow.CreateShadowEnableAttr().Set(src.shadows) &&
                api.CreateNormalizeAttr().Set(true) && api.CreateExposureAttr().Set(0.f),
                "Cannot write light settings");
        auto op = UsdGeomXformable(prim).AddTransformOp();
        auto sample = [&](const LampSample& value, UsdTimeCode time) {
            require(std::isfinite(value.power) && value.power >= 0 &&
                    op.Set(matrix(value.pose), time) &&
                    api.CreateIntensityAttr().Set(value.power, time) &&
                    api.CreateColorAttr().Set(xyz(value.color), time), "Invalid light: " + src.name);
        };
        sample(src.value, UsdTimeCode::Default());
        for (const auto& [frame, value] : src.keys) {
            motion.record(frame);
            sample(value, UsdTimeCode(frame));
        }
    }
}
