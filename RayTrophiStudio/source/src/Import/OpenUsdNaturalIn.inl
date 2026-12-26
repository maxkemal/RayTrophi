// The reader samples the first authored scene frame. Bake transforms here so
// the independent groom has no dependency on the original USD hierarchy.
void decodeHair(const UsdGeomBasisCurves& curves, UsdGeomXformCache& xf, const GfMatrix4d& basis,
                Model& model) {
    const auto time = xf.GetTime();
    TfToken type, wrap, spline;
    curves.GetTypeAttr().Get(&type, time);
    curves.GetWrapAttr().Get(&wrap, time);
    curves.GetBasisAttr().Get(&spline, time);
    if (wrap == UsdGeomTokens->periodic) {
        return; // Closed loops are not strands.
    }
    VtIntArray counts;
    VtVec3fArray points, colors;
    VtFloatArray widths;
    check(curves.GetCurveVertexCountsAttr().Get(&counts, time) &&
          curves.GetPointsAttr().Get(&points, time), "Missing USD strand data");
    if (counts.empty()) {
        return;
    }
    check(counts.size() <= 2000000 - model.strands && points.size() <= 16000000,
          "USD hair budget exceeded");
    auto primvar = UsdGeomPrimvarsAPI(curves).GetPrimvar(TfToken("widths"));
    auto mode = curves.GetWidthsInterpolation();
    if (primvar && primvar.HasValue()) {
        check(primvar.ComputeFlattened(&widths, time), "Bad hair widths");
        mode = primvar.GetInterpolation();
    } else {
        curves.GetWidthsAttr().Get(&widths, time);
    }
    const auto world = xf.GetLocalToWorldTransform(curves.GetPrim()) * basis;
    double scale = 0;
    for (int i = 0; i < 3; ++i) {
        scale += world.GetRow3(i).GetLength() / 3.;
    }
    auto& hair = model.hair.emplace_back();
    hair.name = curves.GetPrim().GetDisplayName();
    if (hair.name.empty()) {
        hair.name = curves.GetPrim().GetName().GetString();
    }
    if (curves.GetDisplayColorAttr().Get(&colors, time) && !colors.empty()) {
        auto c = colors.front();
        check(std::isfinite(c[0]+c[1]+c[2]), "Invalid USD hair color");
        hair.color = {c[0], c[1], c[2]};
    }
    size_t base = 0, varying = 0;
    for (size_t k = 0; k < counts.size(); ++k) {
        const int n = counts[k];
        check(n >= 2 && base + n <= points.size(), "USD strand index out of range");
        const bool cubic = type == UsdGeomTokens->cubic && wrap != UsdGeomTokens->pinned;
        int stride = cubic && spline == UsdGeomTokens->bezier ? 3 : 1;
        check(!cubic || (n >= 4 && (n - 4) % stride == 0), "Bad cubic USD hair");
        int segments = cubic ? (n - 4) / stride + 1 : n - 1;
        int samples = cubic ? std::min(16, segments * 4 + 1) : n;
        check(model.hairPoints + samples <= 16000000, "USD strand point limit");
        hair.counts.push_back(samples);
        ++model.strands;
        model.hairPoints += samples;
        auto width = [&](size_t idx) {
            check(idx < widths.size() && std::isfinite(widths[idx]) && widths[idx] >= 0,
                  "Invalid USD strand width");
            return widths[idx];
        };
        for (int i = 0; i < samples; ++i) {
            const double u = double(i) * segments / (samples - 1);
            int segment = std::min(int(u), segments - 1);
            double t = u - segment, a = 1 - t;
            double w[4] = {a, t, 0, 0};
            if (cubic) {
                if (spline == UsdGeomTokens->bezier) {
                    w[0] = a*a*a;
                    w[1] = 3*a*a*t;
                    w[2] = 3*a*t*t;
                    w[3] = t*t*t;
                } else if (spline == UsdGeomTokens->bspline) {
                    w[0] = a*a*a / 6;
                    w[1] = (4 - 6*t*t + 3*t*t*t) / 6;
                    w[2] = (4 - 6*a*a + 3*a*a*a) / 6;
                    w[3] = t*t*t / 6;
                } else {
                    check(spline == UsdGeomTokens->catmullRom, "Unsupported USD curve basis");
                    w[0] = -.5*t*a*a;
                    w[1] = 1 - 2.5*t*t + 1.5*t*t*t;
                    w[2] = 1 - 2.5*a*a + 1.5*a*a*a;
                    w[3] = -.5*t*t*a;
                }
            }
            GfVec3d point(0);
            double diameter = 0;
            for (int j = 0; j < (cubic ? 4 : 2); ++j) {
                size_t index = base + segment * stride + j;
                point += GfVec3d(points[index]) * w[j];
                if (!widths.empty() && mode == UsdGeomTokens->vertex) {
                    diameter += width(index) * w[j];
                }
            }
            if (widths.empty()) {
                diameter = .0001;
            } else {
                if (mode == UsdGeomTokens->varying) {
                    diameter = a * width(varying + segment) + t * width(varying + segment + 1);
                } else if (mode != UsdGeomTokens->vertex) {
                    diameter = width(mode == UsdGeomTokens->uniform ? k : 0);
                }
                diameter *= scale;
            }
            auto p = GfVec3f(world.Transform(point));
            check(std::isfinite(p[0]+p[1]+p[2]+float(diameter)), "Invalid USD strand");
            hair.points.push_back({p[0], p[1], p[2]});
            hair.widths.push_back(std::max(0.f, float(diameter)));
        }
        base += n;
        varying += segments + 1;
    }
    check(base == points.size(), "USD strand counts do not match points");
}

void decodeVolume(const UsdVolVolume& volume, UsdGeomXformCache& xf, const GfMatrix4d& basis,
                  Model& model) {
    const auto prim = volume.GetPrim();
    auto path = volume.GetFieldPath(TfToken("density"));
    if (path.IsEmpty()) {
        return;
    }
    auto field = UsdVolOpenVDBAsset::Get(prim.GetStage(), path);
    SdfAssetPath file;
    TfToken grid;
    check(field && field.GetFilePathAttr().Get(&file, xf.GetTime()) &&
          !file.GetResolvedPath().empty(), "Missing USD density field: " + path.GetString());
    field.GetFieldNameAttr().Get(&grid, xf.GetTime());
    auto asset = ArGetResolver().OpenAsset(ArResolvedPath(file.GetResolvedPath()));
    check(asset && asset->GetSize() && asset->GetSize() <= (512ull << 20) &&
          model.volumeBytes + asset->GetSize() <= (1024ull << 20) &&
          model.volumes.size() < 256, "USD density asset unavailable or over budget");
    auto& v = model.volumes.emplace_back();
    v.name = prim.GetDisplayName();
    if (v.name.empty()) {
        v.name = prim.GetName().GetString();
    }
    if (!grid.IsEmpty()) {
        v.grid = grid.GetString();
    }
    v.placement = studioMatrix(xf.GetLocalToWorldTransform(field.GetPrim()) * basis);
    prim.GetAttribute(TfToken("raytrophi:densityScale")).Get(&v.densityScale);
    prim.GetAttribute(TfToken("raytrophi:cloudSnapshot")).Get(&v.cloudSnapshot);
    check(std::isfinite(v.densityScale) && v.densityScale >= 0, "Invalid VDB density scale");
    v.bytes.resize(asset->GetSize());
    check(asset->Read(v.bytes.data(), v.bytes.size(), 0) == v.bytes.size(), "Short VDB read");
    model.volumeBytes += v.bytes.size();
}

void readNatural(const UsdStageRefPtr& stage, const GfMatrix4d& basis, Model& model,
                 const std::set<SdfPath>& targets) {
    UsdGeomXformCache xf(UsdTimeCode(stage->GetStartTimeCode()));
    for (auto p : UsdPrimRange::Stage(stage, UsdTraverseInstanceProxies())) {
        if (p.GetPath() == SdfPath("/World/Atmosphere")) {
            auto settings = p.GetAttribute(TfToken("raytrophi:cloudsV1"));
            if (settings) {
                check(settings.Get(&model.cloudSettings) && model.cloudSettings.size() <= (4u << 20),
                      "Invalid Studio cloud settings");
            }
        }
        if (!(p.IsA<UsdGeomBasisCurves>() || p.IsA<UsdVolVolume>()) ||
            MotionReader::prototype(p.GetPath(), targets) ||
            UsdGeomImageable(p).ComputeVisibility(xf.GetTime()) == UsdGeomTokens->invisible) {
            continue;
        }
        if (auto curves = UsdGeomBasisCurves(p)) {
            decodeHair(curves, xf, basis, model);
        } else {
            decodeVolume(UsdVolVolume(p), xf, basis, model);
        }
    }
}
