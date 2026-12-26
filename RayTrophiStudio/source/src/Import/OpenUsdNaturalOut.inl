void writeNatural(const UsdStageRefPtr& stage, const NaturalAssets& data,
                  const std::vector<std::string>& grids) {
    size_t id = 0;
    for (const auto& hair : data.hair) {
        const SdfPath path("/World/Hair" + std::to_string(id++));
        auto curves = UsdGeomBasisCurves::Define(stage, path);
        curves.GetPrim().SetDisplayName(hair.name);
        size_t total = 0;
        for (int n : hair.counts) {
            require(n >= 2, "Hair strand needs at least two points");
            total += size_t(n);
        }
        require(total && total == hair.points.size() && total == hair.widths.size(),
                "Invalid USD hair dimensions");
        VtVec3fArray points(total);
        for (size_t i = 0; i < total; ++i) {
            points[i] = xyz(hair.points[i]);
            require(std::isfinite(hair.widths[i]) && hair.widths[i] >= 0,
                    "Invalid hair diameter");
        }
        VtIntArray counts(hair.counts.begin(), hair.counts.end());
        VtFloatArray widths(hair.widths.begin(), hair.widths.end());
        require(curves.CreateTypeAttr().Set(UsdGeomTokens->linear) &&
                curves.CreateWrapAttr().Set(UsdGeomTokens->nonperiodic) &&
                curves.CreateCurveVertexCountsAttr().Set(counts) &&
                curves.CreatePointsAttr().Set(points) &&
                curves.CreateWidthsAttr().Set(widths) &&
                curves.SetWidthsInterpolation(UsdGeomTokens->vertex) &&
                curves.CreateDisplayColorAttr().Set(VtVec3fArray(1, xyz(hair.color))),
                "Cannot write USD hair");
    }
    if (!data.cloudSettings.empty()) {
        auto cloud = UsdGeomXform::Define(stage, SdfPath("/World/Atmosphere"));
        auto attr = cloud.GetPrim().CreateAttribute(TfToken("raytrophi:cloudsV1"),
                                                    SdfValueTypeNames->String);
        require(data.cloudSettings.size() <= (4u << 20) && attr.Set(data.cloudSettings),
                "Cannot write cloud settings");
    }
    for (size_t i = 0; i < data.volumes.size(); ++i) {
        const auto& src = data.volumes[i];
        const SdfPath path("/World/Volume" + std::to_string(i));
        auto volume = UsdVolVolume::Define(stage, path);
        auto field = UsdVolOpenVDBAsset::Define(stage, path.AppendChild(TfToken("density")));
        auto prim = volume.GetPrim();
        prim.SetDisplayName(src.name);
        require(volume.AddTransformOp().Set(matrix(src.placement)) &&
                field.CreateFilePathAttr().Set(SdfAssetPath(grids.at(i))) &&
                field.CreateFieldNameAttr().Set(TfToken(src.grid)) &&
                volume.CreateFieldRelationship(TfToken("density"), field.GetPath()) &&
                prim.CreateAttribute(TfToken("raytrophi:densityScale"), SdfValueTypeNames->Float)
                    .Set(src.densityScale) &&
                prim.CreateAttribute(TfToken("raytrophi:cloudSnapshot"), SdfValueTypeNames->Bool)
                    .Set(src.cloudSnapshot), "Cannot author USD density field");
    }
}
