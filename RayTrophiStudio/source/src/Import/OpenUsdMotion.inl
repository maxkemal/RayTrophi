// Included inside OpenUsdWriter.cpp. Keep SDK types out of the Studio PCH.
struct MotionWriter {
    UsdStageRefPtr stage;
    ExportStats& stats;
    std::vector<SdfPath> roots;
    double first = 0, last = 0;

    void record(double t) {
        require(std::isfinite(t), "Invalid USD sample time");
        first = std::min(first, t);
        last = std::max(last, t);
    }

    void place(const SdfPath& path, const Mat& placement, const std::map<double, Mat>& keys,
               bool count = true) {
        auto op = UsdGeomXformable(stage->GetPrimAtPath(path)).AddTransformOp();
        require(op.Set(matrix(placement)), "Cannot set USD transform");
        if (count && !keys.empty()) {
            ++stats.animatedObjects;
        }
        for (const auto& [time, value] : keys) {
            record(time);
            require(op.Set(matrix(value), UsdTimeCode(time)), "Cannot write USD motion");
        }
    }

    void rigid(const SdfPath& path, const ExportMesh& mesh) {
        if (mesh.nodeClips.empty()) {
            return place(path, mesh.placements.front(), mesh.motion);
        }
        auto prim = stage->GetPrimAtPath(path);
        auto variants = prim.GetVariantSets().AddVariantSet("clip");
        std::string initial;
        size_t index = 0;
        for (const auto& [name, keys] : mesh.nodeClips) {
            auto key = "A" + std::to_string(index++) + "_" + TfMakeValidIdentifier(name);
            if (initial.empty()) {
                initial = key;
            }
            require(variants.AddVariant(key) && variants.SetVariantSelection(key),
                    "Cannot add USD object clip");
            UsdEditContext context(variants.GetVariantEditContext());
            place(path, mesh.placements.front(), keys, index == 1);
        }
        require(variants.SetVariantSelection(initial), "Cannot select USD object clip");
    }

    void skeletons(const ExportScene& scene) {
        require(scene.fps > 0 && std::isfinite(scene.fps), "Invalid animation frame rate");
        for (const auto& rig : scene.rigs) {
            SdfPath root("/World/Rig" + std::to_string(roots.size()));
            roots.push_back(root);
            UsdSkelRoot::Define(stage, root);
            place(root, rig.placement, rig.motion);
            auto skeleton = UsdSkelSkeleton::Define(stage, root.AppendChild(TfToken("Skeleton")));
            VtTokenArray paths, names;
            VtMatrix4dArray rest, bind;
            require(!rig.joints.empty(), "Empty USD skeleton");
            for (const auto& j : rig.joints) {
                require(j.parent >= -1 && j.parent < int(paths.size()), "Invalid joint order");
                auto prefix = j.parent < 0 ? std::string() : paths[j.parent].GetString() + "/";
                std::string id = "J" + std::to_string(paths.size()) + "_";
                paths.push_back(TfToken(prefix + id + TfMakeValidIdentifier(j.name)));
                names.push_back(TfToken(j.name));
                rest.push_back(matrix(j.local));
                bind.push_back(matrix(j.bind));
            }
            require(skeleton.CreateJointsAttr().Set(paths) &&
                    skeleton.CreateJointNamesAttr().Set(names) &&
                    skeleton.CreateRestTransformsAttr().Set(rest) &&
                    skeleton.CreateBindTransformsAttr().Set(bind), "Cannot author USD skeleton");
            ++stats.skeletons;
            auto api = UsdSkelBindingAPI::Apply(skeleton.GetPrim());
            auto variants = skeleton.GetPrim().GetVariantSets().AddVariantSet("clip");
            std::string initial;
            for (const auto& clip : rig.clips) {
                require(!clip.frames.empty(), "Empty USD animation");
                auto key = "A" + std::to_string(stats.clips++) + "_" +
                           TfMakeValidIdentifier(clip.name);
                auto path = root.AppendChild(TfToken(key));
                auto anim = UsdSkelAnimation::Define(stage, path);
                anim.GetPrim().SetDisplayName(clip.name);
                require(anim.CreateJointsAttr().Set(paths), "Cannot set animation joints");
                for (const auto& [time, frame] : clip.frames) {
                    record(time);
                    require(frame.size() == paths.size(), "Invalid joint sample count");
                    VtMatrix4dArray values;
                    for (const auto& local : frame) {
                        values.push_back(matrix(local));
                    }
                    require(anim.SetTransforms(values, UsdTimeCode(time)),
                            "Cannot decompose animation: " + clip.name);
                }
                if (initial.empty()) {
                    initial = key;
                }
                require(variants.AddVariant(key) && variants.SetVariantSelection(key),
                        "Cannot define USD clip variant");
                UsdEditContext edit(variants.GetVariantEditContext());
                require(api.CreateAnimationSourceRel().SetTargets({path}),
                        "Cannot bind USD animation");
            }
            if (!initial.empty()) {
                require(variants.SetVariantSelection(initial), "Cannot select initial clip");
            }
        }
    }

    void skin(const ExportMesh& mesh, const SdfPath& path, const ExportRig& rig) {
        auto api = UsdSkelBindingAPI::Apply(stage->GetPrimAtPath(path));
        const auto skel = roots.at(mesh.rig).AppendChild(TfToken("Skeleton"));
        require(mesh.joints.size() == mesh.points.size() * 4 &&
                mesh.weights.size() == mesh.joints.size(), "Invalid USD skin dimensions");
        float sum = 0;
        for (size_t i = 0; i < mesh.joints.size(); ++i) {
            require(mesh.joints[i] >= 0 && size_t(mesh.joints[i]) < rig.joints.size() &&
                    mesh.weights[i] >= 0, "Invalid USD influence");
            sum += mesh.weights[i];
            if (i % 4 == 3) {
                require(std::abs(sum - 1.f) < 1.e-4f, "Invalid USD weight sum");
                sum = 0;
            }
        }
        VtIntArray indices(mesh.joints.begin(), mesh.joints.end());
        VtFloatArray weights(mesh.weights.begin(), mesh.weights.end());
        require(api.CreateSkeletonRel().SetTargets({skel}) &&
                api.CreateGeomBindTransformAttr().Set(GfMatrix4d(1)) &&
                api.CreateJointIndicesPrimvar(false, 4).Set(indices) &&
                api.CreateJointWeightsPrimvar(false, 4).Set(weights), "Cannot bind USD skin");
        ++stats.skinnedMeshes;
    }
};
