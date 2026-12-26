// Private to OpenUsdReader.cpp. USD uses row vectors. Studio uses column vectors.
Matrix studioMatrix(const GfMatrix4d& value) {
    Matrix result;
    for (int i = 0; i < 16; ++i) {
        result[i] = float(value[i % 4][i / 4]);
        check(std::isfinite(result[i]), "Non-finite USD animation matrix");
    }
    return result;
}

GfMatrix4d inverseChecked(const GfMatrix4d& value) {
    double det = 0;
    auto inv = value.GetInverse(&det);
    check(std::isfinite(det) && det != 0, "Singular USD bind transform");
    return inv;
}

struct MotionReader {
    UsdStageRefPtr stage;
    Model& model;
    GfMatrix4d basis;
    const std::set<SdfPath>& targets;
    UsdSkelCache cache;
    std::map<SdfPath, int> rigIds;
    size_t remaining = 8000000;

    static bool prototype(SdfPath p, const std::set<SdfPath>& targets) {
        while (p.IsPrimPath()) {
            if (targets.count(p)) {
                return true;
            }
            p = p.GetParentPath();
        }
        return false;
    }

    void populate() {
        for (auto p : UsdPrimRange::Stage(stage, UsdTraverseInstanceProxies())) {
            if (auto root = UsdSkelRoot(p)) {
                check(cache.Populate(root, UsdTraverseInstanceProxies()), "Bad USD SkelRoot");
            }
        }
    }

    static std::set<double> times(UsdPrim prim) {
        std::set<double> result;
        for (auto p = prim; p && !p.IsPseudoRoot(); p = p.GetParent()) {
            if (auto xf = UsdGeomXformable(p)) {
                std::vector<double> keys;
                xf.GetTimeSamples(&keys);
                result.insert(keys.begin(), keys.end());
                if (xf.GetResetXformStack()) {
                    break;
                }
            }
        }
        return result;
    }

    void budget(const std::set<double>& keys, size_t count) {
        check(count && keys.size() <= remaining / count, "USD animation budget exceeded");
        remaining -= keys.size() * count;
        for (double t : keys) {
            check(std::isfinite(t) && std::abs(t) < 1.e9, "Invalid USD time sample");
        }
    }

    template<class Fn>
    void variants(const SdfPath& path, Fn readTake) {
        auto p = stage->GetPrimAtPath(path);
        auto set = p.GetVariantSets().GetVariantSet("clip");
        const auto active = set.GetVariantSelection();
        readTake(active);
        if (active.empty() || p.IsInstanceProxy()) {
            return;
        }
        auto names = set.GetVariantNames();
        check(names.size() <= 256, "Too many USD clip variants");
        UsdEditContext edit(stage, stage->GetSessionLayer());
        for (const auto& name : names) {
            if (name != active) {
                check(set.SetVariantSelection(name), "Cannot select USD clip");
                readTake(name);
            }
        }
        check(set.ClearVariantSelection(), "Cannot restore USD clip");
    }

    void rigid(const SdfPath& path, Prototype& mesh) {
        variants(path, [&](const std::string& key) {
            auto p = stage->GetPrimAtPath(path);
            auto keys = times(p);
            if (keys.empty()) {
                return;
            }
            if (stage->HasAuthoredTimeCodeRange()) {
                keys.insert(stage->GetStartTimeCode());
                keys.insert(stage->GetEndTimeCode());
            }
            budget(keys, 1);
            auto& take = mesh.takes.emplace_back();
            take.name = key.empty() ? "Transform" : key;
            UsdGeomXformCache xf;
            for (double time : keys) {
                xf.SetTime(UsdTimeCode(time));
                take.samples[time] = {studioMatrix(xf.GetLocalToWorldTransform(p) * basis)};
            }
            ++model.clips;
        });
        if (!mesh.takes.empty()) {
            mesh.placements[0] = mesh.takes.front().samples.begin()->second.front();
            ++model.movingMeshes;
        }
    }

    void skeleton(const SdfPath& path) {
        auto skel = UsdSkelSkeleton::Get(stage, path);
        UsdSkelCache initial;
        auto query = initial.GetSkelQuery(skel);
        check(bool(query), "Invalid USD skeleton: " + path.GetString());
        auto order = query.GetJointOrder();
        auto parents = query.GetTopology().GetParentIndices();
        VtTokenArray names;
        skel.GetJointNamesAttr().Get(&names);
        VtMatrix4dArray rest, bind;
        check(!order.empty() && order.size() <= 65535 && parents.size() == order.size() &&
              query.ComputeJointLocalTransforms(&rest, UsdTimeCode::Default(), true) &&
              query.GetJointWorldBindTransforms(&bind) && rest.size() == order.size() &&
              bind.size() == order.size(), "Missing USD rest or bind transforms");
        rigIds.emplace(path, int(model.skeletons.size()));
        auto& rig = model.skeletons.emplace_back();
        rig.path = path.GetString();
        UsdGeomXformCache xf(UsdTimeCode(stage->GetStartTimeCode()));
        auto world = xf.GetLocalToWorldTransform(skel.GetPrim()) * basis;
        rig.placement = studioMatrix(world);
        const auto inv = inverseChecked(world);
        for (size_t i = 0; i < order.size(); ++i) {
            auto name = names.size() == order.size() ? names[i].GetString()
                                                      : order[i].GetString().substr(order[i].GetString().find_last_of('/') + 1);
            check(parents[i] >= -1 && parents[i] < int(i),
                  "USD joint hierarchy must be parent-first");
            rig.joints.push_back({name, parents[i], studioMatrix(rest[i]),
                                  studioMatrix(inverseChecked(bind[i]))});
        }
        variants(path, [&](const std::string& key) {
            auto current = UsdSkelSkeleton::Get(stage, path);
            UsdSkelCache local;
            auto q = local.GetSkelQuery(current);
            check(q && q.GetJointOrder() == order, "Clip changes USD joint layout");
            auto keys = times(current.GetPrim());
            const auto& anim = q.GetAnimQuery();
            std::string name = key.empty() ? "Motion" : key;
            if (anim) {
                std::vector<double> samples;
                anim.GetJointTransformTimeSamples(&samples);
                keys.insert(samples.begin(), samples.end());
                auto source = anim.GetPrim();
                name = source.GetDisplayName();
                if (name.empty()) {
                    name = source.GetName().GetString();
                }
                if (keys.empty()) {
                    keys.insert(stage->GetStartTimeCode());
                }
            }
            if (keys.empty()) {
                return;
            }
            if (stage->HasAuthoredTimeCodeRange() && key.empty()) {
                keys.insert(stage->GetStartTimeCode());
                keys.insert(stage->GetEndTimeCode());
            }
            budget(keys, order.size());
            auto& take = rig.takes.emplace_back();
            take.name = name;
            UsdGeomXformCache transforms;
            for (double t : keys) {
                VtMatrix4dArray pose;
                check(q.ComputeJointLocalTransforms(&pose, UsdTimeCode(t)) &&
                      pose.size() == order.size(), "Invalid USD pose: " + name);
                transforms.SetTime(UsdTimeCode(t));
                auto delta = transforms.GetLocalToWorldTransform(current.GetPrim()) * basis * inv;
                auto& frame = take.samples[t];
                frame.reserve(pose.size());
                for (size_t i = 0; i < pose.size(); ++i) {
                    frame.push_back(studioMatrix(parents[i] < 0 ? pose[i] * delta : pose[i]));
                }
            }
            ++model.clips;
        });
    }

    using Influences = std::vector<std::vector<std::pair<int, float>>>;
    Influences skin(const UsdPrim& p, Prototype& mesh, VtVec3fArray& points,
                    VtVec3fArray& normals) {
        // One rig cannot pose thousands of placements. Scanned foliage ships its
        // instanced branches skinned for wind: keep them as rest geometry.
        if (mesh.placements.size() != 1 || prototype(p.GetPath(), targets)) {
            model.instancedSkins += p.HasAttribute(TfToken("primvars:skel:jointWeights"));
            return {};
        }
        auto s = cache.GetSkinningQuery(p);
        if (!s || !s.HasJointInfluences()) {
            check(!p.HasAttribute(TfToken("primvars:skel:jointWeights")) ||
                  !p.GetAttribute(TfToken("primvars:skel:jointWeights")).HasAuthoredValue(),
                  "USD skin missing a valid SkelRoot: " + mesh.path);
            return {};
        }
        auto skel = UsdSkelBindingAPI(p).GetInheritedSkeleton();
        check(skel && rigIds.count(skel.GetPath()),
              "Unresolved USD skin: " + p.GetPath().GetString());
        mesh.skeleton = rigIds.at(skel.GetPath());
        const auto& rig = model.skeletons.at(mesh.skeleton);
        mesh.placements[0] = rig.placement;
        auto order = cache.GetSkelQuery(skel).GetJointOrder();
        VtTokenArray palette;
        if (!s.GetJointOrder(&palette) || palette.empty()) {
            palette = order;
        }
        std::map<TfToken, int> ids;
        for (size_t i = 0; i < order.size(); ++i) {
            ids.emplace(order[i], int(i));
        }
        std::vector<int> remap;
        for (auto& token : palette) {
            check(ids.count(token) != 0, "Unknown USD joint: " + token.GetString());
            remap.push_back(ids.at(token));
        }
        VtIntArray joints;
        VtFloatArray weights;
        const int n = s.GetNumInfluencesPerComponent();
        check(n > 0 && n <= 256 && points.size() <= 32000000 / size_t(n) &&
              s.ComputeVaryingJointInfluences(points.size(), &joints, &weights) &&
              joints.size() == points.size() * n && weights.size() == joints.size(),
              "Invalid USD skin dimensions");
        Influences result(points.size());
        auto geom = s.GetGeomBindTransform();
        auto normal = inverseChecked(geom).GetTranspose();
        for (auto& v : normals) {
            v = GfVec3f(normal.TransformDir(GfVec3d(v)).GetNormalized());
        }
        for (size_t i = 0; i < points.size(); ++i) {
            points[i] = GfVec3f(geom.Transform(GfVec3d(points[i])));
            for (int j = 0; j < n; ++j) {
                auto k = i * n + j;
                check(std::isfinite(weights[k]) && weights[k] >= 0,
                      "Invalid USD skin weight");
                if (weights[k] > 0) {
                    check(joints[k] >= 0 && size_t(joints[k]) < remap.size(),
                          "Invalid USD joint index");
                    result[i].emplace_back(remap[joints[k]], weights[k]);
                }
            }
        }
        ++model.skinnedMeshes;
        return result;
    }
};
