// Staged Studio conversion. Do not publish partial skeletons or remap existing palettes.
Matrix4x4 engineMatrix(const Matrix& m) {
    Matrix4x4 result;
    for (size_t i = 0; i < 16; ++i) {
        result.m[i / 4][i % 4] = m[i];
    }
    return result;
}

struct MotionImport {
    using Context = SceneData::ImportedModelContext;
    const Model& model;
    std::string prefix;
    std::vector<Context> contexts;
    std::vector<std::shared_ptr<AnimationData>> clips;
    std::vector<int> offsets;
    BoneData bones;

    void animation(Context& ctx, const Take& take, const std::vector<std::string>& names) {
        if (take.samples.empty()) {
            throw std::runtime_error("Empty USD take");
        }
        auto clip = std::make_shared<AnimationData>();
        clip->name = ctx.importName + "_" + std::to_string(clips.size()) + "_" + take.name;
        clip->modelName = ctx.importName;
        clip->ticksPerSecond = model.timeCodesPerSecond;
        const double origin = take.samples.begin()->first;
        // Looping evaluators wrap at duration. Hold the final sample for one frame.
        double step = model.timeCodesPerSecond / std::max(1, render_settings.animation_fps);
        clip->duration = take.samples.rbegin()->first - origin + step;
        const auto frames = clip->duration * std::max(1, render_settings.animation_fps) /
                            clip->ticksPerSecond;
        if (!std::isfinite(frames) || frames > INT_MAX - 1) {
            throw std::runtime_error("USD animation exceeds timeline range");
        }
        clip->endFrame = std::max(0, int(std::ceil(frames)) - 1);
        for (const auto& [time, sample] : take.samples) {
            for (size_t i = 0; i < names.size(); ++i) {
                Vec3 position, scale;
                Quaternion rotation;
                RayTrophi::decomposeTRS(engineMatrix(sample.at(i)), position, rotation, scale);
                const auto& name = names[i];
                clip->positionKeys[name].emplace_back(time - origin, position);
                clip->rotationKeys[name].emplace_back(time - origin, rotation);
                clip->scalingKeys[name].emplace_back(time - origin, scale);
            }
        }
        clips.push_back(clip);
        ctx.hasAnimation = true;
    }

    void prepare(const SceneData& scene) {
        if (model.skeletons.empty()) {
            return;
        }
        bones = scene.boneData;
        size_t next = bones.getBoneIndexCapacity();
        for (const auto& rig : model.skeletons) {
            if (next + rig.joints.size() > 65535) {
                throw std::runtime_error("USD joint palette exceeds Studio capacity");
            }
            auto& ctx = contexts.emplace_back();
            ctx.importName = prefix + "_Rig" + std::to_string(offsets.size());
            offsets.push_back(int(next));
            ctx.globalInverseTransform = Matrix4x4::identity();
            ctx.rigSceneTransform = engineMatrix(rig.placement);
            bones.perModelInverses[ctx.importName] = ctx.globalInverseTransform;
            const auto root = ctx.importName + "_Root";
            ctx.nodeHierarchy.addNode("Root", root, Matrix4x4::identity(), -1);
            bones.boneDefaultTransforms[root] = Matrix4x4::identity();
            std::vector<std::string> names;
            for (const auto& joint : rig.joints) {
                auto name = ctx.importName + "_J" + std::to_string(names.size()) + "_" +
                            joint.name;
                auto local = engineMatrix(joint.rest);
                ctx.nodeHierarchy.addNode(joint.name, name, local, joint.parent + 1);
                bones.boneParents[name] = joint.parent < 0 ? root : names.at(joint.parent);
                bones.boneDefaultTransforms[name] = local;
                bones.boneOffsetMatrices[name] = engineMatrix(joint.inverseBind);
                bones.boneNameToIndex[name] = static_cast<unsigned>(next++);
                names.push_back(name);
            }
            for (const auto& take : rig.takes) {
                animation(ctx, take, names);
            }
        }
        bones.rebuildReverseLookup();
    }

    void attach(const Prototype& src, const std::shared_ptr<TriangleMesh>& mesh, size_t index) {
        mesh->visible = true;
        mesh->transform->setBase(engineMatrix(src.placements.at(0)));
        if (src.skeleton >= 0) {
            auto& ctx = contexts.at(src.skeleton);
            mesh->nodeName = ctx.importName + "_Part" + std::to_string(index) + "_" +
                             src.path.substr(src.path.find_last_of('/') + 1);
            ctx.members.push_back(mesh);
            auto& weights = mesh->geometry->skin_weights;
            weights = src.weights;
            for (auto& influences : weights) {
                RigAuthoring::canonicalizeInfluences(influences);
                for (auto& influence : influences) {
                    influence.first += offsets.at(src.skeleton);
                    bones.weightedBoneNames.insert(bones.boneIndexToName.at(influence.first));
                }
            }
        } else {
            auto& ctx = contexts.emplace_back();
            ctx.importName = prefix + "_Object" + std::to_string(index);
            ctx.globalInverseTransform = Matrix4x4::identity();
            mesh->nodeName = ctx.importName + "_" + src.path.substr(src.path.find_last_of('/') + 1);
            ctx.members.push_back(mesh);
            ctx.nodeHierarchy.addNode(mesh->nodeName, mesh->nodeName, mesh->transform->base, -1);
            // The rigid node evaluator resolves the last clip per name.
            for (auto it = src.takes.rbegin(); it != src.takes.rend(); ++it) {
                animation(ctx, *it, {mesh->nodeName});
            }
        }
    }

    void publish(SceneData& scene) {
        if (contexts.empty()) {
            return;
        }
        auto& models = scene.importedModelContexts;
        auto& animations = scene.animationDataList;
        models.reserve(models.size() + contexts.size());
        animations.reserve(animations.size() + clips.size());
        for (size_t i = 0; i < offsets.size(); ++i) {
            auto& ctx = contexts[i];
            ctx.rebuildSkeletonRepresentation(bones);
            ctx.animationOnlyImport = ctx.members.empty();
        }
        auto before = models.size();
        try {
            for (auto& ctx : contexts) {
                models.push_back(std::move(ctx));
                const auto& current = models.back();
                if (current.hasAnimation && current.weightedBoneCount) {
                    scene.rigView.pose_views[current.importName] = "animated";
                }
            }
            animations.insert(animations.end(), clips.begin(), clips.end());
        } catch (...) {
            while (models.size() > before) {
                scene.rigView.pose_views.erase(models.back().importName);
                models.pop_back();
            }
            throw;
        }
        if (!offsets.empty()) {
            scene.boneData = std::move(bones);
        }
    }
};
