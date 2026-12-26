// Included in StudioUsdExport.cpp. Sampling never moves the editor playhead.
struct MotionCollector {
    const SceneData& data;
    ExportScene& scene;
    using Context = SceneData::ImportedModelContext;
    struct RigMap {
        const Context* owner;
        int rig;
        std::map<int, int> indices;
        int stationary = -1;
    };
    std::vector<RigMap> cache;
    size_t remaining = 8000000;

    void reserveSamples(double count) {
        if (!std::isfinite(count) || count < 0 || count > remaining) {
            throw std::runtime_error("USD motion too large. Shorten the clip or timeline.");
        }
        remaining -= size_t(count);
    }

    void timeline(const TriangleMesh& mesh, ExportMesh& dst) {
        auto it = data.timeline.tracks.find(mesh.nodeName);
        if (it == data.timeline.tracks.end()) {
            return;
        }
        const auto& track = it->second;
        int first = INT_MAX, last = INT_MIN;
        for (const auto& k : track.keyframes) {
            if (k.has_transform) {
                first = std::min(first, k.frame);
                last = std::max(last, k.frame);
            }
        }
        if (last < first) {
            return;
        }
        reserveSamples(double(last) - first + 1);
        Transform pose = mesh.transform ? *mesh.transform : Transform();
        const TransformKeyframe base(pose.position, pose.rotation, pose.scale);
        for (int64_t f = first; f <= last; ++f) {
            auto sample = track.evaluate(int(f)).transform;
            for (int c = 0; c < CURVE_CHANNEL_COUNT; ++c) {
                if (!sample.channelKeyed(c)) {
                    sample.setChannelValue(c, base.channelValue(c));
                }
            }
            pose.position = sample.position;
            pose.rotation = sample.rotation;
            pose.scale = sample.scale;
            pose.updateMatrix();
            dst.motion[double(f)] = rowMajor(pose.getFinal());
        }
    }

    const Context* ownerOf(const std::string& name) const {
        const Context* best = nullptr;
        for (const auto& ctx : data.importedModelContexts) {
            if (!ctx.importName.empty() && name.find(ctx.importName + "_") == 0 &&
                (!best || ctx.importName.size() > best->importName.size())) {
                best = &ctx;
            }
        }
        return best;
    }

    RigMap& build(const Context* ctx, const ExportMesh& mesh) {
        const auto& bones = data.boneData;
        auto correction = ctx ? ctx->globalInverseTransform : bones.globalInverseTransform;
        if (ctx) {
            auto it = bones.perModelInverses.find(ctx->importName);
            if (it != bones.perModelInverses.end()) {
                correction = it->second;
            }
        }
        cache.push_back({ctx, int(scene.rigs.size()), {}});
        auto& mapping = cache.back();
        auto& rig = scene.rigs.emplace_back();
        rig.placement = mesh.placements.front();
        rig.motion = mesh.motion;
        std::map<std::string, int> done;
        std::vector<Matrix4x4> locals, globals;
        std::set<std::string> names;
        for (const auto& [name, id] : bones.boneNameToIndex) {
            if (ownerOf(name) == ctx) {
                names.insert(name);
            }
        }
        // Stable parent-first topology even when the engine's palette is unordered.
        auto insert = [&](auto&& self, const std::string& name) -> int {
            auto [slot, fresh] = done.emplace(name, -1);
            if (!fresh) {
                if (slot->second < 0) {
                    throw std::runtime_error("Cycle in USD skeleton: " + name);
                }
                return slot->second;
            }
            int parent = -1;
            auto p = bones.boneParents.find(name);
            auto local = Matrix4x4::identity();
            auto rest = bones.boneDefaultTransforms.find(name);
            const auto* node = ctx ? ctx->nodeHierarchy.find(name) : nullptr;
            if (rest != bones.boneDefaultTransforms.end()) {
                local = rest->second;
            } else if (node) {
                local = node->localBind;
            } else {
                throw std::runtime_error("Missing joint rest transform: " + name);
            }
            if (node && node->parent >= 0) {
                parent = self(self, ctx->nodeHierarchy.nodes.at(node->parent).uniqueName);
            } else if (p != bones.boneParents.end() && !p->second.empty()) {
                parent = self(self, p->second);
            }
            locals.push_back(local);
            auto corrected = parent < 0 ? correction * local : local;
            auto global = parent < 0 ? corrected : globals[parent] * corrected;
            globals.push_back(global);
            auto bind = global;
            auto offset = bones.boneOffsetMatrices.find(name);
            if (offset != bones.boneOffsetMatrices.end() &&
                !RigAuthoring::bindAffineInverse(offset->second, bind)) {
                throw std::runtime_error("Singular inverse bind: " + name);
            }
            int index = int(rig.joints.size());
            rig.joints.push_back({name, parent, rowMajor(corrected), rowMajor(bind)});
            slot->second = index;
            return index;
        };
        for (const auto& name : names) {
            auto id = int(bones.boneNameToIndex.at(name));
            mapping.indices.emplace(id, insert(insert, name));
        }
        for (const auto& src : data.animationDataList) {
            if (!src || (!src->modelName.empty() && ctx && src->modelName != ctx->importName)) {
                continue;
            }
            auto targets = [&](const ExportJoint& j) {
                return src->positionKeys.count(j.name) || src->rotationKeys.count(j.name) ||
                       src->scalingKeys.count(j.name);
            };
            if (!std::any_of(rig.joints.begin(), rig.joints.end(), targets)) {
                continue;
            }
            double end = durationFrames(*src, rig.joints.size());
            auto& clip = rig.clips.emplace_back();
            clip.name = src->name;
            for (int f = 0; f <= int(std::ceil(end)); ++f) {
                double t = std::min(double(f), end);
                auto& frame = clip.frames[t];
                frame.reserve(rig.joints.size());
                for (size_t i = 0; i < rig.joints.size(); ++i) {
                    const auto& joint = rig.joints[i];
                    auto value = src->calculateAnimationTransform(
                        *src, float(t / scene.fps), joint.name, locals[i], false);
                    frame.push_back(rowMajor(joint.parent < 0 ? correction * value : value));
                }
            }
        }
        return mapping;
    }

    void standalone() {
        for (const auto& ctx : data.importedModelContexts) {
            if (!ctx.visible || !(ctx.animationOnlyImport || ctx.authoringOwned) ||
                !ctx.rigBoundMeshes.empty() || !ctx.members.empty()) {
                continue;
            }
            auto already = std::any_of(cache.begin(), cache.end(), [&](const RigMap& item) {
                return item.owner == &ctx;
            });
            const auto& palette = data.boneData.boneNameToIndex;
            if (!already && std::any_of(palette.begin(), palette.end(), [&](const auto& p) {
                    return ownerOf(p.first) == &ctx;
                })) {
                ExportMesh actor;
                actor.placements.push_back(rowMajor(ctx.rigSceneTransform));
                build(&ctx, actor);
            }
        }
    }

    void rigid(ExportMesh& dst) {
        const auto* ctx = ownerOf(dst.name);
        if (!ctx || data.animationDataList.empty()) {
            return;
        }
        const auto& tree = ctx->nodeHierarchy;
        std::vector<const RayTrophi::SceneNode*> chain;
        for (auto node = tree.find(dst.name); node;) {
            if (chain.size() >= tree.nodes.size()) {
                throw std::runtime_error("Cyclic node hierarchy: " + dst.name);
            }
            chain.push_back(node);
            node = node->parent < 0 ? nullptr : &tree.nodes.at(node->parent);
        }
        std::reverse(chain.begin(), chain.end());
        for (const auto& src : data.animationDataList) {
            if (!src || (!src->modelName.empty() && src->modelName != ctx->importName)) {
                continue;
            }
            auto targets = [&](const auto* node) {
                const auto& key = node->uniqueName;
                return src->positionKeys.count(key) || src->rotationKeys.count(key) ||
                       src->scalingKeys.count(key);
            };
            if (!std::any_of(chain.begin(), chain.end(), targets)) {
                continue;
            }
            double end = durationFrames(*src, 1);
            auto& clip = dst.nodeClips.emplace_back();
            clip.first = src->name;
            for (int f = 0; f <= int(std::ceil(end)); ++f) {
                double t = std::min(double(f), end);
                auto world = Matrix4x4::identity();
                for (auto* node : chain) {
                    world = world * src->calculateAnimationTransform(
                        *src, float(t / scene.fps), node->uniqueName, node->localBind, false);
                }
                clip.second[t] = rowMajor(world);
            }
        }
    }

    double durationFrames(const AnimationData& src, size_t width) {
        if (!(src.ticksPerSecond > 0) || !std::isfinite(src.ticksPerSecond) ||
            !(src.duration >= 0)) {
            throw std::runtime_error("Invalid USD clip timing: " + src.name);
        }
        double end = src.duration / src.ticksPerSecond * scene.fps;
        reserveSamples((std::ceil(end) + 1) * width);
        return end;
    }

    void attach(const TriangleMesh& mesh, ExportMesh& dst) {
        timeline(mesh, dst);
        if (!mesh.hasSkinWeights()) {
            if (dst.motion.empty()) {
                rigid(dst);
            }
            return;
        }
        const auto& weights = mesh.geometry->skin_weights;
        if (weights.size() != dst.points.size()) {
            throw std::runtime_error("Incomplete skin weights: " + dst.name);
        }
        int first = -1;
        for (const auto& row : weights) {
            for (auto [id, w] : row) {
                if (id >= 0 && w > 0) {
                    first = id;
                    break;
                }
            }
            if (first >= 0) {
                break;
            }
        }
        const auto& table = data.boneData.boneNameToIndex;
        auto found = std::find_if(table.begin(), table.end(), [&](const auto& entry) {
            return int(entry.second) == first;
        });
        if (found == table.end()) {
            throw std::runtime_error("Missing USD bone palette: " + dst.name);
        }
        auto* ctx = ownerOf(found->first);
        auto match = std::find_if(cache.begin(), cache.end(), [&](const RigMap& item) {
            const auto& r = scene.rigs[item.rig];
            return item.owner == ctx && r.placement == dst.placements.front() &&
                   r.motion == dst.motion;
        });
        auto& mapping = match == cache.end() ? build(ctx, dst) : *match;
        dst.rig = mapping.rig;
        dst.motion.clear();
        auto& rig = scene.rigs[dst.rig];
        for (auto row : weights) {
            RigAuthoring::canonicalizeInfluences(row);
            if (row.empty() && mapping.stationary < 0) {
                mapping.stationary = int(rig.joints.size());
                auto id = rowMajor(Matrix4x4::identity());
                rig.joints.push_back({"Unweighted", -1, id, id});
                for (auto& clip : rig.clips) {
                    for (auto& [t, frame] : clip.frames) {
                        frame.push_back(id);
                    }
                }
            }
            for (int i = 0; i < 4; ++i) {
                if (i < int(row.size())) {
                    auto idx = mapping.indices.find(row[i].first);
                    if (idx == mapping.indices.end()) {
                        throw std::runtime_error("Unresolved skin influence: " + dst.name);
                    }
                    dst.joints.push_back(idx->second);
                    dst.weights.push_back(row[i].second);
                } else {
                    bool fixed = row.empty() && i == 0;
                    dst.joints.push_back(fixed ? mapping.stationary : 0);
                    dst.weights.push_back(fixed ? 1.f : 0.f);
                }
            }
        }
    }
};
