#pragma once
// Included after the API context declarations. Swapping keeps redo independent
// of later terrain edits and preserves persistent per-placement identities.
namespace rtapi {
class TerrainFillCommand final : public SceneCommand {
    int id;
    std::string identity, target;
    std::vector<std::string> sources;
    std::vector<InstanceTransform> live, rest;
    std::vector<LiveWorld::EntityKey> keys;
public:
    TerrainFillCommand(const InstanceGroup& original, InstanceGroup& next)
        : id(original.id), identity(original.scatter.id), target(original.target_node_name) {
        for (const auto& s : original.sources) {
            sources.push_back(s.asset_id.empty() ? s.name : s.asset_id);
        }
        next.swapPlacements(live, rest, keys);
    }

    void execute(UIContext& ctx) override {
        auto* group = InstanceManager::getInstance().getGroup(id);
        if (!group || group->scatter.id != identity || group->target_node_name != target ||
            group->sources.size() != sources.size()) {
            return;
        }
        for (size_t i = 0; i < sources.size(); ++i) {
            const auto& s = group->sources[i];
            if (sources[i] != (s.asset_id.empty() ? s.name : s.asset_id)) {
                return;
            }
        }
        group->swapPlacements(live, rest, keys);
        SceneUI::syncInstancesToScene(ctx, *group, false);
        scheduleSceneMutationRebuilds(ctx, true);
        ctx.renderer.resetCPUAccumulation();
        ctx.start_render = true;
        ProjectManager::getInstance().markModified();
    }

    void undo(UIContext& ctx) override { execute(ctx); }
    Type getType() const override { return Type::Heavy; }
    bool isHeavyGeometry() const override { return true; }
    std::string getDescription() const override { return "Fill terrain scatter"; }
};

inline Result fillWithHistory(InstanceGroup& group, TerrainObject* terrain, int& count) {
    if (!g_history || group.transient || !group.point_sphere_ids.empty()) {
        return Result::fail("Use a persistent terrain group in a Studio session with history.");
    }
    const auto& key = group.brush_settings.density_mask_attribute;
    if (!key.empty()) {
        auto it = terrain->analysisFields.find(key);
        if (it == terrain->analysisFields.end() || !it->second ||
            it->second->size() != terrain->heightmap.data.size()) {
            return Result::fail("Missing or stale density mask: " + key);
        }
    }
    InstanceGroup next;
    next.scatter.id = group.scatter.id;
    next.sources = group.sources;
    next.brush_settings = group.brush_settings;
    count = next.scatterFillTerrain(terrain);
    if (!count) {
        return Result::fail("No valid sites. Check masks, slope, elevation and spacing.");
    }
    g_history->executeAndRecord(*g_ctx, std::make_unique<TerrainFillCommand>(group, next));
    return Result::success();
}
} // namespace rtapi
