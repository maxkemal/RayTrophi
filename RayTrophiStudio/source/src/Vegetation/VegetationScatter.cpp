#include "Vegetation/VegetationScatter.h"
#include "Vegetation/VegetationScene.h"
#include "Vegetation/VegetationAsset.h"
#include "Vegetation/VegetationVariants.h"
#include "Api/RtApiVegetation.h"
#include "Api/RtApiScatter.h"
#include "Api/RtApiViewport.h"
#include "PlantWindClock.h"
#include "Api/RtApiTerrain.h"
#include "TerrainManager.h"
#include "TerrainNodesV2.h"
#include "TerrainSystem.h"
#include <limits>
#include <type_traits>
#include "../Api/RtApiInternal.h"
#include "Vegetation/PlantSourceIO.h"
#include "ProjectManager.h"
#include "scene_ui.h"

#include <unordered_set>
#include "BiomePopulation.inl"

namespace Vegetation {
namespace {
std::string sourceKey(const MeshHandle& mesh) {
    auto value = readBinding(mesh);
    if (!value.contains("source_id") || !value.at("source_id").is_string()) {
        return {};
    }
    return "plant:" + value.at("source_id").get<std::string>();
}

MeshHandle localSource(const std::string& key) {
    for (const auto& group : InstanceManager::getInstance().getGroups()) {
        for (const auto& src : group.sources) {
            if (src.asset_id == key && PlantSourceIO::linked(src) && !src.flat_meshes.empty()) {
                return src.flat_meshes.front();
            }
        }
    }
    return {};
}
} // namespace

void linkSource(ScatterSource& source) {
    if (source.flat_meshes.size() != 1 || !source.asset_relative_path.empty()) {
        return;
    }
    const auto& mesh = source.flat_meshes.front();
    auto key = sourceKey(mesh);
    if (key.empty()) {
        return;
    }
    auto local = localSource(key);
    if (!local) {
        local = PlantSourceIO::snapshot(mesh);
    }
    source.asset_id = key;
    PlantSourceIO::assign(source, local);
    ProjectManager::getInstance().markModified();
}

void refreshLinked(UIContext& ctx, const MeshHandle& mesh) {
    auto key = sourceKey(mesh);
    if (key.empty()) {
        return;
    }
    MeshHandle local;
    for (auto& group : InstanceManager::getInstance().getGroups()) {
        bool changed = false;
        for (auto& src : group.sources) {
            if (src.asset_id != key || !PlantSourceIO::linked(src)) {
                continue;
            }
            if (!local) {
                // Raster and RT caches key by mesh address. Even an orphan edit
                // must publish a new snapshot before retiring the old one.
                local = PlantSourceIO::snapshot(mesh);
            }
            PlantSourceIO::assign(src, local);
            changed = true;
        }
        if (changed) {
            group.source_bvh.reset();
            group.source_triangles_ptr.reset();
            group.markTransformsDirty();
            SceneUI::syncInstancesToScene(ctx, group, false);
        }
    }
}

nlohmann::json linkedGroups(const std::string& uuid) {
    auto result = nlohmann::json::array();
    for (const auto& group : InstanceManager::getInstance().getGroups()) {
        if (group.transient) {
            continue;
        }
        for (size_t i = 0; i < group.sources.size(); ++i) {
            const auto& src = group.sources[i];
            if (src.asset_id != "plant:" + uuid || !PlantSourceIO::linked(src)) {
                continue;
            }
            const auto assigned = std::count_if(group.instances.begin(), group.instances.end(),
                [i](const InstanceTransform& t) { return t.source_index == static_cast<int>(i); });
            result.push_back({{"group", group.id}, {"name", group.name}, {"slot", i},
                              {"slot_instances", assigned}, {"weight", src.weight},
                              {"triangles", src.sourceTriangleCount()},
                              {"instances", group.instances.size()}});
        }
    }
    return result;
}

MeshHandle resolveSource(UIContext& ctx, const std::string& key) {
    if (key.rfind("plant:", 0) != 0) {
        return {};
    }
    for (const auto& obj : ctx.scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj);
        if (mesh && !ctx.scene.isEditorPendingDeleteObjectName(mesh->nodeName) &&
            sourceKey(mesh) == key) {
            return mesh;
        }
    }
    return localSource(key);
}

void appendDetached(std::vector<MeshHandle>& meshes) {
    std::unordered_set<std::string> missing;
    for (const auto& group : InstanceManager::getInstance().getGroups()) {
        if (group.transient) {
            continue;
        }
        for (const auto& src : group.sources) {
            if (PlantSourceIO::linked(src) && !src.flat_meshes.empty()) {
                missing.insert(src.asset_id);
            }
        }
    }
    if (missing.empty()) {
        return;
    }
    for (const auto& mesh : meshes) {
        missing.erase(sourceKey(mesh));
    }
    for (const auto& key : missing) {
        if (auto local = localSource(key)) {
            meshes.push_back(local);
        }
    }
}
} // namespace Vegetation

namespace {
// Append ordinary detached plant sources so all renderers and the Player consume
// exactly the same baked assignment. Never reorder existing source slots.
class AddPlantVariants final : public SceneCommand {
    int groupId;
    int original;
    size_t first;
    std::string key;
    float weight;
    uint32_t seed;
    std::vector<ScatterSource> additions;

    void apply(UIContext& ctx, bool forward) {
        auto* group = InstanceManager::getInstance().getGroup(groupId);
        if (!group || group->sources.size() != first + (forward ? 0 : additions.size()) ||
            group->sources[original].asset_id != key) {
            return;
        }
        auto& sources = group->sources;
        const auto count = static_cast<unsigned>(additions.size() + 1);
        if (forward) {
            sources.insert(sources.end(), additions.begin(), additions.end());
            sources[original].weight = weight / count;
        } else {
            for (size_t i = 0; i < additions.size(); ++i) {
                if (sources[first + i].asset_id != additions[i].asset_id) {
                    return;
                }
            }
        }
        auto& instances = group->instances;
        auto& rest = group->initial_instances;
        for (size_t i = 0; i < instances.size(); ++i) {
            auto& t = instances[i];
            if (forward && t.source_index == original) {
                const auto& p = rest.size() == instances.size() ? rest[i].position : t.position;
                const auto index = Vegetation::Variants::placement(seed, p.x, p.y, p.z, count);
                if (index != 0) {
                    t.source_index = static_cast<int>(first + index - 1);
                }
            } else if (!forward && t.source_index >= static_cast<int>(first) &&
                       t.source_index < static_cast<int>(sources.size())) {
                t.source_index = original;
            } else {
                continue;
            }
            if (rest.size() == instances.size()) {
                rest[i].source_index = t.source_index;
            }
        }
        if (!forward) {
            sources.resize(first);
            sources[original].weight = weight;
        }
        group->source_bvh.reset();
        group->source_triangles_ptr.reset();
        group->markTransformsDirty();
        SceneUI::syncInstancesToScene(ctx, *group, false);
        scheduleSceneMutationRebuilds(ctx, true);
        ctx.renderer.resetCPUAccumulation();
        ctx.start_render = true;
        ProjectManager::getInstance().markModified();
    }

public:
    AddPlantVariants(const InstanceGroup& group, int slot, uint32_t placementSeed,
                     std::vector<ScatterSource> sources)
        : groupId(group.id), original(slot), first(group.sources.size()),
          key(group.sources[slot].asset_id), weight(group.sources[slot].weight),
          seed(placementSeed), additions(std::move(sources)) {}

    void execute(UIContext& ctx) override { apply(ctx, true); }
    void undo(UIContext& ctx) override { apply(ctx, false); }
    Type getType() const override { return Type::Heavy; }
    bool isHeavyGeometry() const override { return true; }
    std::string getDescription() const override { return "Create plant variants"; }
    size_t getTriangleCount() const override {
        size_t total = 0;
        for (const auto& src : additions) {
            total += src.sourceTriangleCount();
        }
        return total;
    }
};

class MakeIndependent final : public SceneCommand {
    int groupId;
    size_t slot;
    std::string expected;
    std::string alternateKey;
    Vegetation::MeshHandle alternate;

public:
    MakeIndependent(int id, size_t index, const ScatterSource& src)
        : groupId(id), slot(index), expected(src.asset_id),
          alternate(PlantSourceIO::snapshot(src.flat_meshes.front())) {
        Vegetation::duplicateSceneMesh(src.flat_meshes.front(), alternate);
        alternateKey = "plant:" + Vegetation::readBinding(alternate).at("source_id").get<std::string>();
    }

    void execute(UIContext& ctx) override {
        auto* group = InstanceManager::getInstance().getGroup(groupId);
        if (!group || slot >= group->sources.size()) {
            return;
        }
        auto& source = group->sources[slot];
        if (source.asset_id != expected || source.flat_meshes.empty()) {
            return;
        }
        auto previous = source.flat_meshes.front();
        source.asset_id.swap(alternateKey);
        expected = source.asset_id;
        PlantSourceIO::assign(source, alternate);
        alternate = std::move(previous);
        group->source_bvh.reset();
        group->source_triangles_ptr.reset();
        group->markTransformsDirty();
        SceneUI::syncInstancesToScene(ctx, *group, false);
        scheduleSceneMutationRebuilds(ctx, true);
        ctx.renderer.resetCPUAccumulation();
        ctx.start_render = true;
        ProjectManager::getInstance().markModified();
    }

    void undo(UIContext& ctx) override { execute(ctx); }
    Type getType() const override { return Type::Heavy; }
    bool isHeavyGeometry() const override { return true; }
    size_t getTriangleCount() const override { return alternate->num_triangles(); }
    std::string getDescription() const override { return "Make plant source independent"; }
};
} // namespace

namespace rtapi {
static Result addVariants(InstanceGroup& group, size_t slot, const nlohmann::json& request,
                          nlohmann::json& out) {
    using Json = nlohmann::json;
    auto invalid = [&](const char* field, const char* message) {
        out = {{"field", field}};
        return Result::fail(std::string(field) + ": " + message);
    };
    if (!request.contains("revision") || !request["revision"].is_number_integer()) {
        return invalid("revision", "Read the current plant revision first.");
    }
    if (request.contains("count") && (!request["count"].is_number_integer() ||
        request["count"] < 2 || request["count"] > 4)) {
        return invalid("count", "Use 2 to 4 sources including the original.");
    }
    for (const char* field : {"amount", "shape", "color"}) {
        if (request.contains(field) && (!request[field].is_number() ||
            !std::isfinite(request[field].get<double>()) ||
            request[field] < 0 || request[field] > 1)) {
            return invalid(field, "Expected a number from 0 to 1.");
        }
    }
    const unsigned count = request.value("count", 3u);
    const double amount = request.value("amount", 0.65);
    const double shape = amount * request.value("shape", 1.0);
    const double color = amount * request.value("color", 1.0);
    const auto& base = group.sources[slot];
    Json plant;
    const auto read = vegetationSceneGet(base.asset_id, plant);
    if (!read.ok) {
        return read;
    }
    if (plant["revision"] != request["revision"] || plant["source_id"] != request["source_id"]) {
        return Result::fail("Plant changed. Read the source again.");
    }
    const size_t first = group.sources.size();
    const bool change = shape > 0 || color > 0;
    if (change) {
        if (first + count - 1 > 65536 || !std::isfinite(base.weight) || base.weight <= 0) {
            return Result::fail("Check the source limit and give the plant a positive weight.");
        }
        if (plant["generator"] != Vegetation::kUpstreamRevision) {
            return Result::fail("Variants require a tree built with the current tree generator.");
        }
        const auto& parameters = plant.at("parameters");
        for (const auto key : {"seed", "height", "radius", "spread", "lean"}) {
            if (!parameters.contains(key) || !parameters[key].is_number()) {
                return invalid(key, "Reopen and apply the source recipe first.");
            }
        }
        for (const auto key : {"leaf", "tips", "bark"}) {
            if (!parameters.contains(key) || !parameters[key].is_string()) {
                return invalid(key, "Reopen and apply the source recipe first.");
            }
        }
        const uint32_t seed = static_cast<uint32_t>(group.brush_settings.seed);
        std::vector<ScatterSource> additions;
        for (unsigned index = 1; index < count; ++index) {
            const auto next = Vegetation::Variants::recipe(
                parameters, seed ^ parameters.at("seed").get<uint32_t>(), index, shape, color);
            Vegetation::PreviewCache cache;
            Json prepared;
            const auto result = vegetationPrepareScene(
                {{"species", plant["species"]}, {"parameters", next}}, cache, prepared);
            if (!result.ok) {
                out = std::move(prepared);
                return result;
            }
            auto mesh = Vegetation::makeVariantMesh(
                cache, prepared, base.name + " V" + std::to_string(first + index));
            if (!mesh) {
                return Result::fail("Variant materials unavailable.");
            }
            ScatterSource source;
            source.settings = base.settings;
            source.weight = base.weight / count;
            source.asset_id = "plant:" +
                Vegetation::readBinding(mesh).at("source_id").get<std::string>();
            PlantSourceIO::assign(source, mesh);
            additions.push_back(std::move(source));
        }
        g_history->executeAndRecord(*g_ctx, std::make_unique<AddPlantVariants>(
            group, static_cast<int>(slot), seed, std::move(additions)));
    }
    out = {{"variants", Json::array()}, {"changed", change}};
    for (unsigned i = 0; i < (change ? count : 1u); ++i) {
        const size_t index = i == 0 ? slot : first + i - 1;
        const auto& src = group.sources.at(index);
        const auto assigned = std::count_if(group.instances.begin(), group.instances.end(),
            [index](const InstanceTransform& t) { return t.source_index == static_cast<int>(index); });
        out["variants"].push_back({{"slot", index}, {"source_id", src.asset_id.substr(6)},
                                   {"instances", assigned}, {"weight", src.weight},
                                   {"triangles", src.sourceTriangleCount()}});
    }
    return Result::success();
}

namespace {
using DistributionJson = nlohmann::json;
Result plantWindAction(const DistributionJson& request, DistributionJson& out) {
    const auto action = request.at("action").get<std::string>();
    if (action == "wind_play") {
        if (!rasterGpuWind()) {
            return Result::fail("Enable GPU wind in the raster viewport first.");
        }
        Vegetation::WindClock::play(true);
    } else if (action == "wind_stop") {
        Vegetation::WindClock::play(false);
    }
    const float elapsed = Vegetation::WindClock::elapsed();
    out = {{"playing", elapsed >= 0}, {"elapsed", std::max(0.0f, elapsed)}};
    return Result::success();
}

DistributionJson distributionState(const InstanceGroup& group, const std::string& key) {
    const auto& b = group.brush_settings;
    const bool terrain = group.target_type == InstanceGroup::TargetType::TERRAIN;
    DistributionJson sources = DistributionJson::array();
    bool linked = false;
    for (const auto& src : group.sources) {
        linked |= src.asset_id == key && PlantSourceIO::linked(src);
        sources.push_back({src.asset_id, src.name, src.weight});
    }
    return {{"id", group.id}, {"name", group.name}, {"target", group.target_node_name},
            {"terrain", terrain}, {"linked", linked}, {"source", key}, {"sources", sources},
            {"instances", group.instances.size()}, {"generation", group.transform_revision},
            {"rules", {{"density_mask", b.density_mask_attribute},
                       {"exclusion_mask", b.exclusion_mask_attribute},
                       {"scale_mask", b.scale_mask_attribute},
                       {"target_count", b.target_count}, {"min_distance", b.min_distance},
                       {"slope_max", b.slope_max}, {"height_min", b.height_min},
                       {"height_max", b.height_max}, {"seed", b.seed},
                       {"exclusion_threshold", b.exclusion_threshold},
                       {"scale_mask_influence", b.scale_mask_influence}}}};
}

ScatterGroupSettingsPatch distributionPatch(const DistributionJson& rules,
                                            const DistributionJson& other) {
    ScatterGroupSettingsPatch patch;
    auto assign = [&](const char* name, auto& field) {
        if (rules.at(name) != other.at(name)) {
            using Value = typename std::decay_t<decltype(field)>::value_type;
            field = rules.at(name).get<Value>();
        }
    };
    assign("density_mask", patch.density_mask);
    assign("exclusion_mask", patch.exclusion_mask);
    assign("scale_mask", patch.scale_mask);
    assign("target_count", patch.target_count);
    assign("seed", patch.seed);
    assign("min_distance", patch.min_distance);
    assign("slope_max", patch.slope_max);
    assign("height_min", patch.height_min);
    assign("height_max", patch.height_max);
    assign("exclusion_threshold", patch.exclusion_threshold);
    assign("scale_mask_influence", patch.scale_mask_influence);
    return patch;
}

// Bind and refill are separate history entries. Refill swaps both live and wind-rest
// transforms so redo never resamples a changed terrain or consumes another random stream.
class PlantDistribution final : public SceneCommand {
public:
    int id = -1;
    std::string key;
    std::string target;
    size_t first = 0;
    bool append = false;
    bool refill = false;
    ScatterSource source;
    ScatterGroupSettingsPatch before;
    ScatterGroupSettingsPatch after;
    std::vector<InstanceTransform> live;
    std::vector<InstanceTransform> rest;
    std::string scatterId;
    std::vector<LiveWorld::EntityKey> keys;
    std::vector<std::string> identities;

    void apply(UIContext& ctx, bool forward) {
        auto* group = InstanceManager::getInstance().getGroup(id);
        if (!group || group->transient || group->target_node_name != target ||
            group->sources.size() != first + (append && !forward ? 1u : 0u)) {
            return;
        }
        for (size_t i = 0; i < first; ++i) {
            const auto& src = group->sources[i];
            if (identities[i] != (src.asset_id.empty() ? src.name : src.asset_id)) {
                return;
            }
        }
        if (refill) {
            if (group->scatter.id != scatterId) return;
            group->swapPlacements(live, rest, keys);
            SceneUI::syncInstancesToScene(ctx, *group, false);
            scheduleSceneMutationRebuilds(ctx, true);
            ctx.renderer.resetCPUAccumulation();
            ctx.start_render = true;
        } else {
            if (append && !forward) {
                const auto usesSlot = [this](const InstanceTransform& t) {
                    return t.source_index == static_cast<int>(first);
                };
                if (group->sources.back().asset_id != key ||
                    std::any_of(group->instances.begin(), group->instances.end(), usesSlot) ||
                    std::any_of(group->initial_instances.begin(), group->initial_instances.end(),
                                usesSlot)) {
                    return;
                }
            }
            if (!setScatterGroupSettings(std::to_string(id), forward ? after : before).ok) {
                return;
            }
            if (append && forward) {
                group->sources.push_back(source);
            } else if (append) {
                group->sources.pop_back();
            }
        }
        ProjectManager::getInstance().markModified();
    }

    void execute(UIContext& ctx) override { apply(ctx, true); }
    void undo(UIContext& ctx) override { apply(ctx, false); }
    Type getType() const override { return Type::Heavy; }
    bool isHeavyGeometry() const override { return true; }
    std::string getDescription() const override {
        return refill ? "Refill terrain foliage" : "Configure plant distribution";
    }
};

Result plantDistribution(InstanceGroup& group, const DistributionJson& request,
                         DistributionJson& out) {
    auto invalid = [&](const std::string& field, const std::string& reason) {
        out = {{"field", field}};
        return Result::fail(field + ": " + reason);
    };
    if (!request.contains("source_id") || !request["source_id"].is_string()) {
        return invalid("source_id", "Read the plant source first.");
    }
    if (request.contains("slot")) {
        return invalid("slot", "Distribution addresses the whole group. Omit slot.");
    }
    const auto key = "plant:" + request["source_id"].get<std::string>();
    const auto mesh = Vegetation::resolveSource(*g_ctx, key);
    if (!mesh || !mesh->geometry || group.point_sphere_mode || group.raster_sphere_candidate) {
        return Result::fail("Select an editable plant and a persistent foliage group.");
    }
    if (group.sources.empty() && !group.instances.empty()) {
        return Result::fail("Choose a multi-source group or a new empty group.");
    }
    const auto state = distributionState(group, key);
    const bool terrain = state.at("terrain").get<bool>();
    std::vector<std::string> fields;
    TerrainObject* surface = nullptr;
    if (terrain) {
        surface = TerrainManager::getInstance().getTerrainByName(group.target_node_name);
        if (!surface) {
            return Result::fail("Choose the target terrain in Foliage first.");
        }
        if (surface->nodeGraph && surface->nodeGraph->isEvaluatingAsync()) {
            return Result::fail("Wait for the terrain graph to finish, then refresh.");
        }
        const auto result = listTerrainAnalysisFields(group.target_node_name, fields);
        if (!result.ok) {
            return result;
        }
    }
    out = {{"state", state}, {"fields", fields}};
    if (request["action"] == "distribution") {
        return Result::success();
    }
    if (renderJobActive() || !request.contains("expected") || request["expected"] != state) {
        return Result::fail("Group changed or scene locked. Refresh distribution first.");
    }
    const bool refill = request["action"] == "refill";
    const bool linked = state.at("linked").get<bool>();
    auto rules = state.at("rules");
    if (request.contains("rules")) {
        if (refill || !request["rules"].is_object()) {
            return invalid("rules", "Supply a settings object with bind only.");
        }
        for (const auto& item : request["rules"].items()) {
            const auto& name = item.key();
            const auto& value = item.value();
            if (!rules.contains(name)) {
                return invalid(name, "Unknown distribution rule.");
            }
            if (rules[name].is_string()) {
                if (!terrain || !value.is_string()) {
                    return invalid(name, "Choose a field on the target terrain.");
                }
            } else if (!value.is_number() || !std::isfinite(value.get<double>()) ||
                       std::abs(value.get<double>()) > std::numeric_limits<float>::max()) {
                return invalid(name, "Expected a finite number.");
            }
            rules[name] = value;
        }
    }
    for (const char* name : {"density_mask", "scale_mask", "exclusion_mask"}) {
        const auto& field = rules.at(name).get_ref<const std::string&>();
        if (terrain && !field.empty() &&
            std::find(fields.begin(), fields.end(), field) == fields.end()) {
            return invalid(name, "Missing terrain field " + field + ". Clear it or refresh.");
        }
    }
    if (!rules["target_count"].is_number_integer() || rules["target_count"] < 0 ||
        rules["target_count"] > 5000000 || !rules["seed"].is_number_integer() ||
        rules["seed"] < INT_MIN || rules["seed"] > INT_MAX) {
        return invalid("rules", "Use an integer count (0-5000000) and a 32-bit integer seed.");
    }
    if (rules["min_distance"] < 0 || rules["slope_max"] < 0 || rules["slope_max"] > 90 ||
        rules["height_min"] > rules["height_max"] || rules["exclusion_threshold"] < 0 ||
        rules["exclusion_threshold"] > 1 || rules["scale_mask_influence"] < 0 ||
        rules["scale_mask_influence"] > 1) {
        return invalid("rules", "Check height order, spacing, slope (0-90) and factors (0-1).");
    }
    if (!refill && linked && rules == state["rules"]) {
        return Result::success();
    }
    auto cmd = std::make_unique<PlantDistribution>();
    cmd->id = group.id;
    cmd->key = key;
    cmd->target = group.target_node_name;
    cmd->first = group.sources.size();
    for (const auto& src : group.sources) {
        cmd->identities.push_back(src.asset_id.empty() ? src.name : src.asset_id);
    }
    cmd->append = !linked;
    cmd->refill = refill;
    if (refill) {
        if (!terrain || !linked || !group.point_sphere_ids.empty()) {
            return Result::fail("Bind the plant to a terrain foliage group first.");
        }
        InstanceGroup trial;
        trial.scatter.id = group.scatter.id;
        trial.brush_settings = group.brush_settings;
        trial.sources = group.sources;
        if (trial.scatterFillTerrain(surface) <= 0) {
            return Result::fail("No placements found. Check masks, spacing and height limits.");
        }
        cmd->scatterId = group.scatter.id;
        trial.swapPlacements(cmd->live, cmd->rest, cmd->keys);
    } else {
        cmd->before = distributionPatch(state.at("rules"), rules);
        cmd->after = distributionPatch(rules, state.at("rules"));
        if (!linked) {
            cmd->source.flat_meshes = {mesh};
            Vegetation::linkSource(cmd->source);
        }
    }
    g_history->executeAndRecord(*g_ctx, std::move(cmd));
    out["state"] = distributionState(group, key);
    return Result::success();
}
} // namespace

Result vegetationScatter(const nlohmann::json& request, nlohmann::json& out) {
    if (!g_ctx || !g_history) {
        return notBound();
    }
    auto invalid = [&](const char* key, const char* message) {
        out = {{"field", key}};
        return Result::fail(message);
    };
    if (!request.is_object() || !request.contains("group") || !request["group"].is_string()) {
        return invalid("group", "Supply a group name or ID as text.");
    }
    if (request.contains("action") && (request["action"] == "populate_plan" ||
        request["action"] == "populate_apply")) {
        return populateTerrain(request, out);
    }
    if (request.contains("action") && (request["action"] == "wind_play" ||
        request["action"] == "wind_stop" ||
        request["action"] == "wind_status")) {
        return plantWindAction(request, out);
    }
    if (request.contains("action") && (request["action"] == "distribution" ||
        request["action"] == "bind" || request["action"] == "refill")) {
        auto* target = findScatterGroupHelper(request.at("group").get<std::string>());
        if (!target || target->transient) {
            return invalid("group", "Select an existing persistent group.");
        }
        return plantDistribution(*target, request, out);
    }
    if (!request.contains("slot") || !request["slot"].is_number_integer() ||
        request["slot"] < 0 || request["slot"] > INT_MAX) {
        return invalid("slot", "Supply a zero-based source index.");
    }
    auto* group = findScatterGroupHelper(request.at("group").get<std::string>());
    const size_t slot = request.at("slot").get<size_t>();
    if (!group || group->transient || slot >= group->sources.size()) {
        return Result::fail("Scatter group or source not found.");
    }
    auto& src = group->sources[slot];
    if (!PlantSourceIO::linked(src) || src.flat_meshes.empty()) {
        return Result::fail("This slot has no linked plant.");
    }
    if (!Vegetation::readBinding(src.flat_meshes.front()).contains("source_id")) {
        return Result::fail("The editable recipe is unavailable.");
    }
    if (!request.contains("action") || request.at("action") == "get") {
        return vegetationSceneGet(src.asset_id, out);
    }
    if (request.at("action") != "detach" && request.at("action") != "refresh" &&
        request.at("action") != "variants") {
        return invalid("action", "Use get, detach, refresh or variants.");
    }
    if (!request.contains("source_id") || request.at("source_id") != src.asset_id.substr(6)) {
        return invalid("source_id", "Read the current source before modifying it.");
    }
    if (renderJobActive()) {
        return Result::fail("Scene locked during final render.");
    }
    if (request.at("action") == "variants") {
        return addVariants(*group, slot, request, out);
    }
    if (request.at("action") == "detach") {
        g_history->executeAndRecord(*g_ctx, std::make_unique<MakeIndependent>(group->id, slot, src));
    } else {
        auto mesh = Vegetation::resolveSource(*g_ctx, src.asset_id);
        if (!mesh) {
            return Result::fail("Plant source is unavailable.");
        }
        Vegetation::refreshLinked(*g_ctx, mesh);
        scheduleSceneMutationRebuilds(*g_ctx, true);
        g_ctx->renderer.resetCPUAccumulation();
        g_ctx->start_render = true;
    }
    return vegetationSceneGet(src.asset_id, out);
}
} // namespace rtapi
