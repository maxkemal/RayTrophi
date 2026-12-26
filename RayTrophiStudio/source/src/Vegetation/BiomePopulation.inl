// Included once by VegetationScatter.cpp. Authoring only, baked scatter stays portable.
#include "BiomePopulation.h"
#include <bit>
#include <fstream>

namespace rtapi {
namespace {
using namespace BiomePopulation;
struct PopulationCommand final : SceneCommand {
    std::vector<InstanceGroup> pending;
    std::vector<int> ids;

    void refresh(UIContext& ctx) {
        scheduleSceneMutationRebuilds(ctx, true);
        ctx.renderer.resetCPUAccumulation();
        ctx.start_render = true;
        ProjectManager::getInstance().markModified();
    }

    void execute(UIContext& ctx) override {
        auto& manager = InstanceManager::getInstance();
        for (const auto& group : pending) {
            if (manager.findGroupByName(group.name) || (group.id >= 0 && manager.getGroup(group.id))) {
                return;
            }
        }
        for (auto& group : pending) {
            int id = manager.createGroup(group.name, group.target_node_name, {});
            auto* live = manager.getGroup(id);
            if (group.id < 0) {
                group.id = id;
            }
            *live = std::move(group);
            ids.push_back(live->id);
            SceneUI::syncInstancesToScene(ctx, *live, false);
        }
        pending.clear();
        refresh(ctx);
    }

    void undo(UIContext& ctx) override {
        auto& manager = InstanceManager::getInstance();
        for (int id : ids) {
            if (auto* group = manager.getGroup(id)) {
                SceneUI::syncInstancesToScene(ctx, *group, true);
                pending.push_back(std::move(*group));
                manager.deleteGroup(id);
            }
        }
        ids.clear();
        refresh(ctx);
    }

    Type getType() const override { return Type::Heavy; }
    bool isHeavyGeometry() const override { return true; }
    std::string getDescription() const override { return "Populate terrain vegetation"; }
};

std::vector<Cell> populationCells(TerrainObject& terrain, const Json& cfg, int n,
                                  unsigned seed, float& step) {
    const auto& h = terrain.heightmap;
    require(h.width >= 2 && h.height >= 2 && h.data.size() == size_t(h.width)*h.height &&
            h.scale_xz > 0 && !terrain.renderAsWater, "Select a land terrain with height data.");
    auto world = [&](float x, float y, float z) {
        Vec4 p(x, y, z, 1);
        return terrain.transform ? terrain.transform->getFinal().multiplyVector(p).xyz()
                                 : Vec3(x, y, z);
    };
    auto origin = world(0, 0, 0);
    auto dx = world(h.scale_xz, 0, 0) - origin;
    auto dz = world(0, 0, h.scale_xz) - origin;
    auto up = world(0, 1, 0) - origin;
    require(dx.length() > 0 && std::abs(dx.length()-dz.length()) < dx.length()*0.001f &&
            std::abs(dx.y)+std::abs(dz.y) < 0.001f && up.y > 0,
            "Use level terrain with uniform XZ scale.");
    step = dx.length()/n;
    const float sea = cfg.value("sea_y", 0.f);
    const float air = cfg.value("temperature", 18.f);
    const float rain = cfg.value("moisture", 0.55f);
    const float lapse = cfg.value("lapse", 0.0065f);
    require(rain >= 0 && rain <= 1, "Moisture must be in [0,1].");
    using Field = const std::vector<float>*;
    auto field = [&](const std::string& name, bool required = false) -> Field {
        auto it = terrain.analysisFields.find(name);
        if (it == terrain.analysisFields.end()) {
            require(!required, "Missing terrain field: " + name);
            return nullptr;
        }
        require(it->second && it->second->size() == h.data.size(), "Stale field: " + name);
        return it->second.get();
    };
    std::vector<Field> masks;
    for (auto name : {"infrastructure.road_core", "infrastructure.foliage_exclusion",
                      "road", "trail", "path"}) {
        if (auto f = field(name)) {
            masks.push_back(f);
        }
    }
    const auto extra = cfg.value("exclude", Json::array());
    require(extra.is_array() && extra.size() <= 16, "Use up to 16 exclusion field names.");
    for (const auto& name : extra) {
        masks.push_back(field(name.get<std::string>(), true));
    }
    Field lake = field("__HydrologyLakeMask");
    Field water = field(cfg.value("water_field", "water"), cfg.contains("water_field"));
    Field moisture = field(cfg.value("moisture_field", "moisture"), cfg.contains("moisture_field"));
    Field temp = field(cfg.value("temperature_field", "temperature"), cfg.contains("temperature_field"));
    std::vector<Cell> cells;
    cells.reserve(n*n);
    for (int i = 0; i < n*n; ++i) {
        float u = (i%n + 0.15f + 0.7f*unit(seed+2*i))/n;
        float v = (i/n + 0.15f + 0.7f*unit(seed+2*i+1))/n;
        float x = u*(h.width-1), z = v*(h.height-1);
        int a = int(z)*h.width + int(x), b = a+h.width;
        float tx = x-int(x), tz = z-int(z);
        auto sample = [&](const std::vector<float>& f) {
            return std::lerp(std::lerp(f[a], f[a+1], tx), std::lerp(f[b], f[b+1], tx), tz);
        };
        auto point = world(u*h.scale_xz, sample(h.data)*h.scale_y, v*h.scale_xz);
        float scale = up.y*h.scale_y/dx.length();
        float sx = std::lerp(h.data[a+1]-h.data[a], h.data[b+1]-h.data[b], tz)*(h.width-1);
        float sz = std::lerp(h.data[b]-h.data[a], h.data[b+1]-h.data[a+1], tx)*(h.height-1);
        bool blocked = std::any_of(masks.begin(), masks.end(), [&](Field m) {
            return sample(*m) > 0.001f;
        });
        bool wet = point.y <= sea || (lake && sample(*lake) > 0.001f) ||
                   (water && sample(*water) > 0.001f);
        cells.push_back({point.x, point.y, point.z,
                         std::atan(std::hypot(sx, sz)*std::abs(scale))*57.29578f,
                         temp ? sample(*temp) : air-lapse*(point.y-sea),
                         moisture ? sample(*moisture) : rain, blocked, wet});
    }
    shoreline(cells, n, step);
    return cells;
}

Result populateTerrain(const Json& request, Json& out) {
    try {
        const bool apply = request.at("action") == "populate_apply";
        const auto name = request.at("group").get<std::string>();
        auto* terrain = TerrainManager::getInstance().getTerrainByName(name);
        require(terrain, "Choose an existing terrain by name.");
        require(!apply || !renderJobActive(), "Wait for the render to finish.");
        auto cfg = request.value("rules", Json::object());
        require(cfg.is_object(), "Expected population rules.");
        if (!cfg.contains("profiles")) {
            std::ifstream file("assets/vegetation/biome_profiles.json");
            require(file.good(), "Supply rules.profiles or install assets/vegetation/biome_profiles.json.");
            file >> cfg["profiles"];
        }
        auto plants = parse(cfg.at("profiles"));
        const unsigned seed = integer(cfg, "seed", 42, 0, 999999);
        const int n = integer(cfg, "grid", 128, 2, 1024);
        const int limit = integer(cfg, "limit", 5000, 0, 250000);
        const int count = integer(cfg, "variants", 3, 2, 4);
        float step = 0;
        auto cells = populationCells(*terrain, cfg, n, seed, step);
        plan(plants, cells, n, step, cfg.value("treeline", 1700.f), seed, limit);
        auto cmd = std::make_unique<PopulationCommand>();
        out = {{"species", Json::array()}, {"grid_m", step}, {"applied", false}};
        // Compare inputs and actual placements before creating meshes or materials.
        out["rules"] = cfg;
        unsigned signature = seed;
        size_t total = 0;
        for (auto& s : plants) {
            std::string key = "Biome/" + name + "/" + s.name;
            bool exists = InstanceManager::getInstance().findGroupByName(key) != nullptr;
            s.stats["existing"] = exists;
            s.stats["group"] = key;
            out["species"].push_back(s.stats);
            if (!shouldCreate(s, exists)) {
                continue;
            }
            total += s.sites.size();
            for (int i : s.sites) {
                const auto& c = cells[i];
                for (float value : {c.x, c.y, c.z}) {
                    signature = mix(signature ^ std::bit_cast<unsigned>(value));
                }
            }
        }
        out["new_instances"] = total;
        out["placement_checksum"] = signature;
        if (!apply || total == 0) {
            return Result::success();
        }
        require(request.contains("expected") && request.at("expected") == out,
                "Plan first and send the current plan as expected.");
        for (const auto& s : plants) {
            if (!shouldCreate(s, s.stats.at("existing").get<bool>())) {
                continue;
            }
            const auto key = s.stats.at("group").get<std::string>();
            auto& group = cmd->pending.emplace_back();
            group.id = -1;
            group.name = key;
            group.target_type = InstanceGroup::TargetType::TERRAIN;
            group.target_node_name = group.source_node_name = name;
            group.wind_settings.enabled = true;
            group.wind_settings.inherit_atmosphere = true;
            group.brush_settings.seed = seed;
            for (int j = 0; j < count; ++j) {
                auto params = s.parameters;
                params["seed"] = (seed+j)%1000000;
                Vegetation::PreviewCache cache;
                Json prepared;
                auto r = vegetationPrepareScene({{"species", s.name}, {"parameters", params}},
                                                cache, prepared);
                require(r.ok, s.name + ": " + r.error);
                auto mesh = Vegetation::makeVariantMesh(cache, prepared, key+std::to_string(j));
                require(bool(mesh), "Cannot create materials for " + s.name);
                auto& src = group.sources.emplace_back();
                src.asset_id = "plant:" +
                    Vegetation::readBinding(mesh).at("source_id").get<std::string>();
                PlantSourceIO::assign(src, mesh);
                src.weight = 1.f/count;
            }
            std::vector<InstanceTransform> batch;
            for (int i : s.sites) {
                const auto& c = cells[i];
                InstanceTransform t(Vec3(c.x, c.y, c.z), Vec3(0, unit(i+seed)*360, 0),
                                    Vec3(0.9f + 0.2f*unit(i+seed+31)));
                t.source_index = mix(seed+i)%count;
                batch.push_back(t);
            }
            group.addInstances(batch);
        }
        g_history->executeAndRecord(*g_ctx, std::move(cmd));
        out["applied"] = true;
        return Result::success();
    } catch (const std::exception& e) {
        out = {{"field", "rules"}};
        return Result::fail(e.what());
    }
}
} // namespace
} // namespace rtapi
