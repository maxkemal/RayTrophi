#include "Blueprint/MapGenerator.h"

#include "Blueprint/WorldBlueprint.h"
#include "Vec3.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace Blueprint {
namespace {

using json = nlohmann::json;

float randUnit(std::mt19937& rng) {
    return static_cast<float>(rng() & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

float randRange(std::mt19937& rng, float lo, float hi) {
    return lo + (hi - lo) * randUnit(rng);
}

std::string sanitizePrefix(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
            out.push_back(c);
        }
    }
    if (out.empty()) {
        out = "map";
    }
    if (out.size() > 32) {
        out.resize(32);
    }
    return out;
}

json makeBoxMesh(const std::string& name, const Vec3& center, const Vec3& half_extents) {
    const float x0 = center.x - half_extents.x;
    const float x1 = center.x + half_extents.x;
    const float y0 = center.y - half_extents.y;
    const float y1 = center.y + half_extents.y;
    const float z0 = center.z - half_extents.z;
    const float z1 = center.z + half_extents.z;

    json positions = json::array({
        // Front (+Z)
        json::array({x0, y0, z1}), json::array({x1, y0, z1}),
        json::array({x1, y1, z1}), json::array({x0, y1, z1}),
        // Back (-Z)
        json::array({x1, y0, z0}), json::array({x0, y0, z0}),
        json::array({x0, y1, z0}), json::array({x1, y1, z0}),
        // Left (-X)
        json::array({x0, y0, z0}), json::array({x0, y0, z1}),
        json::array({x0, y1, z1}), json::array({x0, y1, z0}),
        // Right (+X)
        json::array({x1, y0, z1}), json::array({x1, y0, z0}),
        json::array({x1, y1, z0}), json::array({x1, y1, z1}),
        // Top (+Y)
        json::array({x0, y1, z1}), json::array({x1, y1, z1}),
        json::array({x1, y1, z0}), json::array({x0, y1, z0}),
        // Bottom (-Y)
        json::array({x0, y0, z0}), json::array({x1, y0, z0}),
        json::array({x1, y0, z1}), json::array({x0, y0, z1})
    });

    json normals = json::array({
        json::array({0.0f, 0.0f, 1.0f}),  json::array({0.0f, 0.0f, 1.0f}),
        json::array({0.0f, 0.0f, 1.0f}),  json::array({0.0f, 0.0f, 1.0f}),
        json::array({0.0f, 0.0f, -1.0f}), json::array({0.0f, 0.0f, -1.0f}),
        json::array({0.0f, 0.0f, -1.0f}), json::array({0.0f, 0.0f, -1.0f}),
        json::array({-1.0f, 0.0f, 0.0f}), json::array({-1.0f, 0.0f, 0.0f}),
        json::array({-1.0f, 0.0f, 0.0f}), json::array({-1.0f, 0.0f, 0.0f}),
        json::array({1.0f, 0.0f, 0.0f}),  json::array({1.0f, 0.0f, 0.0f}),
        json::array({1.0f, 0.0f, 0.0f}),  json::array({1.0f, 0.0f, 0.0f}),
        json::array({0.0f, 1.0f, 0.0f}),  json::array({0.0f, 1.0f, 0.0f}),
        json::array({0.0f, 1.0f, 0.0f}),  json::array({0.0f, 1.0f, 0.0f}),
        json::array({0.0f, -1.0f, 0.0f}), json::array({0.0f, -1.0f, 0.0f}),
        json::array({0.0f, -1.0f, 0.0f}), json::array({0.0f, -1.0f, 0.0f})
    });

    json uvs = json::array();
    json indices = json::array();
    for (int f = 0; f < 6; ++f) {
        const int base = f * 4;
        uvs.push_back(json::array({0.0f, 0.0f}));
        uvs.push_back(json::array({1.0f, 0.0f}));
        uvs.push_back(json::array({1.0f, 1.0f}));
        uvs.push_back(json::array({0.0f, 1.0f}));
        indices.push_back(base + 0);
        indices.push_back(base + 1);
        indices.push_back(base + 2);
        indices.push_back(base + 0);
        indices.push_back(base + 2);
        indices.push_back(base + 3);
    }

    return json{
        {"name", name},
        {"positions", std::move(positions)},
        {"normals", std::move(normals)},
        {"uvs", std::move(uvs)},
        {"indices", std::move(indices)}
    };
}

json vec3Json(const Vec3& v) {
    return json::array({v.x, v.y, v.z});
}

void addNpcWithPatrol(json& meshes,
                      json& components,
                      std::vector<std::string>& npc_names,
                      const std::string& prefix,
                      int index,
                      const Vec3& spawn_pos,
                      const std::vector<Vec3>& waypoints,
                      const std::string& role) {
    const std::string name = prefix + "_npc_" + std::to_string(index + 1);
    meshes.push_back(makeBoxMesh(
        name,
        Vec3(spawn_pos.x, spawn_pos.y + 0.9f, spawn_pos.z),
        Vec3(0.4f, 0.9f, 0.4f)
    ));
    json wp_json = json::array();
    for (const auto& wp : waypoints) {
        wp_json.push_back(vec3Json(wp));
    }
    components.push_back(json{
        {"entity", name},
        {"components", json{
            {"npc_agent", json{
                {"enabled", true},
                {"role", role},
                {"move_speed", 3.2f},
                {"sight_range", 14.0f},
                {"sight_fov_deg", 110.0f},
                {"stop_distance", 1.6f},
                {"target_entity", "player"},
                {"waypoints", std::move(wp_json)},
                {"loop_patrol", true}
            }},
            {"health", json{
                {"enabled", true},
                {"current", 100.0f},
                {"max", 100.0f}
            }},
            {"tags", json::array({"npc", role})}
        }}
    });
    npc_names.push_back(name);
}

} // namespace

bool generateMapBlueprint(const MapGenParams& params, MapGenResult& out, std::string& error) {
    const std::string preset = params.preset.empty() ? "arena" : params.preset;
    if (preset != "arena" && preset != "dungeon" && preset != "village" &&
        preset != "obstacle_course") {
        error = "unknown_map_preset: " + preset;
        return false;
    }

    const float width = std::clamp(params.width, 12.0f, 160.0f);
    const float depth = std::clamp(params.depth, 12.0f, 160.0f);
    const float wall_h = std::clamp(params.wall_height, 1.5f, 12.0f);
    const int density = std::clamp(params.density, 2, 40);
    const int npc_count = std::clamp(params.npc_count, 0, 12);
    const std::string prefix = sanitizePrefix(params.prefix);

    std::mt19937 rng(params.seed);
    json meshes = json::array();
    json components = json::array();
    std::vector<std::string> npc_names;

    const float hw = width * 0.5f;
    const float hd = depth * 0.5f;
    const float wall_t = 0.6f;
    const bool has_terrain = static_cast<bool>(params.surface_sampler);

    auto sampleGround = [&](float x, float z, float& out_y, bool& out_water) {
        out_y = 0.0f;
        out_water = false;
        if (has_terrain) {
            params.surface_sampler(x, z, out_y, out_water);
        }
    };

    // 1. Ground slab & perimeter walls (omitted when conforming to an open-world Terrain)
    if (!has_terrain) {
        meshes.push_back(makeBoxMesh(
            prefix + "_floor",
            Vec3(0.0f, -0.25f, 0.0f),
            Vec3(hw, 0.25f, hd)
        ));
        meshes.push_back(makeBoxMesh(
            prefix + "_wall_north",
            Vec3(0.0f, wall_h * 0.5f, -hd + wall_t * 0.5f),
            Vec3(hw, wall_h * 0.5f, wall_t * 0.5f)
        ));
        meshes.push_back(makeBoxMesh(
            prefix + "_wall_south",
            Vec3(0.0f, wall_h * 0.5f, hd - wall_t * 0.5f),
            Vec3(hw, wall_h * 0.5f, wall_t * 0.5f)
        ));
        meshes.push_back(makeBoxMesh(
            prefix + "_wall_west",
            Vec3(-hw + wall_t * 0.5f, wall_h * 0.5f, 0.0f),
            Vec3(wall_t * 0.5f, wall_h * 0.5f, hd - wall_t)
        ));
        meshes.push_back(makeBoxMesh(
            prefix + "_wall_east",
            Vec3(hw - wall_t * 0.5f, wall_h * 0.5f, 0.0f),
            Vec3(wall_t * 0.5f, wall_h * 0.5f, hd - wall_t)
        ));
    }

    Vec3 player_spawn(-hw + 3.0f, 0.0f, -hd + 3.0f);
    Vec3 goal_pos(hw - 3.5f, 0.0f, hd - 3.5f);

    if (preset == "arena") {
        player_spawn = Vec3(0.0f, 0.0f, hd - 3.5f);
        goal_pos = Vec3(0.0f, 0.0f, 0.0f);
        for (int i = 0; i < density; ++i) {
            const float x = randRange(rng, -hw + 4.0f, hw - 4.0f);
            const float z = randRange(rng, -hd + 4.0f, hd - 4.0f);
            if (std::hypot(x - goal_pos.x, z - goal_pos.z) < 3.5f ||
                std::hypot(x - player_spawn.x, z - player_spawn.z) < 3.5f) {
                continue;
            }
            const float bw = randRange(rng, 1.0f, 2.4f);
            const float bd = randRange(rng, 1.0f, 2.4f);
            const float bh = randRange(rng, 1.6f, (std::min)(wall_h, 3.6f));
            float gy = 0.0f;
            bool is_water = false;
            sampleGround(x, z, gy, is_water);
            if (is_water) {
                continue;
            }
            meshes.push_back(makeBoxMesh(
                prefix + "_cover_" + std::to_string(i + 1),
                Vec3(x, gy + bh * 0.5f, z),
                Vec3(bw * 0.5f, bh * 0.5f, bd * 0.5f)
            ));
        }
        for (int i = 0; i < npc_count; ++i) {
            const float angle = (6.2831853f * static_cast<float>(i)) /
                                static_cast<float>((std::max)(1, npc_count));
            const float rad = (std::min)(hw, hd) * 0.45f;
            const Vec3 p0(std::cos(angle) * rad, 0.0f, std::sin(angle) * rad);
            const Vec3 p1(std::cos(angle + 1.57f) * rad, 0.0f, std::sin(angle + 1.57f) * rad);
            const Vec3 p2(std::cos(angle + 3.14f) * rad, 0.0f, std::sin(angle + 3.14f) * rad);
            addNpcWithPatrol(meshes, components, npc_names, prefix, i, p0, {p0, p1, p2}, "patrol");
        }
    } else if (preset == "dungeon") {
        const int cols = std::clamp(density / 3, 2, 4);
        const int rows = std::clamp(density / 3, 2, 4);
        const float cell_w = (width - 2.0f * wall_t) / static_cast<float>(cols);
        const float cell_d = (depth - 2.0f * wall_t) / static_cast<float>(rows);
        const float door_gap = 2.6f;

        int wall_idx = 0;
        for (int c = 1; c < cols; ++c) {
            const float x = -hw + wall_t + static_cast<float>(c) * cell_w;
            for (int r = 0; r < rows; ++r) {
                const float z_start = -hd + wall_t + static_cast<float>(r) * cell_d;
                const float seg = (cell_d - door_gap) * 0.5f;
                if (seg > 0.5f) {
                    meshes.push_back(makeBoxMesh(
                        prefix + "_dwall_" + std::to_string(++wall_idx),
                        Vec3(x, wall_h * 0.5f, z_start + seg * 0.5f),
                        Vec3(wall_t * 0.45f, wall_h * 0.5f, seg * 0.5f)
                    ));
                    meshes.push_back(makeBoxMesh(
                        prefix + "_dwall_" + std::to_string(++wall_idx),
                        Vec3(x, wall_h * 0.5f, z_start + cell_d - seg * 0.5f),
                        Vec3(wall_t * 0.45f, wall_h * 0.5f, seg * 0.5f)
                    ));
                }
            }
        }
        for (int r = 1; r < rows; ++r) {
            const float z = -hd + wall_t + static_cast<float>(r) * cell_d;
            for (int c = 0; c < cols; ++c) {
                const float x_start = -hw + wall_t + static_cast<float>(c) * cell_w;
                const float seg = (cell_w - door_gap) * 0.5f;
                if (seg > 0.5f) {
                    meshes.push_back(makeBoxMesh(
                        prefix + "_dwall_" + std::to_string(++wall_idx),
                        Vec3(x_start + seg * 0.5f, wall_h * 0.5f, z),
                        Vec3(seg * 0.5f, wall_h * 0.5f, wall_t * 0.45f)
                    ));
                    meshes.push_back(makeBoxMesh(
                        prefix + "_dwall_" + std::to_string(++wall_idx),
                        Vec3(x_start + cell_w - seg * 0.5f, wall_h * 0.5f, z),
                        Vec3(seg * 0.5f, wall_h * 0.5f, wall_t * 0.45f)
                    ));
                }
            }
        }

        player_spawn = Vec3(-hw + wall_t + cell_w * 0.5f, 0.0f, -hd + wall_t + cell_d * 0.5f);
        goal_pos = Vec3(hw - wall_t - cell_w * 0.5f, 0.0f, hd - wall_t - cell_d * 0.5f);
        for (int i = 0; i < npc_count; ++i) {
            const int rc = (i + 1) % cols;
            const int rr = ((i + 1) / cols) % rows;
            const float cx = -hw + wall_t + (static_cast<float>(rc) + 0.5f) * cell_w;
            const float cz = -hd + wall_t + (static_cast<float>(rr) + 0.5f) * cell_d;
            const Vec3 p0(cx - cell_w * 0.2f, 0.0f, cz);
            const Vec3 p1(cx + cell_w * 0.2f, 0.0f, cz);
            addNpcWithPatrol(meshes, components, npc_names, prefix, i, p0, {p0, p1}, "patrol");
        }
    } else if (preset == "village") {
        player_spawn = Vec3(0.0f, 0.0f, hd - 4.0f);
        goal_pos = Vec3(0.0f, 0.0f, 0.0f);
        const int houses = (std::min)(density, 14);
        const float ring_r = (std::min)(hw, hd) * 0.62f;
        for (int i = 0; i < houses; ++i) {
            const float angle = (6.2831853f * static_cast<float>(i)) / static_cast<float>(houses);
            const float jitter = randRange(rng, -1.5f, 1.5f);
            const float hx = std::cos(angle) * (ring_r + jitter);
            const float hz = std::sin(angle) * (ring_r + jitter);
            const float bw = randRange(rng, 3.0f, 5.0f);
            const float bd = randRange(rng, 3.0f, 5.0f);
            const float bh = randRange(rng, 2.6f, 4.4f);
            float gy = 0.0f;
            bool is_water = false;
            sampleGround(hx, hz, gy, is_water);
            if (is_water) {
                continue;
            }
            meshes.push_back(makeBoxMesh(
                prefix + "_house_" + std::to_string(i + 1),
                Vec3(hx, gy + bh * 0.5f, hz),
                Vec3(bw * 0.5f, bh * 0.5f, bd * 0.5f)
            ));
        }
        for (int i = 0; i < npc_count; ++i) {
            const float angle = (6.2831853f * static_cast<float>(i)) /
                                static_cast<float>((std::max)(1, npc_count));
            const float pr = (std::min)(hw, hd) * 0.28f;
            const Vec3 p0(std::cos(angle) * pr, 0.0f, std::sin(angle) * pr);
            const Vec3 p1(std::cos(angle + 2.09f) * pr, 0.0f, std::sin(angle + 2.09f) * pr);
            const Vec3 p2(std::cos(angle + 4.18f) * pr, 0.0f, std::sin(angle + 4.18f) * pr);
            addNpcWithPatrol(meshes, components, npc_names, prefix, i, p0, {p0, p1, p2}, "guard");
        }
    } else {
        // obstacle_course
        player_spawn = Vec3(0.0f, 0.0f, -hd + 3.0f);
        goal_pos = Vec3(0.0f, 0.0f, hd - 3.0f);
        const int lanes = std::clamp(density, 3, 18);
        const float step_z = (depth - 8.0f) / static_cast<float>(lanes);
        for (int i = 0; i < lanes; ++i) {
            const float z = -hd + 5.0f + static_cast<float>(i) * step_z;
            const float side = (i % 2 == 0) ? -1.0f : 1.0f;
            const float bar_w = width * 0.58f;
            const float cx = side * (hw - wall_t - bar_w * 0.5f);
            meshes.push_back(makeBoxMesh(
                prefix + "_barrier_" + std::to_string(i + 1),
                Vec3(cx, wall_h * 0.4f, z),
                Vec3(bar_w * 0.5f, wall_h * 0.4f, 0.5f)
            ));
        }
        for (int i = 0; i < npc_count; ++i) {
            const float z = -hd + 6.0f + (depth - 12.0f) *
                                (static_cast<float>(i + 1) / static_cast<float>(npc_count + 1));
            const Vec3 p0(-hw + 3.0f, 0.0f, z);
            const Vec3 p1(hw - 3.0f, 0.0f, z);
            addNpcWithPatrol(meshes, components, npc_names, prefix, i, p0, {p0, p1}, "patrol");
        }
    }

    // 3. Objective / Goal trigger marker mesh
    float goal_y = 0.0f;
    bool goal_water = false;
    sampleGround(goal_pos.x, goal_pos.z, goal_y, goal_water);
    goal_pos.y = goal_y;
    const std::string goal_name = prefix + "_goal_zone";
    meshes.push_back(makeBoxMesh(
        goal_name,
        Vec3(goal_pos.x, goal_y + 0.1f, goal_pos.z),
        Vec3(1.2f, 0.1f, 1.2f)
    ));
    components.push_back(json{
        {"entity", goal_name},
        {"components", json{
            {"trigger_volume", json{
                {"enabled", true},
                {"shape", "box"},
                {"center", json::array({0.0f, 1.0f, 0.0f})},
                {"half_extents", json::array({1.5f, 1.2f, 1.5f})},
                {"local_to_entity", true},
                {"on_enter_event", "game.win"},
                {"on_exit_event", "zone.exit"}
            }},
            {"tags", json::array({"goal", "objective"})}
        }}
    });

    if (meshes.size() > MaxMeshes) {
        error = "generated_map_exceeded_max_meshes";
        return false;
    }

    out.blueprint = json{
        {"version", 1},
        {"meshes", std::move(meshes)},
        {"components", std::move(components)}
    };
    out.metadata = json{
        {"preset", preset},
        {"seed", params.seed},
        {"prefix", prefix},
        {"player_spawn", vec3Json(player_spawn)},
        {"goal_position", vec3Json(goal_pos)},
        {"npc_names", npc_names},
        {"bounds_min", json::array({-hw, -0.5f, -hd})},
        {"bounds_max", json::array({hw, wall_h, hd})},
        {"mesh_count", out.blueprint["meshes"].size()},
        {"npc_count", npc_names.size()}
    };
    return true;
}

} // namespace Blueprint
