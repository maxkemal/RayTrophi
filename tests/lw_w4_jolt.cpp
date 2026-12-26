#include "LiveWorld/SpawnBodies.h"
#define main runW1
#include "live_world_spawn_test.cpp"
#undef main
#include <unordered_map>
#include <cmath>
#include <cstdio>
#include <cstdlib>
// The Release profiling object references these two host services.
#include <string>
enum class LogLevel;
void sceneLogMessage(const std::string&, LogLevel) {}
namespace Platform {
std::uint64_t processResidentBytes() { return 0; }
}

using namespace RayTrophiSim::JoltIntegration;

static void check(bool ok, const char* what, int cycle) {
    if (ok) return;
    std::fprintf(stderr, "FAIL W4 cycle %d: %s\n", cycle, what);
    std::exit(1);
}

static JoltBodyDesc makeMesh(bool dynamic) {
    JoltBodyDesc d;
    d.shape = JoltShapeType::Mesh;
    d.motion_type = dynamic ? JoltMotionType::Dynamic : JoltMotionType::Static;
    d.dynamic = dynamic;
    d.mesh_vertices = {
        {2, 1, 4}, {4, 1, 4}, {4, 1, 6}, {2, 1, 6},
        {2, 2, 4}, {4, 2, 4}, {4, 2, 6}, {2, 2, 6}
    };
    d.mesh_indices = {
        0,1,2, 0,2,3, 4,6,5, 4,7,6, 0,4,5, 0,5,1,
        1,5,6, 1,6,2, 2,6,7, 2,7,3, 3,7,4, 3,4,0
    };
    return d;
}

int main() {
    JoltWorld world;
    JoltWorld::Config config;
    config.num_threads = 1;
    check(world.init(config), "init", 0);
    const auto baseline = world.bodyCount();
    const Vec3 origin(3.1f, 4, 5);
    const Vec3 down(0, -1, 0);
    JoltCharacterDesc walker;
    walker.feet = Vec3(3.1f, 2.001f, 5);
    const auto character = world.createCharacter(walker);
    check(character != kInvalidCharacter, "createCharacter", 0);
    SceneObjects objects;
    auto box = object("Box", Matrix4x4::identity());
    const auto shape = makeMesh(false);
    box->geometry->resize_vertices(8);
    box->geometry->indices.assign(shape.mesh_indices.begin(), shape.mesh_indices.end());
    std::copy(shape.mesh_vertices.begin(), shape.mesh_vertices.end(),
              box->geometry->get_attribute_data_mut<Vec3>("P_orig"));
    objects.push_back(box);
    SceneSpawns service;
    SceneSpawns::Hooks hooks;
    std::unordered_map<std::string, JoltBodyHandle> cache;
    hooks.attach = [&](const SpawnRecord& record, const SpawnBirth& birth) {
        JoltBodyDesc d;
        if (!spawnShape(birth, record.request.rigid_body, d) || record.request.at.x == 42) {
            return false;
        }
        check(d.dynamic == record.request.rigid_body, "body motion", 0);
        auto id = world.createBody(d);
        if (id == kInvalidBody) return false;
        cache.emplace(birth.node, id);
        return true;
    };
    hooks.rollback = [&](const std::string& name) {
        if (auto it = cache.find(name); it != cache.end()) {
            world.removeBody(it->second);
            cache.erase(it);
        }
    };
    hooks.removed = [&](const auto& names) {
        for (const auto& name : names) hooks.rollback(name);
    };
    auto request = ask("Box", 0);
    std::vector<SpawnHandle> handles;
    std::string error;
    check(service.spawn(objects, std::vector{request}, handles, error, hooks) && cache.empty(),
          "no contact requested", 0);
    RaycastHit miss;
    check(!world.raycast(origin, down, 5, miss), "no ray", 0);
    service.despawn(objects, handles, hooks);
    for (int i = 1; i <= 500; ++i) {
        request.rigid_body = i % 2 == 0;
        request.collision = !request.rigid_body;
        const auto mark = service.registry().mark();
        check(service.spawn(objects, std::vector{request}, handles, error, hooks) &&
              cache.size() == 1, "spawn", i);
        const auto body = cache.begin()->second;
        check(body != kInvalidBody && world.bodyCount() == baseline + 1, "create", i);
        RaycastHit hit;
        check(world.raycast(origin, down, 5, hit) && hit.body == body &&
              std::abs(hit.distance - 2) < 0.01f, "immediate ray", i);
        check(world.capsuleCast(origin, walker.up, walker.radius, walker.height, down, 3, hit)
              && hit.body == body, "immediate capsule", i);
        JoltCharacterState state;
        check(world.setCharacterFeet(character, walker.feet) &&
              world.stepCharacter(character, 1.f / 60.f, {}, state) &&
              state.on_ground && state.ground_body == body, "first character contact", i);
        service.despawn(objects, service.registry().since(mark), hooks);
        check(cache.empty() && objects.size() == 1, "stop cleanup", i);
        service.releaseRetired(1);
        check(world.bodyCount() == baseline, "body count", i);
        check(!world.raycast(origin, down, 5, hit), "ray after removal", i);
        check(!world.capsuleCast(origin, walker.up, walker.radius, walker.height, down, 3, hit),
              "capsule after removal", i);
        check(world.setCharacterFeet(character, walker.feet) &&
              world.stepCharacter(character, 1.f / 60.f, {}, state) &&
              !state.on_ground, "stale character contact", i);
    }
    std::puts("PASS W4.1 immediate ray and character, disabled and enabled");
    std::puts("PASS W4.2 500 cycles, no stale bodies, colliders or cache");
    auto failed = request;
    failed.at.x = 42;
    check(!service.spawn(objects, std::vector{request, failed}, handles, error, hooks) &&
          error.find("Box~") != std::string::npos && cache.empty() && handles.empty() &&
          world.bodyCount() == baseline && objects.size() == 1 && service.registry().size() == 0,
          "batch rollback", 0);
    std::puts("PASS W4.4 named batch rollback");
    hooks.restore = [&](const TriangleMesh&, DNA::GeometryDetail& clone, Matrix4x4&) {
        return copyRest(clone, shape.mesh_vertices, {});
    };
    box->geometry->get_attribute_data_mut<Vec3>("P_orig")[0] = Vec3(9, 0, 0);
    request.rotation_deg.z = 90;
    check(service.spawn(objects, std::vector{request}, handles, error, hooks) &&
          near3(last(objects).geometry->get_attribute_data<Vec3>("P")[0], -1, 2, 4) &&
          box->geometry->get_attribute_data<Vec3>("P_orig")[0].x == 9, "upright rest", 0);
    service.despawn(objects, handles, hooks);
    std::puts("PASS W4.3 rest mesh and rotation");
    check(runW1() == 0, "W1 regression", 0);
    std::puts("PASS W4.5 playback mark and W1");
    world.removeCharacter(character);
    std::puts("PASS W4 Jolt: 500 static/dynamic mesh cycles, ray, capsule, character, removal, baseline");
}
