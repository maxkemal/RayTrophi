// Spawning into the CPU scene, outside the engine. Run: scripts/test/build_live_world_test.bat
#include "LiveWorld/SceneSpawns.h"

#include "DNA/GeometryDetail.h"
#include "Matrix4x4.h"
#include "Transform.h"
#include "TriangleMesh.h"

#include <cmath>
#include <cstdio>
#include <limits>

using namespace LiveWorld;

// The parts of TriangleMesh.cpp that this test needs, without the renderer behind them.
TriangleMesh::TriangleMesh() { geometry = std::make_shared<DNA::GeometryDetail>(); }
bool TriangleMesh::hit(const Ray&, float, float, HitRecord&, bool) const { return false; }
bool TriangleMesh::bounding_box(float, float, AABB&) const { return false; }
bool TriangleMesh::hasSkinWeights() const { return geometry && !geometry->skin_weights.empty(); }

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    failures += ok ? 0 : 1;
}
static bool near3(const Vec3& a, float x, float y, float z) {
    return std::abs(a.x - x) < 1e-4f && std::abs(a.y - y) < 1e-4f && std::abs(a.z - z) < 1e-4f;
}

static std::shared_ptr<DNA::GeometryDetail> triangle(bool local) {
    auto g = std::make_shared<DNA::GeometryDetail>();
    g->resize_vertices(3);
    g->indices = {0, 1, 2};
    for (const char* name : {"P", "N", "P_orig", "N_orig"}) {
        if (local || (name[1] == '\0')) g->add_attribute<Vec3>(name);
    }
    const Vec3 p[3] = {{0, 0, 0}, {1, 0, 0}, {0, 0, 1}};
    for (int i = 0; i < 3; ++i) {
        g->get_attribute_data_mut<Vec3>(local ? "P_orig" : "P")[i] = p[i];
        g->get_attribute_data_mut<Vec3>(local ? "N_orig" : "N")[i] = Vec3(0, 1, 0);
    }
    return g;
}
static std::shared_ptr<TriangleMesh> object(const char* name, const Matrix4x4& matrix) {
    auto mesh = std::make_shared<TriangleMesh>();
    mesh->geometry = triangle(true);
    mesh->nodeName = name;
    mesh->transform = std::make_shared<Transform>(matrix);
    return mesh;
}
static SpawnRequest ask(const char* source, float x, uint32_t candidate = 0) {
    SpawnRequest r;
    r.source = source;
    r.at = Vec3(x, 0, 0);
    if (candidate) r.key = {sourceId("test"), {0, 0}, candidate};
    return r;
}
static const TriangleMesh& last(const SceneObjects& objects) {
    return static_cast<const TriangleMesh&>(*objects.back());
}

int main() {
    SceneSpawns spawns;
    SceneObjects scene;
    scene.push_back(object("Rock", Matrix4x4::translation(Vec3(100, 0, 0)) * Matrix4x4::scaling(Vec3(2, 2, 2))));
    scene.push_back(object("Lamp", Matrix4x4::identity()));
    scene.push_back(object("Lamp", Matrix4x4::identity())); // second material of the same node
    scene.push_back(object("Deer", Matrix4x4::identity()));
    static_cast<TriangleMesh&>(*scene.back()).geometry->skin_weights.resize(3);
    scene.push_back(object("Deleted", Matrix4x4::identity()));
    const SceneObjects authored = scene;

    uint64_t generation = 10;
    int changed = 0;
    std::vector<std::string> removed;
    SceneSpawns::Hooks hooks;
    hooks.source_hidden = [](const std::string& n) { return n == "Deleted"; };
    hooks.changed = [&] { ++changed; ++generation; };
    hooks.removed = [&](const std::vector<std::string>& n) { removed = n; };
    hooks.generation = [&] { return generation; };

    std::vector<SpawnHandle> h;
    std::string error;
    SpawnRequest turned = ask("Rock", 5);
    turned.rotation_deg = Vec3(0, 90, 0);
    turned.scale = Vec3(3, 3, 3);
    check(spawns.spawn(scene, std::vector{turned}, h, error, hooks) && scene.size() == 6 && changed == 1,
          "a copy enters the scene, one change is reported");
    const Vec3* p = last(scene).geometry->get_positions();
    check(near3(p[0], 5, 0, 0) && near3(p[1], 5, 0, -6), "world positions: request on top of the source's scale");
    check(near3(last(scene).geometry->get_positions_orig()[1], 1, 0, 0) &&
              near3(last(scene).geometry->get_normals()[0], 0, 1, 0), "local positions stay, normals follow");
    check(last(scene).transient && last(scene).visible && last(scene).nodeName != "Rock", "transient, visible, own name");
    check(near3(static_cast<TriangleMesh&>(*scene[0]).geometry->get_positions_orig()[1], 1, 0, 0) &&
              static_cast<TriangleMesh&>(*scene[0]).geometry != last(scene).geometry, "the source is untouched");

    const SpawnHandle rock = h[0];
    const std::string rock_name = last(scene).nodeName;
    const std::weak_ptr<Hittable> rock_mesh = scene.back();
    check(spawns.despawn(scene, std::vector{rock}, hooks) == 1 && scene == authored &&
              removed == std::vector{rock_name}, "removing gives the authored scene back, in order");
    check(spawns.despawn(scene, std::vector{rock}, hooks) == 0 && changed == 2, "an old handle does nothing");
    check(!rock_mesh.expired() && spawns.releaseRetired(11) == 0 &&
              !rock_mesh.expired(), "a removed mesh stays in memory while old users may read it");
    check(spawns.releaseRetired(12) == 1 && rock_mesh.expired(), "and is freed when they moved on");
    check(spawns.spawn(scene, std::vector{ask("Rock", 1)}, h, error, hooks) && h[0].slot == rock.slot &&
              !spawns.registry().find(rock) && last(scene).nodeName != rock_name,
          "a reused slot refuses the old handle and has a new name");
    check(spawns.spawn(scene, std::vector{ask("Lamp", 1)}, h, error, hooks) && scene.size() == 8 &&
              spawns.despawn(scene, h, hooks) == 1 && scene.size() == 6, "all meshes of a node are one object");

    const SceneObjects before = scene;
    const size_t alive = spawns.registry().size();
    const auto refused = [&](std::vector<SpawnRequest> r, const char* text) {
        error.clear();
        return !spawns.spawn(scene, r, h, error, hooks) && error.find(text) != std::string::npos &&
               h.empty() && scene == before && spawns.registry().size() == alive;
    };
    SpawnRequest nan = ask("Rock", std::numeric_limits<float>::quiet_NaN());
    SpawnRequest mirrored = ask("Rock", 0), solid = ask("Rock", 0);
    mirrored.scale.x = -1;
    solid.collision = true;
    check(refused({ask("Rock", 1), ask("Nothing", 1)}, "Nothing") && refused({ask("Deleted", 1)}, "no such") &&
              refused({ask("Deer", 1)}, "skeleton") && refused({nan}, "finite") &&
              refused({mirrored}, "positive") && refused({solid}, "collision") &&
              refused({ask("Rock", 1, 7), ask("Rock", 2, 7)}, "already alive"),
          "a bad request is named and nothing of its batch is made");

    SpawnHandle g;
    SpawnRequest made = ask("generated", 4, 9);
    check(spawns.spawnGeometry(scene, made, triangle(false), g, error, hooks) &&
              near3(last(scene).geometry->get_positions()[1], 5, 0, 0) &&
              near3(last(scene).geometry->get_positions_orig()[1], 1, 0, 0) &&
              spawns.registry().findKey(made.key)->handle == g, "geometry made while running, found by key");
    auto broken = triangle(false);
    broken->indices[2] = 3;
    check(!spawns.spawnGeometry(scene, ask("generated", 0), broken, g, error, hooks), "an index outside is refused");

    const uint64_t mark = spawns.registry().mark();
    std::vector<SpawnRequest> many;
    for (int i = 0; i < 500; ++i) many.push_back(ask("Rock", float(i)));
    const int changes = changed;
    check(spawns.spawn(scene, many, h, error, hooks) && changed == changes + 1 && scene.size() == 507,
          "500 copies are one change");
    check(spawns.despawn(scene, spawns.registry().since(mark), hooks) == 500 && scene.size() == 7 &&
              spawns.registry().size() == 2, "a session undoes only its own births");
    check(spawns.releaseRetired(generation) == 502 && spawns.retired() == 0, // 500 rocks, one lamp of two meshes
          "memory returns to the start");

    // What the viewport is told (package W2).
    auto& seen = spawns.changes();
    seen.take();
    std::vector<SpawnHandle> first, second;
    spawns.spawn(scene, std::vector{ask("Rock", 1)}, first, error, hooks);
    const std::string one = last(scene).nodeName;
    spawns.spawn(scene, std::vector{ask(one.c_str(), 2)}, second, error, hooks);
    const std::string two = last(scene).nodeName;
    auto batch = seen.take();
    check(batch.whole && batch.to == generation && batch.from == generation - 2 && batch.gone.empty() &&
              batch.births.size() == 2 && batch.births[0].source == "Rock" && batch.births[1].source == one &&
              batch.births[1].meshes[0] == scene.back() && spawns.owns(two) && !spawns.owns("Rock"),
          "births name their source, the generations close the gap");
    spawns.despawn(scene, first, hooks);
    spawns.despawn(scene, second, hooks);
    batch = seen.take();
    check(batch.gone == std::vector{one, two} && batch.births.empty() && seen.empty() && !spawns.owns(two),
          "removals are told by name");
    spawns.spawn(scene, std::vector{ask("Rock", 1)}, first, error, hooks);
    spawns.spawn(scene, std::vector{ask(last(scene).nodeName.c_str(), 2)}, second, error, hooks);
    spawns.despawn(scene, first, hooks);
    batch = seen.take();
    check(batch.gone.empty() && batch.births.size() == 1 && batch.births[0].source == "Rock",
          "born and gone unseen leaves no trace, its copy keeps the look");
    spawns.despawn(scene, second, hooks);
    ++generation; // an edit nobody told the viewport about
    spawns.spawn(scene, std::vector{ask("Rock", 1)}, first, error, hooks);
    check(!seen.take().whole, "another change in between asks for a full build");
    spawns.despawn(scene, first, hooks);
    check(spareRows(1, 1) == 8 && spareRows(300, 100) == 200, "free rows grow with the crowd");

    const SpawnHandle old = spawns.registry().since(0)[0];
    spawns.sceneCleared();
    check(seen.empty(), "a closed scene leaves nothing to apply");
    scene = authored;
    check(!spawns.registry().find(old) && spawns.registry().size() == 0 &&
              spawns.spawn(scene, std::vector{ask("Rock", 1, 9)}, h, error, hooks) && !spawns.registry().find(old),
          "handles from a closed scene stay refused in the next one");
    std::printf("%s\n", failures ? "FAILED" : "ALL PASS");
    return failures ? 1 : 0;
}
