#include "Physics/Jolt/JoltWorld.h"
#include "Vegetation/ScatterVisibility.h"
#include "json.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>

enum class LogLevel;
void sceneLogMessage(const std::string&, LogLevel) {}
namespace Platform {
std::uint64_t processResidentBytes() { return 0; }
}

using namespace RayTrophiSim::JoltIntegration;
using json = nlohmann::json;
struct InstanceGroup {
    std::string name;
    bool transient = false, point_sphere_mode = false;
    struct Source { std::string name; };
    std::vector<Source> sources{{"trunk"}};
    struct Item {
        Vec3 position, scale{1};
        int source_index = 0;
        Matrix4x4 toMatrix() const { return Matrix4x4::translation(position); }
    };
    std::vector<Item> instances, initial_instances;
    struct {
        std::vector<LiveWorld::EntityKey> keys;
        uint64_t source() const { return keys.front().source; }
        uint64_t brush() const { return source() + 100; }
    } scatter;
    void markTransformsDirty() {}
};
struct InstanceManager {
    Vegetation::ScatterVisibility visibility;
    std::vector<InstanceGroup> groups;
    int calls = 0;
    static InstanceManager& getInstance() { static InstanceManager im; return im; }
    const auto& getGroups() const { return groups; }
    bool isScatterVisible(const InstanceGroup& g, size_t i) const {
        ++getInstance().calls;
        return visibility.visible(g, i);
    }
    uint64_t scatterVisibilityGeneration(uint64_t source) const {
        return visibility.generation(source);
    }
};
namespace AppRuntime {
struct ScatterContactRule {
    std::string group, source;
    float radius = .5f, height = 4;
    bool solid = true;
};
enum class ColliderMode { List };
const char* colliderModeNames[] = {"list"};
struct CharacterControllerConfig {
    bool colliders_object_form = false;
    ColliderMode collider_mode = ColliderMode::List;
    std::vector<std::string> collider_exclude, colliders;
    std::vector<ScatterContactRule> scatter_contacts;
    float capsule_radius = .3f;
};
void invalid(const std::string&) { std::abort(); }
std::string text(const json&, const char*) { return {}; }
float scalar(const json&, const char*, float, float, float) { return 0; }
}
#include <ScatterContact.inl>

void check(bool ok, const char* label) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", label);
    if (!ok) std::exit(1);
}

int main() {
    using namespace AppRuntime;
    using namespace LiveWorld;
    JoltWorld world;
    JoltWorld::Config cfg;
    cfg.num_threads = 1;
    check(world.init(cfg), "world");
    auto& im = InstanceManager::getInstance();
    CharacterControllerConfig config;
    for (uint32_t i = 0; i < 3; ++i) {
        auto& g = im.groups.emplace_back();
        g.name = std::to_string(i);
        g.instances.push_back({Vec3(float(i * 10), 0, 0)});
        g.scatter.keys.push_back({1 + i, {0,0}, 9});
        config.scatter_contacts.push_back({g.name, "", .5f, 4, i != 2});
    }
    std::vector<uint32_t> owned;
    ScatterContacts::Names names;
    ScatterContacts contacts;
    check(contacts.prepare(config, world, owned, names) && owned.size() == 2, "prepare");
    const auto unaffected = owned.back();
    auto hit = [&] {
        RaycastHit result;
        return world.raycast(Vec3(-2,1,0), Vec3(1,0,0), 4, result);
    };
    check(hit(), "initial contact");
    ChangeLedger ledger;
    auto tick = [&](double now) {
        im.visibility.update(im.groups, ledger, now);
        contacts.refresh(config, world, owned, names);
    };
    JoltCharacterDesc player;
    player.feet = Vec3(-10, 0, 0);
    auto handle = world.createCharacter(player);
    JoltCharacterStep step;
    step.gravity = Vec3(0);
    step.desired_velocity = Vec3(1,0,0);
    JoltCharacterState before, after;
    check(world.stepCharacter(handle, 1.f/60, step, before), "walk");
    ledger.record({im.groups[0].scatter.keys.front(), ChangeKind::Removed, 0, 1});
    tick(0);
    check(!hit() && owned.size() == 1, "W6.1 cut first tick");
    check(world.stepCharacter(handle, 1.f/60, step, after) &&
          (after.velocity-before.velocity).length() < 1e-5f &&
          (after.feet-before.feet-before.velocity*(1.f/60)).length() < .0001f,
          "W6.1 position and velocity continuous");
    const auto calls = im.calls;
    for (int i = 0; i < 60; ++i) tick(i/60.);
    check(contacts.builds == 2 && im.calls == calls, "W6.2 no idle rebuild");
    tick(1);
    check(hit(), "W6.1 restored");
    check(contacts.builds == 3 && owned.front() == unaffected &&
          world.bodyCount() == 2, "W6.2 one group");
    check(im.calls == 5, "W6.3 manager visibility");
    ledger.record({im.groups[2].scatter.keys.front(), ChangeKind::Removed, 1, -1});
    tick(1);
    check(contacts.touchCount == 0 && contacts.builds == 3, "W6 touch");
    world.removeCharacter(handle);
}
