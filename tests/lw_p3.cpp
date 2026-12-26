#include "Vegetation/ScatterAttractors.h"
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <new>

static std::atomic<size_t> allocations;
void* operator new(size_t n) {
    ++allocations;
    if (auto p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
void check(bool ok, const char* name) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) std::exit(1);
}
struct Group {
    bool transient = false;
    struct { std::vector<LiveWorld::EntityKey> keys; } scatter;
    struct Item { Vec3 position, scale{1}; int source_index = 0; };
    std::vector<Item> instances, initial_instances;
};
int main() {
    using namespace LiveWorld;
    Vegetation::ScatterAttractors a;
    ChangeLedger l;
    ClockSample clock;
    Fauna::Viewer v;
    v.ring_m = 2;
    Group g;
    const float h[] = {0.5f};
    for (uint32_t i = 0; i < 1000000; ++i) {
        float x = i % 10000 + 9.f, z = i / 10000 * 10.f;
        g.instances.push_back({Vec3(x, 0, z)});
        g.scatter.keys.push_back({1, cellAt(x, z), i + 42});
    }
    a.addGroup(g, h);
    a.update(v, l, clock, true);
    auto key = a.points()[1].key;
    std::swap(g.scatter.keys[0], g.scatter.keys[1]);
    std::swap(g.instances[0], g.instances[1]);
    a.clear();
    a.addGroup(g, h);
    a.update(v, l, clock, true);
    check(a.points()[0].key == key && key.candidate == 43, "P3.1 refill key");
    const auto rev = a.attractor_revision;
    l.record({key, ChangeKind::Removed, 0, 1});
    check(a.update(v, l, clock, true) && !a.points()[0].active &&
          a.attractor_revision == rev + 1, "P3.2 removed");
    clock.seconds = 1;
    check(a.update(v, l, clock, true) && a.points()[0].active, "P3.2 expiry");
    l.record({key, ChangeKind::Depleted, 1, -1});
    check(a.update(v, l, clock, true) && !a.points()[0].active, "P3.2 depleted");
    check(a.update(v, l, clock, false) && !a.points()[1].active, "P3.2 season");
    const auto before = a.visits, generation = a.attractor_revision, count = allocations.load();
    clock.seconds = 2;
    a.update(v, l, clock, false);
    check(a.attractor_revision == generation && allocations.load() == count &&
          a.visits == before, "P3.2 idle allocations=0 visits=0");
    check(a.points().size() == 2 && before < 1000, "P3.3 1M ring+8m");
    v.at.x = -100;
    a.update(v, l, clock, true);
    check(a.points().empty() && a.known_attractors == 1, "P3.4 known empty");
    a.clear();
    a.update(v, l, clock, true);
    check(a.known_attractors == 0, "P3.4 unknown");
    Water::ShoreFieldData shore;
    shore.desc.width = shore.desc.height = 2;
    shore.desc.worldSizeX = shore.desc.worldSizeZ = 2;
    shore.signedDistance = {-1,1,-1,1};
    a.addShore(shore, 2);
    v.at.x = 0;
    a.update(v, l, clock, true);
    check(a.points().size() == 2 && a.points()[0].at.x == 1 &&
          a.known_attractors == Fauna::kindBit(Fauna::AttractorKind::Shore), "P3 shore");
}
