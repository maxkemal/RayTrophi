#include "Vegetation/ScatterVisibility.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace LiveWorld;

#define CHECK(expr) do { if (!(expr)) { std::cerr << "FAIL " << __LINE__ << ": " #expr; std::exit(1); } } while (0)

struct TestGroup {
    bool transient = false;
    struct {
        uint64_t source() const { return sourceId("forest"); }
        uint64_t brush() const { return sourceId("forest#brush"); }
        std::vector<EntityKey> keys;
    } scatter;
    std::vector<float> instances;
    std::vector<float> initial_instances;
    int dirty = 0;
    void markTransformsDirty() { ++dirty; }
};

struct Groups : std::vector<TestGroup> {
    int scans = 0;
    auto begin() {
        ++scans;
        return std::vector<TestGroup>::begin();
    }
};

int main() {
    Groups groups;
    groups.resize(2);
    auto& g = groups[0];
    g.instances = {1, 3, 5};
    g.initial_instances = {1, 2, 4};
    g.scatter.keys = {{g.scatter.source(), {0, 0}, 4},
                      {g.scatter.source(), {0, 0}, 7},
                      {g.scatter.brush(), {0, 0}, 7}};
    groups[1] = g;
    groups[1].transient = true;
    const auto keys = g.scatter.keys;
    const auto live = g.instances;
    const auto rest = g.initial_instances;
    ChangeLedger ledger;
    Vegetation::ScatterVisibility mask;
    const auto tick = [&](double now, bool jumped = false) {
        const bool changed = mask.update(groups, ledger, now, jumped);
        CHECK(g.instances == live && g.initial_instances == rest && g.scatter.keys == keys);
        CHECK(groups[1].dirty == 0 && mask.visible(groups[1], 1));
        return changed;
    };

    CHECK(ledger.record({keys[1], ChangeKind::Removed, 10, 5}));
    CHECK(ledger.record({keys[0], ChangeKind::Depleted, 0, -1}));
    CHECK(ledger.record({keys[2], ChangeKind::Removed, 12, 1}));
    CHECK(!tick(0) && mask.visible(g, 1));
    CHECK(tick(10) && !mask.visible(g, 1));
    CHECK(mask.visible(g, 0) && mask.visible(g, 2));
    const int scans = groups.scans;
    for (int i = 0; i < 10000; ++i) CHECK(!tick(10 + i * 0.0001));
    CHECK(groups.scans == scans && g.dirty == 1);
    CHECK(tick(12) && !mask.visible(g, 2) && !mask.visible(g, 1));
    CHECK(tick(13) && mask.visible(g, 2));
    CHECK(tick(15) && mask.visible(g, 1));
    CHECK(tick(11) && !mask.visible(g, 1));
    CHECK(tick(9) && mask.visible(g, 1));
    CHECK(!tick(100, true) && mask.visible(g, 1));
    CHECK(ledger.record({keys[1], ChangeKind::Removed, 100, -1}));
    CHECK(tick(100) && !mask.visible(g, 1));
    CHECK(!tick(1000000));
    CHECK(ledger.record({keys[1], ChangeKind::Removed, 1000001, 0}));
    CHECK(tick(1000000) && mask.visible(g, 1));
    CHECK(!tick(1000001));
    CHECK(ledger.record({{g.scatter.source(), {-1, 0}, 7}, ChangeKind::Removed, 0, -1}));
    CHECK(!tick(1000001) && mask.visible(g, 1));

    // Same revision, different ledger. Reorder and restore as a refill/undo would.
    ChangeLedger replacement;
    for (uint64_t i = 0; i < ledger.revision(); ++i) {
        CHECK(replacement.record({keys[2], ChangeKind::Removed, 0, -1}));
    }
    CHECK(mask.update(groups, replacement, 1e6 + 1) && !mask.visible(g, 2));
    std::swap(g.scatter.keys[0], g.scatter.keys[2]);
    CHECK(!mask.visible(g, 0) && mask.visible(g, 2));
    std::swap(g.scatter.keys[0], g.scatter.keys[2]);
    replacement.clear();
    CHECK(mask.update(groups, replacement, 1e6 + 1) && mask.visible(g, 2));
    CHECK(g.scatter.keys == keys && g.instances == live && g.initial_instances == rest);
    CHECK(replacement.record({keys[1], ChangeKind::Removed, 0, -1}));
    g.transient = true;
    CHECK(!mask.update(groups, replacement, 2));
    g.transient = false;
    mask.invalidate();
    CHECK(mask.update(groups, replacement, 2) && !mask.visible(g, 1));
    const int beforeJump = groups.scans;
    CHECK(!mask.update(groups, replacement, 3, true) && groups.scans > beforeJump);
    std::cout << "PASS P2 visibility: stable slots, brush, expiry, rewind, jump, revision, 10000 idle ticks"
              << std::endl;
}
