// The Living World contract outside the engine: keys, clock maths, ledger, and proof that
// InsectWorld can be implemented from its header alone. Run: scripts/test/build_live_world_test.bat
#include "Fauna/InsectWorld.h"
#include "LiveWorld/ChangeLedger.h"
#include "LiveWorld/Spawn.h"

#include <cstdio>
#include <set>

using namespace LiveWorld;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    failures += ok ? 0 : 1;
}

namespace {
class EmptyInsects final : public Fauna::InsectWorld {
    Fauna::InsectSettings settings_;
  public:
    bool setSpecies(const std::string&, std::string& e) override { e = "none"; return false; }
    bool enableSpecies(const std::string&, bool) override { return false; }
    std::vector<Fauna::SpeciesInfo> species() const override { return {}; }
    void configure(const Fauna::InsectSettings& s) override { settings_ = s; }
    Fauna::InsectSettings settings() const override { return settings_; }
    void advance(const Fauna::InsectInput&) override {}
    void disturb(const Vec3&, float) override {}
    std::span<const Fauna::Pose> poses() const override { return {}; }
    std::span<const Fauna::Event> events() const override { return {}; }
    Fauna::InsectStats stats() const override { return {}; }
    std::vector<Fauna::Suitability> suitabilityAt(const Vec3&, const Fauna::InsectInput&) const override { return {}; }
    std::vector<uint8_t> snapshot() const override { return {}; }
    bool restore(std::span<const uint8_t>) override { return true; }
};
} // namespace
std::unique_ptr<Fauna::InsectWorld> Fauna::makeInsectWorld() { return std::make_unique<EmptyInsects>(); }

int main() {
    // Fixed numbers: a changed hash would silently move every plant in every saved world.
    static_assert(mix(0) == 0xE220A8397B1DCDAFull);
    static_assert(sourceId("") == 0xCBF29CE484222325ull);
    static_assert(sourceId("a") == 0xAF63DC4C8601EC8Cull);

    check(cellAt(0.f, 7.99f) == Cell{0, 0} && cellAt(-0.01f, 8.f) == Cell{-1, 1} &&
              cellAt(-8.f, -8.01f) == Cell{-1, -2}, "cells floor on both sides of the origin");

    const uint64_t oak = sourceId("oak");
    std::set<uint64_t> seen;
    double sum = 0.0;
    bool inside = true;
    for (int x = -16; x < 16; ++x)
        for (int z = -16; z < 16; ++z)
            for (uint32_t c = 0; c < 32; ++c) {
                const EntityKey k{oak, {x, z}, c};
                seen.insert(hashKey(k));
                const float r = random01(7, k, 0);
                inside = inside && r >= 0.f && r < 1.f;
                sum += r;
            }
    check(seen.size() == 32768, "32768 neighbouring keys do not collide");
    check(inside && std::abs(sum / 32768.0 - 0.5) < 0.01, "random01 stays in range, mean 0.5");
    const EntityKey k{oak, {3, -4}, 5};
    check(random01(7, k, 0) != random01(7, k, 1) && random01(7, k, 0) != random01(8, k, 0) &&
              random01(7, k, 0) == random01(7, k, 0), "streams and seeds differ, repeats match");

    ChangeLedger ledger;
    check(!ledger.record({}) && ledger.revision() == 0, "a key without source is refused");
    ledger.record({k, ChangeKind::Removed, 100.0, 50.0});
    ledger.record({k, ChangeKind::Depleted, 10.0, -1.0});
    check(!ledger.holds(k, ChangeKind::Removed, 99.0) && ledger.holds(k, ChangeKind::Removed, 100.0) &&
              ledger.holds(k, ChangeKind::Removed, 149.0) && !ledger.holds(k, ChangeKind::Removed, 150.0),
          "a change holds from its time until it is restored");
    check(ledger.holds(k, ChangeKind::Depleted, 1e9), "negative restore never ends");
    check(ledger.nextTransition(oak, 0.0) == 10.0 && ledger.nextTransition(oak, 10.0) == 100.0 &&
              ledger.nextTransition(oak, 100.0) == 150.0 && ledger.nextTransition(oak, 150.0) < 0.0 &&
              ledger.nextTransition(oak + 1, 0.0) < 0.0, "next transition");
    ledger.record({k, ChangeKind::Removed, 200.0, -1.0});
    check(ledger.list().size() == 2 && !ledger.holds(k, ChangeKind::Removed, 120.0), "same kind replaces");

    ChangeLedger a, b;
    for (uint32_t i = 0; i < 500; ++i) {
        a.record({{oak, {int(i % 7) - 3, 0}, i}, ChangeKind::Removed, 1.0, -1.0});
        const uint32_t j = 499 - i;
        b.record({{oak, {int(j % 7) - 3, 0}, j}, ChangeKind::Removed, 1.0, -1.0});
    }
    const auto la = a.list(), lb = b.list();
    bool same = la.size() == 500 && lb.size() == 500;
    for (size_t i = 0; same && i < la.size(); ++i) same = la[i].key == lb[i].key;
    check(same, "list order does not depend on write order");

    check(!SpawnHandle{}.valid() && !(SpawnHandle{1, 1} == SpawnHandle{1, 2}), "old handles differ");
    FixedEnvironment env;
    env.values.rain_mm_per_h = Reading::of(0.f);
    const auto s = env.sample(Vec3(0.f, 0.f, 0.f), {}, kRain | kWind);
    check(s.rain_mm_per_h.known && !s.wind_mps.known && s.wind_mps.valueOr(3.f) == 3.f,
          "unknown differs from zero");
    ChangeLedger caught;
    caught.record({k, ChangeKind::Removed, 5.0, 60.0});
    Fauna::InsectInput input;
    check(input.known_attractors == 0 && !input.ledger, "attractors and ledger start as unknown");
    input.ledger = &caught;
    input.known_attractors = Fauna::kindBit(Fauna::AttractorKind::Flower);
    check(input.ledger->holds(k, ChangeKind::Removed, 6.0) &&
              !(input.known_attractors & Fauna::kindBit(Fauna::AttractorKind::Shore)),
          "a caught insect is seen through the input; an unpublished kind stays unknown");
    check(Fauna::makeInsectWorld()->poses().empty(), "InsectWorld is implementable from its header");
    std::printf("%s\n", failures ? "FAILED" : "ALL PASS");
    return failures ? 1 : 0;
}
