#include "LiveWorld/LedgerIO.h"
#include "LiveWorld/WorldState.h"
#include <cstdio>
#include <cstdlib>

namespace LiveWorld {
static bool pending = false;
WorldState& worldState() { static WorldState state; return state; }
void jumpWorldTo(double time) { worldState().clock.seconds = time; pending = true; }
}
using namespace LiveWorld;
using Json = nlohmann::json;
void check(bool ok, const char* name) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) std::exit(1);
}
int main() {
    auto& w = worldState();
    w.clock = {45.75, .125f, .63f, 2.f, false};
    const EntityKey a{UINT64_MAX, {INT32_MIN, 6}, UINT32_MAX};
    const EntityKey b{1, {-1, 0}, 2};
    w.ledger.record({a, ChangeKind::Removed, 2.5, -1});
    w.ledger.record({b, ChangeKind::Depleted, 3.5, 42});
    Json project, again;
    encodeLedger(project);
    w = {};
    std::string error;
    check(decodeLedger(Json::parse(project.dump()), error) && pending &&
          w.clock.seconds == 45.75 && w.clock.rate == 2 && w.clock.day_fraction == .125f &&
          w.clock.year_fraction == .63f && w.ledger.list().size() == 2 &&
          w.ledger.holds(a, ChangeKind::Removed, 45.75), "D2.1 clock list jump");
    pending = false;
    encodeLedger(again);
    check(again.dump() == project.dump(), "D2.3 deterministic bytes");
    const auto revision = w.ledger.revision();
    int failures = 0;
    auto reject = [&](const char* path, Json value, const char* field) {
        auto broken = project;
        broken["living_world"][Json::json_pointer(path)] = value;
        const bool bad = !decodeLedger(broken, error);
        encodeLedger(again);
        if (!bad || error.find(field) == std::string::npos || pending ||
            w.ledger.revision() != revision || project != again) {
            std::printf("FAIL D2.2 %s %s\n", path, error.c_str());
            std::exit(1);
        }
        ++failures;
    };
    reject("/version", 2, "version");
    reject("/clock", nullptr, "clock");
    reject("/clock/seconds", "4", "seconds");
    reject("/clock/rate", -1, "rate");
    reject("/clock/day_fraction", 1, "day_fraction");
    reject("/clock/year_fraction", true, "year_fraction");
    reject("/items", false, "items");
    reject("/items/1/key/source", "0000000000000000", "source");
    reject("/items/1/key/source", "fffffffffffffffz", "source");
    reject("/items/1/key/source", 12, "source");
    reject("/items/1/key/cell", {1}, "cell");
    reject("/items/1/key/cell/1", UINT64_MAX, "cell[1]");
    reject("/items/1/key/candidate", -1, "candidate");
    reject("/items/1/key/candidate", 0.5, "candidate");
    reject("/items/1/kind", "cut", "kind");
    reject("/items/1/at_seconds", nullptr, "at_seconds");
    reject("/items/1/restore_seconds", "never", "restore_seconds");
    reject("/items/1/other", 1, "other");
    reject("/items/1", project["living_world"]["items"][0], "key");
    check(failures == 19, "D2.2 19 atomic field errors");
    check(decodeLedger(Json::object(), error) && w.ledger.list().empty(), "D2.2 legacy");
    Json save;
    w.ledger.record({b, ChangeKind::Removed, 0, -1});
    encodeLedger(save);
    check(decodeLedger(project, error) && decodeLedger(save, error) &&
          w.ledger.list().size() == 1 && w.ledger.holds(b, ChangeKind::Removed, 1) &&
          !w.ledger.holds(a, ChangeKind::Removed, 46), "D2.4 save replaces project");
}
