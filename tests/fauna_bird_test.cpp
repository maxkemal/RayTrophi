#include <bit>
#include "Fauna/BirdWorld.h"
#include "LiveWorld/Environment.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void require(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

std::string readText(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    require(f.is_open(), "open bird species");
    std::ostringstream ss;
    ss << f.rdbuf();
    auto text = ss.str();
    const auto disabled = text.find(R"("enabled": false)");
    if (disabled != std::string::npos) {
        text.replace(disabled, 16, R"("enabled": true)");
    }
    return text;
}

} // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "RayTrophiStudio/assets/fauna/birds";
    auto w = Fauna::makeBirdWorld();
    std::string err;
    require(w->setSpecies(readText(dir + "/sparrow.json"), err), err.c_str());
    require(w->setSpecies(readText(dir + "/crow.json"), err), err.c_str());
    require(w->setSpecies(readText(dir + "/hawk.json"), err), err.c_str());

    // 1. Disabled = zero cost & zero birds.
    w->configure({false, 1, 1.0f, 250.0f, 2000});
    LiveWorld::FixedEnvironment env;
    env.values.ground_y = LiveWorld::Reading::of(0.0f);
    Fauna::BirdInput in;
    in.environment = &env;
    in.clock.day_fraction = 0.5f;
    w->advance(in);
    require(w->poses().empty(), "B1#4 disabled zero birds");

    {
        auto flock = Fauna::makeBirdWorld();
        require(flock->setSpecies(readText(dir + "/sparrow.json"), err), err.c_str());
        require(bool(flock->species()[0].modelSpec), "model binding");
        flock->configure({true, 42, 1.f, 250.f, 12});
        auto input = in;
        input.clock.seconds = .2;
        flock->advance(input);
        require(!flock->poses().empty(), "test flock");
        const auto phase = flock->poses().front().wing_phase;
        input.clock.seconds += .025;
        flock->advance(input);
        const float delta = flock->poses().front().wing_phase - phase;
        require(std::abs(std::remainder(delta - 6.2831853f * .3f, 6.2831853f)) < .001f,
                "12 Hz flap between ticks");
        input.clock.day_fraction = .0f;
        input.clock.jumped = true;
        input.clock.seconds = 100;
        flock->advance(input);
        input.clock.jumped = false;
        const auto& first = flock->poses().front();
        require(first.state == Fauna::BirdState::GroundFeed && std::abs(first.at.y) < .0001f,
                "feet on ground");
        Fauna::Threat threat;
        threat.at = first.at + Vec3(0.f, 0.f, 1.f);
        bool alert = false, ran = false, flew = false;
        for (int i = 1; i <= 15; ++i) {
            input.clock.seconds = 100 + i * .1;
            if (i == 1) input.threats = {&threat, 1};
            else input.threats = {};
            flock->advance(input);
            const auto& pose = flock->poses().front();
            alert |= pose.action == Fauna::BirdAction::Alert;
            ran |= pose.action == Fauna::BirdAction::Escape && pose.speed_mps > .3f;
            flew |= pose.state == Fauna::BirdState::Takeoff;
        }
        require(alert && ran && flew, "alert, escape hops, takeoff");
    }

    // 2. Gliding hawk pauses wing_phase; sparrow flaps.
    w->configure({true, 42, 1.0f, 250.0f, 64});
    in.clock.seconds = 0.0;
    w->advance(in);

    bool paused = false;
    for (int tick = 1; tick <= 80; ++tick) {
        const auto poses = w->poses();
        const std::vector<Fauna::BirdPose> before(poses.begin(), poses.end());
        in.clock.seconds = tick * .1;
        w->advance(in);
        for (size_t i = 0; i < before.size(); ++i) {
            const auto& p = w->poses()[i];
            if (p.species == 2 && p.state == Fauna::BirdState::Glide &&
                before[i].state == p.state && p.flap_power == 0.f) {
                require(p.wing_phase == before[i].wing_phase, "B1#2 glide pauses wing phase");
                require(p.wing_fold == 0.f, "B1#2 gliding wings open");
                paused = true;
            }
        }
    }
    require(paused, "observed a glide between bursts");

    // 3. Unique perches (no two birds share a perch).
    std::vector<Fauna::BirdPerch> perches;
    for (int i = 0; i < 6; ++i) {
        perches.push_back({{1, {i, 0}, static_cast<uint32_t>(i)}, Vec3(i * 4.0f, 8.0f, 0.0f), true});
    }
    in.perches = perches;
    in.clock.seconds = 0.0;
    in.clock.day_fraction = 0.05f; // night roost
    in.clock.jumped = true;
    w->advance(in);
    int perched_cnt = 0;
    for (const auto& p : w->poses()) {
        if (p.state == Fauna::BirdState::Perched) ++perched_cnt;
    }
    require(perched_cnt > 0 && perched_cnt <= 6, "B1#1 no two birds share one perch");

    // 3b. A day in a wood: apart, above the ground, resting and flying, following the viewer.
    {
        auto d = Fauna::makeBirdWorld();
        for (const char* f : {"/sparrow.json", "/crow.json", "/duck.json", "/hawk.json", "/owl.json"})
            require(d->setSpecies(readText(dir + f), err), err.c_str());
        d->configure({true, 7, 1.0f, 250.0f, 2000});
        std::vector<Fauna::BirdPerch> wood;
        for (int x = -30; x < 90; ++x)
            for (int z = -30; z < 30; ++z)
                wood.push_back({{1, {x, z}, 0}, Vec3(x * 7.0f, 52.0f, z * 7.0f), true});
        LiveWorld::FixedEnvironment hill;
        hill.values.ground_y = LiveWorld::Reading::of(40.0f);
        Fauna::BirdInput di;
        di.environment = &hill;
        di.perches = wood;
        di.clock.day_fraction = 0.5f;
        float closest = 1e9f, jump = 0.0f;
        bool perched = false, flew = false, fed = false, near = true, high = true;
        std::vector<Vec3> last;
        for (int f = 0; f < 120 * 60; ++f) {
            di.clock.seconds = f / 60.0;
            di.clock.jumped = f == 0;
            di.viewer.at = Vec3(f / 60.0f * 4.0f, 41.7f, 0.0f); // 480 m in two minutes
            d->advance(di);
            const auto poses = d->poses();
            for (size_t i = 0; i < poses.size(); ++i) {
                const auto& p = poses[i];
                perched |= p.state == Fauna::BirdState::Perched;
                flew |= p.state == Fauna::BirdState::FlockFlight;
                fed |= p.state == Fauna::BirdState::GroundFeed;
                high &= p.at.y >= 40.0f;
                near &= std::hypot(p.at.x - di.viewer.at.x, p.at.z) < 400.0f;
                if (last.size() == poses.size()) jump = std::max(jump, (p.at - last[i]).length());
                if (f % 60 != 0 || f < 600) continue;
                for (size_t j = 0; j < i; ++j)
                    if (poses[j].flock == p.flock && p.state == poses[j].state &&
                        p.state != Fauna::BirdState::Takeoff && p.state != Fauna::BirdState::Landing)
                        closest = std::min(closest, (p.at - poses[j].at).length());
            }
            last.resize(poses.size());
            for (size_t i = 0; i < poses.size(); ++i) last[i] = poses[i].at;
        }
        std::cout << "  INFO wood: closest pair " << closest << " m, longest frame move " << jump << " m\n";
        require(perched && flew && fed, "birds perch, fly and feed");
        require(high && near, "birds stay above ground and with the viewer");
        require(closest > 0.1f, "no two birds of a flock in one place");
        require(jump < 0.6f, "birds move smoothly between steps");
    }

    // 4. 2000 birds < 0.3 ms/step.
    w->configure({true, 99, 100.0f, 250.0f, 2000});
    in.perches = {};
    in.clock.day_fraction = 0.5f;
    in.clock.jumped = true;
    w->advance(in);
    double sum_ms = 0.0;
    for (int i = 1; i <= 50; ++i) {
        in.clock.seconds = i * 0.1;
        in.clock.jumped = false;
        const auto t0 = std::chrono::steady_clock::now();
        w->advance(in);
        const auto t1 = std::chrono::steady_clock::now();
        sum_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    const double avg_ms = sum_ms / 50.0;
    std::cout << "  INFO B1#4 birds=" << w->stats().total << " avg_ms=" << avg_ms << "\n";
    require(avg_ms < 0.3, "B1#4 2000 birds < 0.3 ms/step");

    // 5. B1c: settingsJson/applySettingsJson + saveState/loadState round-trip.
    std::string berr;
    require(w->applySettingsJson(R"({"enabled":true,"seed":123,"density":1.5,"max_birds":120})", berr),
            berr.c_str());
    const std::string sjson = w->settingsJson();
    require(sjson.find("\"seed\":123") != std::string::npos, "B1c settingsJson contains seed");
    require(!w->applySettingsJson(R"({"density":"bad"})", berr), "B1c invalid type rejected");
    require(!w->applySettingsJson(R"({"nope":1})", berr), "B1c unknown field rejected");
    in.clock.seconds = 0.0;
    in.clock.jumped = true;
    w->advance(in);
    const std::vector<uint8_t> bsnap = w->saveState();
    auto w2 = Fauna::makeBirdWorld();
    require(w2->setSpecies(readText(dir + "/sparrow.json"), err), err.c_str());
    require(w2->setSpecies(readText(dir + "/crow.json"), err), err.c_str());
    require(w2->setSpecies(readText(dir + "/hawk.json"), err), err.c_str());
    require(w2->loadState(bsnap), "B1c loadState valid snapshot");
    require(w2->poses().size() == w->poses().size(), "B1c pose count restored");
    require(w2->settings().seed == 123, "B1c seed restored");
    std::vector<uint8_t> bbad = bsnap;
    bbad.pop_back();
    require(!w2->loadState(bbad), "B1c truncated snapshot rejected");
    std::cout << "  PASS B1c settingsJson & saveState/loadState\n";

    // X1: saved birds are remapped by species ID when the catalog changes.
    {
        auto source = Fauna::makeBirdWorld();
        std::string xerr;
        require(source->setSpecies(readText(dir + "/sparrow.json"), xerr),
                "X1 bird sparrow");
        require(source->setSpecies(readText(dir + "/crow.json"), xerr), "X1 bird crow");
        require(source->setSpecies(readText(dir + "/hawk.json"), xerr), "X1 bird hawk");
        source->configure({true, 919, 2.0f, 250.0f, 180});
        Fauna::BirdInput xin = in;
        xin.clock.seconds = 0.0;
        xin.clock.day_fraction = 0.5f;
        xin.clock.jumped = true;
        source->advance(xin);
        const auto saved = source->saveState();
        const auto old_species = source->species();
        require(!source->poses().empty(), "X1 bird source populated");

        auto changed = Fauna::makeBirdWorld();
        require(changed->setSpecies(readText(dir + "/hawk.json"), xerr),
                "X1 bird reordered hawk");
        require(changed->setSpecies(readText(dir + "/sparrow.json"), xerr),
                "X1 bird reordered sparrow");
        require(changed->loadState(saved), "X1 smaller catalog");
        const auto reducedCount = changed->poses().size();
        require(reducedCount < source->poses().size(), "X1 deleted species had records");
        // crow is deleted; duck is newly added and must start empty.
        require(changed->setSpecies(readText(dir + "/duck.json"), xerr), "X1 bird added duck");
        require(changed->loadState(saved), "X1 bird reorder/add/delete restore");
        const auto new_species = changed->species();
        size_t kept = 0;
        for (const auto& old_pose : source->poses()) {
            const std::string& old_id = old_species[old_pose.species].id;
            if (old_id == "bird.crow") continue;
            ++kept;
            bool found = false;
            for (const auto& new_pose : changed->poses()) {
                if (new_pose.key != old_pose.key) continue;
                require(new_species[new_pose.species].id == old_id,
                        "X1 bird species ID follows record");
                require(std::bit_cast<uint32_t>(new_pose.at.x) == std::bit_cast<uint32_t>(old_pose.at.x) &&
                            std::bit_cast<uint32_t>(new_pose.at.y) == std::bit_cast<uint32_t>(old_pose.at.y) &&
                            std::bit_cast<uint32_t>(new_pose.at.z) == std::bit_cast<uint32_t>(old_pose.at.z),
                        "X1 bird position preserved by key");
                found = true;
                break;
            }
            require(found, "X1 bird retained record found by key");
        }
        require(changed->poses().size() == kept, "X1 bird deleted species dropped");
        require(kept > 0, "X1 surviving records exercised");
        require(changed->setSpecies(readText(dir + "/crow.json"), xerr), "X1 reintroduce removed species");
        require(changed->loadState(saved), "X1 larger catalog");
        require(changed->poses().size() == source->poses().size(), "X1 new species starts empty");
        auto truncated = saved;
        truncated.pop_back();
        require(!changed->loadState(truncated), "X1 truncation rejected");
        auto corrupt = saved;
        corrupt.push_back(0xa5);
        require(!changed->loadState(corrupt), "X1 bird trailing corruption rejected");
        std::cout << "  PASS X1 bird species-ID save migration\n";
    }

    std::cout << "PASS fauna_bird_test (" << g_checks << " checks)\n";
    return 0;
}
