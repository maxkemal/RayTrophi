#include <bit>
#include "Fauna/FishWorld.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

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
    require(f.is_open(), "open fish species");
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

} // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "RayTrophiStudio/assets/fauna/fish";
    auto w = Fauna::makeFishWorld();
    std::string err;
    require(w->setSpecies(readText(dir + "/trout.json"), err), err.c_str());
    require(w->setSpecies(readText(dir + "/carp.json"), err), err.c_str());
    require(w->setSpecies(readText(dir + "/minnow.json"), err), err.c_str());

    Fauna::WaterVolume vol;
    vol.center = Vec3(0.0f, 0.0f, 0.0f);
    vol.half_extent = Vec3(20.0f, 4.0f, 20.0f);
    vol.surface_y = 2.0f;
    vol.bed_y = -2.0f;
    vol.current_mps = Vec3(0.15f, 0.0f, 0.0f);

    // 1. Disabled = zero cost & zero fish.
    w->configure({false, 1, 1.0f, 2000});
    Fauna::FishInput in;
    in.volume = vol;
    in.clock.day_fraction = 0.5f;
    w->advance(in);
    require(w->poses().empty(), "F1 disabled zero fish");

    // 2. Stay strictly inside water volume & above bed.
    w->configure({true, 42, 1.0f, 200});
    in.clock.seconds = 0.0;
    in.clock.jumped = true;
    w->advance(in);
    for (int i = 1; i <= 60; ++i) {
        in.clock.seconds = i * 0.1;
        in.clock.jumped = false;
        w->advance(in);
        for (const auto& p : w->poses()) {
            require(p.at.y >= vol.bed_y + 0.14f && p.at.y <= vol.surface_y - 0.14f,
                    "F1 stays above bed and below surface");
            require(std::fabs(p.at.x) <= vol.half_extent.x + 1e-3f &&
                        std::fabs(p.at.z) <= vol.half_extent.z + 1e-3f,
                    "F1 stays inside water volume bounds");
        }
    }

    // 3. 30 vs 120 FPS determinism.
    auto w30 = Fauna::makeFishWorld();
    auto w120 = Fauna::makeFishWorld();
    require(w30->setSpecies(readText(dir + "/trout.json"), err), err.c_str());
    require(w120->setSpecies(readText(dir + "/trout.json"), err), err.c_str());
    w30->configure({true, 7, 1.0f, 100});
    w120->configure({true, 7, 1.0f, 100});
    Fauna::FishInput i30, i120;
    i30.volume = vol;
    i120.volume = vol;
    i30.clock.day_fraction = 0.5f;
    i120.clock.day_fraction = 0.5f;
    for (int f = 0; f <= 300; ++f) {
        i30.clock.seconds = f / 30.0;
        i30.clock.jumped = (f == 0);
        w30->advance(i30);
    }
    for (int f = 0; f <= 1200; ++f) {
        i120.clock.seconds = f / 120.0;
        i120.clock.jumped = (f == 0);
        w120->advance(i120);
    }
    require(w30->poses().size() == w120->poses().size(), "F1 30/120 count");
    for (size_t i = 0; i < w30->poses().size(); ++i) {
        require((w30->poses()[i].at - w120->poses()[i].at).length() < 1e-5f,
                "F1 30/120 deterministic position");
    }

    // 4. 2000 fish < 0.3 ms/step.
    w->configure({true, 99, 10.0f, 2000});
    in.clock.seconds = 0.0;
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
    std::cout << "  INFO F1 fish=" << w->stats().total << " avg_ms=" << avg_ms << "\n";
    require(avg_ms < 0.3, "F1 2000 fish < 0.3 ms/step");

    // 5. F2: Indented sloped-bed lake via WaterQuery + settingsJson/saveState/loadState.
    struct SlopedLake final : public Fauna::WaterQuery {
        Fauna::WaterSample sample(float x, float z) const override {
            const float r = std::sqrt(x * x + z * z);
            const float shore_r = 16.0f + 2.5f * std::sin(std::atan2(z, x) * 3.0f);
            Fauna::WaterSample ws;
            if (r < shore_r) {
                ws.in_water = true;
                ws.surface_y = 2.0f;
                ws.bed_y = -2.0f + 2.0f * (r / shore_r);
            }
            return ws;
        }
    } lake;

    std::string ferr;
    require(w->applySettingsJson(R"({"enabled":true,"seed":77,"density":10.0,"max_fish":2000})", ferr),
            ferr.c_str());
    require(w->settingsJson().find("\"seed\":77") != std::string::npos, "F2 settingsJson");
    require(!w->applySettingsJson(R"({"bad_field":1})", ferr), "F2 unknown field rejected");
    in.water = &lake;
    in.volume.center = Vec3(0.0f, 0.0f, 0.0f);
    in.volume.half_extent = Vec3(20.0f, 4.0f, 20.0f);
    in.clock.seconds = 0.0;
    in.clock.jumped = true;
    w->advance(in);
    double lake_ms = 0.0;
    for (int i = 1; i <= 60; ++i) {
        in.clock.seconds = i * 0.1;
        in.clock.jumped = false;
        const auto t0 = std::chrono::steady_clock::now();
        w->advance(in);
        const auto t1 = std::chrono::steady_clock::now();
        lake_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        for (const auto& p : w->poses()) {
            const auto ws = lake.sample(p.at.x, p.at.z);
            require(ws.in_water, "F2 fish never ashore");
            require(p.at.y >= ws.bed_y + 0.14f && p.at.y <= ws.surface_y - 0.14f,
                    "F2 fish never below bed or above surface");
        }
    }
    const double lake_avg = lake_ms / 60.0;
    std::cout << "  INFO F2 lake fish=" << w->stats().total << " avg_ms=" << lake_avg << "\n";
    require(lake_avg < 0.3, "F2 sloped lake < 0.3 ms/step");
    const auto fsnap = w->saveState();
    auto w_load = Fauna::makeFishWorld();
    require(w_load->setSpecies(readText(dir + "/trout.json"), err), err.c_str());
    require(w_load->setSpecies(readText(dir + "/carp.json"), err), err.c_str());
    require(w_load->setSpecies(readText(dir + "/minnow.json"), err), err.c_str());
    require(w_load->loadState(fsnap), "F2 loadState valid");
    require(w_load->poses().size() == w->poses().size(), "F2 pose count restored");
    const auto before = w_load->poses().front();
    auto adjusted = w_load->settings();
    adjusted.max_fish = 100;
    w_load->configure(adjusted);
    w_load->advance(in);
    require(w_load->poses().size() == 100 && w_load->poses().front().key == before.key &&
            (w_load->poses().front().at - before.at).length() < 1e-5f,
            "X8 changing the limit keeps existing fish");
    adjusted.density = 0;
    w_load->configure(adjusted);
    w_load->advance(in);
    require(w_load->poses().empty(), "X8 zero density is empty");
    // Schools: members stay together, and a moved volume leaves them where they are.
    {
        auto s = Fauna::makeFishWorld();
        require(s->setSpecies(readText(dir + "/trout.json"), err), err.c_str());
        s->configure({true, 5, 1.0f, 200});
        Fauna::FishInput si;
        si.clock.day_fraction = 0.5f;
        si.volume.half_extent = Vec3(96.0f, 4.0f, 96.0f);
        for (int i = 0; i <= 600; ++i) {
            si.clock.seconds = i * 0.1;
            si.clock.jumped = i == 0;
            s->advance(si);
        }
        float worst = 0.0f;
        for (const auto& a : s->poses()) {
            float nearest = 1e9f;
            for (const auto& b : s->poses())
                if (!(a.key == b.key) && a.school == b.school)
                    nearest = std::min(nearest, (a.at - b.at).length());
            worst = std::max(worst, nearest);
        }
        std::cout << "  INFO school worst neighbour " << worst << " m\n";
        require(worst < 4.0f, "a school stays together");
        const std::vector<Fauna::FishPose> old(s->poses().begin(), s->poses().end());
        si.volume.center.x = 48.0f;
        si.viewer = Vec3(48.0f, 0.0f, 0.0f);
        si.relocate = true;
        s->advance(si);
        size_t stayed = 0, inView = 0, count = s->poses().size();
        for (const auto& a : old) {
            if (a.at.x < -40.0f) continue;
            ++inView;
            for (const auto& b : s->poses())
                if (a.key == b.key && (a.at - b.at).length() < 0.01f) ++stayed;
        }
        require(inView > 0 && stayed == inView, "moving on keeps the schools in water");
        require(count == old.size(), "moving on keeps the number");
        // A pond does not hold the fish of a lake.
        si.relocate = false;
        si.clock.jumped = true;
        si.volume.half_extent = Vec3(4.0f, 2.0f, 4.0f);
        s->advance(si);
        require(s->poses().size() <= 10, "a pond holds few fish");
    }
    auto fbad = fsnap;
    fbad.pop_back();
    require(!w_load->loadState(fbad), "F2 truncated snapshot rejected");
    std::cout << "  PASS F2 sloped lake, WaterQuery, settingsJson & saveState/loadState\n";

    // X1: saved fish are remapped by species ID when the catalog changes.
    {
        auto source = Fauna::makeFishWorld();
        std::string xerr;
        require(source->setSpecies(readText(dir + "/trout.json"), xerr), "X1 fish trout");
        require(source->setSpecies(readText(dir + "/carp.json"), xerr), "X1 fish carp");
        require(source->setSpecies(readText(dir + "/minnow.json"), xerr), "X1 fish minnow");
        source->configure({true, 929, 0.2f, 180});
        Fauna::FishInput xin;
        xin.volume = vol;
        xin.clock.day_fraction = 0.5f;
        xin.clock.seconds = 0.0;
        xin.clock.jumped = true;
        source->advance(xin);
        const auto saved = source->saveState();
        const auto old_species = source->species();
        require(!source->poses().empty(), "X1 fish source populated");

        auto changed = Fauna::makeFishWorld();
        require(changed->setSpecies(readText(dir + "/minnow.json"), xerr),
                "X1 fish reordered minnow");
        require(changed->setSpecies(readText(dir + "/trout.json"), xerr),
                "X1 fish reordered trout");
        require(changed->loadState(saved), "X1 smaller catalog");
        const auto reducedCount = changed->poses().size();
        require(reducedCount < source->poses().size(), "X1 deleted species had records");
        // carp is deleted; a renamed copy represents a newly added species slot.
        std::string perch_json = readText(dir + "/carp.json");
        const size_t carp_id = perch_json.find("fish.carp");
        require(carp_id != std::string::npos, "X1 fish source ID found");
        // The recipe carries the species id too, and must match it.
        for (size_t at = carp_id; at != std::string::npos; at = perch_json.find("fish.carp", at)) {
            perch_json.replace(at, 9, "fish.perch");
        }
        require(changed->setSpecies(perch_json, xerr), "X1 fish added perch");
        require(changed->loadState(saved), "X1 fish reorder/add/delete restore");
        const auto new_species = changed->species();
        size_t kept = 0;
        for (const auto& old_pose : source->poses()) {
            const std::string& old_id = old_species[old_pose.species].id;
            if (old_id == "fish.carp") continue;
            ++kept;
            bool found = false;
            for (const auto& new_pose : changed->poses()) {
                if (new_pose.key != old_pose.key) continue;
                require(new_species[new_pose.species].id == old_id,
                        "X1 fish species ID follows record");
                require(std::bit_cast<uint32_t>(new_pose.at.x) == std::bit_cast<uint32_t>(old_pose.at.x) &&
                            std::bit_cast<uint32_t>(new_pose.at.y) == std::bit_cast<uint32_t>(old_pose.at.y) &&
                            std::bit_cast<uint32_t>(new_pose.at.z) == std::bit_cast<uint32_t>(old_pose.at.z),
                        "X1 fish position preserved by key");
                found = true;
                break;
            }
            require(found, "X1 fish retained record found by key");
        }
        require(changed->poses().size() == kept, "X1 fish deleted species dropped");
        require(kept > 0, "X1 surviving records exercised");
        require(changed->setSpecies(readText(dir + "/carp.json"), xerr), "X1 reintroduce removed species");
        require(changed->loadState(saved), "X1 larger catalog");
        require(changed->poses().size() == source->poses().size(), "X1 new species starts empty");
        auto truncated = saved;
        truncated.pop_back();
        require(!changed->loadState(truncated), "X1 truncation rejected");
        auto corrupt = saved;
        corrupt.push_back(0xa5);
        require(!changed->loadState(corrupt), "X1 fish trailing corruption rejected");
        std::cout << "  PASS X1 fish species-ID save migration\n";
    }

    std::cout << "PASS fauna_fish_test (" << g_checks << " checks)\n";
    return 0;
}
