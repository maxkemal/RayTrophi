#include "Fauna/BirdWorld.h"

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

void require(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

std::string readText(const char* path) {
    std::ifstream in(path);
    require(in.is_open(), std::string("open ") + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

} // namespace

int main(int argc, char** argv) {
    using namespace Fauna;
    std::string dumpPath;
    std::string comparePath;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--dump") dumpPath = argv[++i];
        else if (std::string(argv[i]) == "--compare") comparePath = argv[++i];
    }

    auto world = makeBirdWorld();
    std::string err;
    for (const char* f : {"RayTrophiStudio/assets/fauna/birds/sparrow.json",
                          "RayTrophiStudio/assets/fauna/birds/crow.json",
                          "RayTrophiStudio/assets/fauna/birds/hawk.json",
                          "RayTrophiStudio/assets/fauna/birds/owl.json",
                          "RayTrophiStudio/assets/fauna/birds/duck.json"}) {
        auto recipe = readText(f);
        const auto disabled = recipe.find(R"("enabled": false)");
        if (disabled != std::string::npos) {
            recipe.replace(disabled, 16, R"("enabled": true)");
        }
        require(world->setSpecies(recipe, err), std::string(f) + ": " + err);
    }
    require(world->applySettingsJson(R"({"enabled":true,"density":6.0,"max_birds":300,"active_radius_m":240})", err),
            "cfg: " + err);

    // 50,000 perches spread over 1000m x 1000m (Valley scale).
    std::vector<BirdPerch> perches;
    perches.reserve(50000);
    for (int i = 0; i < 50000; ++i) {
        const float x = -500.0f + float((i * 73) % 1000) + 0.37f;
        const float z = -500.0f + float((i * 197) % 1000) + 0.19f;
        const float y = 8.0f + float(i % 12);
        BirdPerch p;
        p.key = LiveWorld::EntityKey{1u, i + 1};
        p.at = Vec3(x, y, z);
        p.active = true;
        perches.push_back(p);
    }

    LiveWorld::FixedEnvironment env;
    env.values.ground_y = LiveWorld::Reading::of(0.0f);
    BirdInput in;
    in.environment = &env;
    in.perches = perches;
    in.viewer.at = Vec3(0.0f, 2.0f, 0.0f);
    in.clock.day_fraction = 0.5;
    in.clock.seconds = 0.0;
    in.clock.jumped = true;
    world->advance(in); // warm-up + grid build
    in.clock.jumped = false;

    require(world->poses().size() == 300, "expected 300 birds, got " + std::to_string(world->poses().size()));

    std::vector<BirdPose> snapshots;
    constexpr int kSteps = 600;
    const auto t0 = std::chrono::steady_clock::now();
    for (int s = 1; s <= kSteps; ++s) {
        in.clock.seconds = double(s) * 0.1; // 10 Hz canonical bird step (60 s total -> repeated pickHome/land)
        world->advance(in);
        if (s == 1 || s == 150 || s == 300 || s == 600) {
            const auto poses = world->poses();
            snapshots.insert(snapshots.end(), poses.begin(), poses.end());
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avgMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(kSteps);

    std::cout << "Kalan 7 BirdWorldImpl: 50000 perches, " << world->poses().size()
              << " birds, avg=" << avgMs << " ms/step\n";
    if (dumpPath.empty()) {
        require(avgMs < 0.30, "expected < 0.30 ms/step, got " + std::to_string(avgMs));
    }

    if (!dumpPath.empty()) {
        std::ofstream out(dumpPath, std::ios::binary);
        require(out.is_open(), "open dump " + dumpPath);
        out.write(reinterpret_cast<const char*>(snapshots.data()),
                  static_cast<std::streamsize>(snapshots.size() * sizeof(BirdPose)));
    }
    if (!comparePath.empty()) {
        std::ifstream ref(comparePath, std::ios::binary);
        require(ref.is_open(), "open compare " + comparePath);
        std::vector<BirdPose> expected(snapshots.size());
        ref.read(reinterpret_cast<char*>(expected.data()),
                 static_cast<std::streamsize>(expected.size() * sizeof(BirdPose)));
        require(ref.gcount() == static_cast<std::streamsize>(expected.size() * sizeof(BirdPose)),
                "compare snapshot size");
        for (size_t i = 0; i < snapshots.size(); ++i) {
            const auto& a = snapshots[i];
            const auto& b = expected[i];
            require(a.key == b.key && a.flock == b.flock && a.species == b.species &&
                        a.state == b.state && a.action == b.action &&
                        a.at.x == b.at.x && a.at.y == b.at.y && a.at.z == b.at.z &&
                        a.yaw == b.yaw && a.pitch == b.pitch && a.roll == b.roll &&
                        a.wing_phase == b.wing_phase && a.wing_fold == b.wing_fold &&
                        a.flap_power == b.flap_power && a.tail_fan == b.tail_fan &&
                        a.legs_down == b.legs_down && a.head_pitch == b.head_pitch &&
                        a.head_yaw == b.head_yaw &&
                        a.speed_mps == b.speed_mps,
                    "bit-identical bird pose mismatch at idx " + std::to_string(i));
        }
        std::cout << "BIT-IDENTICAL PASS: " << snapshots.size() << " poses matched linear scan\n";
    }

    std::cout << "PASS fauna_bird_perf_test (" << g_checks << " checks)\n";
    return 0;
}
