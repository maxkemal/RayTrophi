#include "Fauna/InsectWorld.h"
#include "LiveWorld/Environment.h"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string readText(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "FAIL: cannot open " << path << "\n";
        std::exit(1);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

} // namespace

// Usage: fauna_trace_dump.exe <assets_dir> <species_file> <seed> <duration_s>
// Emits deterministic JSON trace to stdout for scripts/dev/fauna_trace_svg.py.
int main(int argc, char** argv) {
    const std::string assets_dir = argc > 1 ? argv[1] : "RayTrophiStudio/assets/fauna/insects";
    const std::string species_name = argc > 2 ? argv[2] : "butterfly.json";
    const uint64_t seed = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 42ull;
    const double duration_s = argc > 4 ? std::strtod(argv[4], nullptr) : 15.0;

    auto world = Fauna::makeInsectWorld();
    std::string err;
    if (!world->setSpecies(readText(assets_dir + "/" + species_name), err)) {
        std::cerr << "FAIL: setSpecies: " << err << "\n";
        return 1;
    }
    world->configure({true, seed, 0.8f});

    LiveWorld::FixedEnvironment env;
    env.values.temperature_k = LiveWorld::Reading::of(295.15f);
    env.values.rain_mm_per_h = LiveWorld::Reading::of(0.0f);
    env.values.wind_mps = LiveWorld::Reading::of(0.8f);
    env.values.wind = Vec3(0.6f, 0.0f, 0.5f);
    env.values.ground_y = LiveWorld::Reading::of(0.0f);
    env.values.water_distance_m = LiveWorld::Reading::of(2.0f);

    std::vector<Fauna::Attractor> attractors;
    for (int i = 0; i < 12; ++i) {
        const float x = static_cast<float>((i % 4) * 9 - 13);
        const float z = static_cast<float>((i / 4) * 9 - 9);
        Fauna::Attractor a;
        a.key = {LiveWorld::sourceId("trace.flower"), LiveWorld::cellAt(x, z),
                 static_cast<uint32_t>(i)};
        a.at = Vec3(x, 0.25f, z);
        a.kind = Fauna::AttractorKind::Flower;
        a.capacity = 2;
        a.active = true;
        attractors.push_back(a);
    }

    const Fauna::Threat threat{Vec3(4.0f, 0.0f, 2.0f), Vec3(0.0f, 0.0f, 0.0f), 1.5f};

    Fauna::InsectInput input;
    input.environment = &env;
    input.viewer = {Vec3(0.0f, 0.0f, 0.0f), 25.0f, 40};
    input.clock.day_fraction = (species_name.find("firefly") != std::string::npos) ? 0.0f : 0.5f;
    input.clock.year_fraction = 0.5f;
    input.attractors = attractors;
    input.known_attractors = Fauna::kindBit(Fauna::AttractorKind::Flower);
    input.attractor_revision = 1;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "{\"meta\":{\"species\":\"" << species_name << "\",\"seed\":" << seed
              << ",\"duration\":" << duration_s << ",\"ring_m\":25.0}}\n";
    for (const Fauna::Attractor& a : attractors) {
        std::cout << "{\"attractor\":[" << a.at.x << "," << a.at.z << "]}\n";
    }
    std::cout << "{\"threat\":[" << threat.at.x << "," << threat.at.z << "," << threat.radius
              << "]}\n";

    const int steps = static_cast<int>(duration_s * 10.0);
    for (int i = 0; i <= steps; ++i) {
        input.clock.seconds = i * 0.1;
        if (i >= steps / 2 && i <= steps / 2 + 20) {
            input.threats = std::span<const Fauna::Threat>(&threat, 1);
        } else {
            input.threats = {};
        }
        world->advance(input);
        for (const Fauna::Pose& p : world->poses()) {
            const uint64_t id = LiveWorld::hashKey(p.key);
            std::cout << "{\"p\":[" << id << "," << i << "," << p.at.x << "," << p.at.z << "]}\n";
        }
        for (const Fauna::Event& ev : world->events()) {
            const char* kind = ev.kind == Fauna::EventKind::Landed     ? "landed"
                               : ev.kind == Fauna::EventKind::TookOff  ? "took_off"
                               : ev.kind == Fauna::EventKind::Startled ? "startled"
                                                                       : "hid";
            std::cout << "{\"ev\":[\"" << kind << "\"," << ev.at.x << "," << ev.at.z << "]}\n";
        }
    }
    return 0;
}
