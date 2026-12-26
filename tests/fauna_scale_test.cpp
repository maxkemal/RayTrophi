#include "Fauna/AnimalWorld.h"
#include "LiveWorld/Environment.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <stdexcept>
#include "json.hpp"

namespace {
std::string readText(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("could not open " + path);
    }
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

LiveWorld::FixedEnvironment testEnvironment() {
    LiveWorld::FixedEnvironment environment;
    environment.values.ground_y = LiveWorld::Reading::of(0.0f);
    environment.values.temperature_k = LiveWorld::Reading::of(292.15f);
    environment.values.rain_mm_per_h = LiveWorld::Reading::of(0.0f);
    environment.values.wind_mps = LiveWorld::Reading::of(0.0f);
    return environment;
}

struct Result {
    uint32_t requested = 0;
    uint32_t records = 0;
    double advance_ms = 0.0;
    size_t memory_bytes = 0;
    float max_step_m = 0.0f;
};

Result measure(const std::string& wolf, uint32_t requested) {
    auto world = Fauna::makeAnimalWorld();
    std::string error;
    auto definition = nlohmann::json::parse(wolf);
    definition["density_per_km2"] = float(requested) / 4.f;
    if (!world->setSpecies(definition.dump(), error)) {
        throw std::runtime_error("wolf: " + error);
    }

    Fauna::AnimalSettings settings;
    settings.seed = 0xF7A11u;
    settings.density = 1.f;
    settings.region_m = 1000.0f;
    settings.light_m = 2000.0f;
    settings.full_m = 2000.0f;
    settings.max_light = 5000;
    settings.max_full = 5000;
    world->configure(settings);

    const auto environment = testEnvironment();
    Fauna::AnimalInput input;
    input.environment = &environment;
    input.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
    input.clock.seconds = 0.0;
    input.clock.day_fraction = 0.5f;
    world->advance(input);

    Result result;
    result.requested = requested;
    result.records = world->stats().records;
    constexpr int warmup = 10;
    constexpr int steps = 100;
    auto ordered = [&]() {
        auto poses = world->poses();
        std::vector<Fauna::AnimalPose> rows(poses.begin(), poses.end());
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
            return a.key.candidate < b.key.candidate;
        });
        return rows;
    };
    auto before = ordered();
    if (before.size() != requested) {
        throw std::runtime_error("not all animals are active");
    }
    for (int i = 1; i <= warmup + steps; ++i) {
        input.clock.seconds = double(i) / 10;
        const auto start = std::chrono::steady_clock::now();
        world->advance(input);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (i > warmup) {
            result.advance_ms += std::chrono::duration<double, std::milli>(elapsed).count();
        }
        auto after = ordered();
        if (after.size() != requested || world->stats().steps != 1) {
            throw std::runtime_error("population or fixed step changed");
        }
        for (size_t j = 0; j < after.size(); ++j) {
            const float distance = (after[j].at - before[j].at).length();
            if (!(after[j].key == before[j].key) || !std::isfinite(distance)) {
                throw std::runtime_error("invalid identity or displacement");
            }
            result.max_step_m = std::max(result.max_step_m, distance);
        }
        result.memory_bytes = std::max(result.memory_bytes, world->memoryBytes());
        before.swap(after);
    }
    result.advance_ms /= steps;
    return result;
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string root = argc > 1 ? argv[1] : "RayTrophiStudio/assets/fauna/animals";
        const std::string wolf = readText(root + "/wolf.json");
        for (const uint32_t requested : {10u, 100u, 1000u}) {
            const Result result = measure(wolf, requested);
            if (result.records != requested) {
                throw std::runtime_error("record count mismatch at " + std::to_string(requested));
            }
            std::cout << "PASS scale=" << requested
                      << " records=" << result.records
                      << " advance_ms=" << result.advance_ms
                      << " memory_bytes=" << result.memory_bytes
                      << " max_step_m=" << result.max_step_m << "\n";
        }
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "FAIL fauna_scale_test: " << exception.what() << "\n";
        return 1;
    }
}
