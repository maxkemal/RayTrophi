#include "Fauna/AnimalWorld.h"
#include "LiveWorld/Environment.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

using namespace Fauna;

namespace {
void check(bool ok, const char* name) {
    std::cout << (ok ? "PASS " : "FAIL ") << name << '\n';
    if (!ok) std::exit(1);
}

std::string readFile(const char* path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

AnimalInput inputAt(double seconds, bool jumped = false) {
    AnimalInput in;
    in.clock.seconds = seconds;
    in.clock.day_fraction = static_cast<float>(std::fmod(seconds / 86400.0, 1.0));
    in.clock.year_fraction = static_cast<float>(std::fmod(seconds / (365.0 * 86400.0), 1.0));
    in.clock.jumped = jumped;
    in.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
    return in;
}
} // namespace

int main() {
    auto world = makeAnimalWorld();
    std::string error;
    check(world->setSpecies(readFile("assets/fauna/animals/red_deer.json"), error),
          "animal species red deer");
    check(world->setSpecies(readFile("assets/fauna/animals/fox.json"), error),
          "animal species fox");

    AnimalSettings settings;
    settings.enabled = true;
    settings.seed = 42;
    settings.density = 1.0f;
    settings.full_m = 2000.0f;
    settings.light_m = 2000.0f;
    settings.max_full = 32;
    settings.max_light = 64;
    settings.region_centre = Vec3(0.0f, 0.0f, 0.0f);
    settings.region_m = 1000.0f;
    world->configure(settings);

    world->advance(inputAt(0.0, true));
    const auto initial = world->poses();
    check(!initial.empty(), "initial full animal poses");

    bool walked = false;
    bool grazed = false;
    for (int hour = 0; hour < 24; ++hour) {
        world->advance(inputAt(hour * 3600.0, true));
        for (int tick = 1; tick <= 50; ++tick)
            world->advance(inputAt(hour * 3600.0 + tick * 0.1));
        const auto poses = world->poses();
        check(!poses.empty(), "representative day has poses");
        for (const auto& pose : poses) {
            walked |= pose.act == AnimalAct::Walk || pose.act == AnimalAct::Trot;
            grazed |= pose.act == AnimalAct::Graze;
            check(std::isfinite(pose.at.x) && std::isfinite(pose.at.y) &&
                      std::isfinite(pose.at.z),
                  "day pose finite");
        }

    }
    check(world->stats().rebuilds >= 8, "representative day rebuilds");

    check(walked && grazed, "calm day has both walking and grazing");
    world->advance(inputAt(13.8 * 3600.0, true));
    world->advance(inputAt(13.8 * 3600.0 + 0.1));
    check(world->stats().steps > 0, "fast steps nonzero");
    const auto pose_span = world->poses();
    const std::vector<AnimalPose> before_poses(pose_span.begin(), pose_span.end());
    const auto before = before_poses.front().at;

    for (int i = 2; i <= 51; ++i)
        world->advance(inputAt(13.8 * 3600.0 + i * 0.1));
    float moved = 0.0f;
    for (const auto& after : world->poses()) {
        for (const auto& prior : before_poses) {
            if (after.key == prior.key) {
                moved = (std::max)(moved, (after.at - prior.at).length());
                break;
            }
        }
    }
    check(moved > 1e-3f, "five second calm movement at 13.8");
    check(world->stats().steps > 0, "five second steps remain nonzero");

    std::vector<LiveWorld::EntityKey> nearby;
    world->around(before, 1000.0f, nearby);
    check(!nearby.empty() && nearby.size() <= 32, "around returns bounded population");

    LiveWorld::FixedEnvironment steep;
    steep.values.ground_y = LiveWorld::Reading::of(0.0f);
    steep.values.slope_deg = LiveWorld::Reading::of(80.0f);
    AnimalInput slope = inputAt(13.8 * 3600.0 + 5.2);
    slope.environment = &steep;
    world->advance(slope);
    check(world->stats().steps > 0, "steep ground still advances safely");
}
