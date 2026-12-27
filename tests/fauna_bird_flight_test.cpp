#include "Fauna/BirdWorld.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int checks = 0;

void require(bool value, const std::string& message) {
    ++checks;
    if (!value) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

std::string readText(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    require(stream.is_open(), "open " + path);
    std::ostringstream text;
    text << stream.rdbuf();
    return text.str();
}

std::string enableInMemory(std::string json) {
    const std::string disabled = "\"enabled\": false";
    const std::string enabled = "\"enabled\": true";
    const size_t at = json.find(disabled);
    if (at != std::string::npos) json.replace(at, disabled.size(), enabled);
    return json;
}

struct ObstacleField {
    Vec3 low{-7.0f, 0.0f, -7.0f};
    Vec3 high{7.0f, 28.0f, 7.0f};
};

bool inside(const Vec3& at, const ObstacleField& field) {
    return at.x > field.low.x && at.x < field.high.x && at.y > field.low.y &&
           at.y < field.high.y && at.z > field.low.z && at.z < field.high.z;
}

struct SunnyGround final : LiveWorld::Environment {
    LiveWorld::EnvironmentSample sample(const Vec3&, const LiveWorld::ClockSample&,
                                        uint32_t) const override {
        LiveWorld::EnvironmentSample result;
        result.ground_y = LiveWorld::Reading::of(0.0f);
        result.daylight = LiveWorld::Reading::of(1.0f);
        result.wind_mps = LiveWorld::Reading::of(0.0f);
        result.wind = Vec3(0.0f);
        result.slope_deg = LiveWorld::Reading::of(0.0f);
        return result;
    }
};

void loadBirds(Fauna::BirdWorld& world, const std::string& directory) {
    std::string error;
    require(world.setSpecies(enableInMemory(readText(directory + "/crow.json")), error), error);
    require(world.setSpecies(enableInMemory(readText(directory + "/hawk.json")), error), error);
    world.configure({true, 271828u, 1.0f, 250.0f, 64u});
}

int strikes = 0;

void checkDive(const std::string& directory, const SunnyGround& ground) {
    using namespace Fauna;
    auto world = makeBirdWorld();
    std::string error;
    require(world->setSpecies(enableInMemory(readText(directory + "/hawk.json")), error), error);
    world->configure({true, 42, 1.f, 250.f, 1});
    BirdInput input;
    input.environment = &ground;
    world->advance(input);
    const Vec3 start = world->poses().front().at;
    BirdPrey prey{{123, {1, 2}, 3}, Vec3(start.x, .2f, start.z)};
    input.prey = std::span<const BirdPrey>(&prey, 1);
    input.strike = [](const BirdPrey&, double) { ++strikes; };
    bool folded = false, extended = false;
    for (int tick = 1; tick <= 110; ++tick) {
        input.clock.seconds = tick * .1;
        world->advance(input);
        const auto& pose = world->poses().front();
        folded |= pose.action == BirdAction::Dive && pose.wing_fold >= .5f;
        extended |= pose.action == BirdAction::Strike && pose.legs_down > .4f;
        if (strikes == 1 && tick % 10 == 0) {
            const auto saved = world->saveState();
            require(world->loadState(saved), "restore attack cooldown");
        }
    }
    require(folded && extended && strikes == 1, "one contact per dive and no replay after load");
}

bool samePose(const Fauna::BirdPose& a, const Fauna::BirdPose& b) {
    return a.key == b.key && a.flock == b.flock && a.at.x == b.at.x && a.at.y == b.at.y &&
           a.at.z == b.at.z && a.yaw == b.yaw && a.pitch == b.pitch && a.roll == b.roll &&
           a.wing_phase == b.wing_phase && a.flap_power == b.flap_power &&
           a.wing_fold == b.wing_fold && a.tail_fan == b.tail_fan &&
           a.legs_down == b.legs_down && a.head_yaw == b.head_yaw &&
           a.head_pitch == b.head_pitch && a.speed_mps == b.speed_mps &&
           a.species == b.species && a.state == b.state && a.action == b.action;
}

} // namespace

int main(int argc, char** argv) {
    using namespace Fauna;
    const std::string directory = argc > 1 ? argv[1] : "RayTrophiStudio/assets/fauna/birds";
    SunnyGround ground;
    checkDive(directory, ground);
    ObstacleField obstacle;
    std::vector<BirdPerch> perches;
    BirdPerch crowPerch;
    crowPerch.key = {{0xC001u}, {70, 0}, 1};
    crowPerch.at = Vec3(-42.0f, 0.35f, 22.0f);
    crowPerch.radius_m = 0.22f;
    crowPerch.thickness_m = 0.08f;
    crowPerch.branch = true;
    crowPerch.base_y = 0.0f;
    perches.push_back(crowPerch);
    ++crowPerch.key.candidate;
    perches.push_back(crowPerch); // two sources at one physical support
    BirdPerch hawkPerch;
    hawkPerch.key = {{0xC002u}, {-70, 0}, 1};
    hawkPerch.at = Vec3(44.0f, 0.40f, -24.0f);
    hawkPerch.radius_m = 0.28f;
    hawkPerch.thickness_m = 0.10f;
    hawkPerch.branch = true;
    hawkPerch.base_y = 0.0f;
    perches.push_back(hawkPerch);

    BirdPerch building;
    building.key = {1234, {0, 0}, 1};
    building.at = Vec3(0.f, obstacle.high.y, 0.f);
    building.branch = false;
    building.radius_m = 10.f;
    building.base_y = 0.f;
    perches.push_back(building);

    BirdInput input;
    input.environment = &ground;
    input.perches = perches;
    input.perch_revision = 1;
    input.viewer.at = Vec3(0.0f, 1.7f, 0.0f);
    input.clock.day_fraction = 0.5f;
    input.clock.jumped = true;

    auto first = makeBirdWorld();
    auto second = makeBirdWorld();
    loadBirds(*first, directory);
    loadBirds(*second, directory);


    std::vector<BirdPose> previous;
    float crowGlideHorizontal = 0.0f;
    float crowGlideDrop = 0.0f;
    float hawkGlideHorizontal = 0.0f;
    float hawkGlideDrop = 0.0f;
    float hawkThermalGain = 0.0f;
    bool sawCrowGlide = false;
    bool sawHawkGlide = false;
    bool sawThermal = false;
    float largestStep = 0.0f;
    float largestVerticalStep = 0.0f;
    bool groundedWasStopped = false;
    float contact = 0.f, feet = 0.f, bankDelta = 0.f, speedDelta = 0.f;
    int landings = 0;
    bool escaped = false, mobbed = false;
    for (int frame = 0; frame <= 6000; ++frame) {
        input.clock.seconds = static_cast<double>(frame) * 0.1;
        input.clock.jumped = frame == 0;
        first->advance(input);
        second->advance(input);
        if (frame == 3000) {
            auto bytes = second->saveState();
            auto old = bytes;
            old[4] = 3;
            require(!second->loadState(old), "reject pre-flight snapshot");
            require(second->loadState(bytes), "load flock");
            previous.assign(first->poses().begin(), first->poses().end());
            continue;
        }
        const auto a = first->poses();
        const auto b = second->poses();
        require(a.size() == b.size() && !a.empty(), "deterministic bird population");
        for (size_t i = 0; i < a.size(); ++i) {
            const BirdPose& pose = a[i];
            require(samePose(pose, b[i]), "same seed gives bit-identical pose");
            require(!inside(pose.at, obstacle), "bird entered obstacle field");
            if (!previous.empty()) {
                const auto& prev = previous[i];
                escaped |= pose.action == BirdAction::Escape;
                mobbed |= pose.action == BirdAction::Mob;
                bankDelta = std::max(bankDelta, std::abs(pose.roll - prev.roll));
                speedDelta = std::max(speedDelta, std::abs(pose.speed_mps - prev.speed_mps));
                if (prev.state == BirdState::Landing && (pose.state == BirdState::Perched ||
                    pose.state == BirdState::GroundFeed)) {
                    ++landings;
                    contact = std::max(contact, pose.speed_mps);
                    float error = std::abs(pose.at.y);
                    if (pose.state == BirdState::Perched) {
                        error = 1e9f;
                        for (const auto& perch : perches) {
                            error = std::min(error, (pose.at - perch.at).length());
                        }
                    }
                    feet = std::max(feet, error);
                }
                if (pose.state == BirdState::Perched) {
                    for (size_t j = 0; j < i; ++j) {
                        require(a[j].state != BirdState::Perched ||
                                (a[j].at - pose.at).length() > .02f, "exclusive perch");
                    }
                }
                const Vec3 delta = pose.at - previous[i].at;
                largestStep = std::max(largestStep, delta.length());
                largestVerticalStep = std::max(largestVerticalStep, std::abs(delta.y));
                const float horizontal = std::hypot(delta.x, delta.z);
                const float drop = std::max(0.0f, -delta.y);
                const bool glide = pose.state == BirdState::Glide && pose.action == BirdAction::Default &&
                                   previous[i].state == BirdState::Glide && pose.flap_power < 0.25f &&
                                   pose.wing_fold < 0.25f && pose.speed_mps > 1.0f;
                if (pose.species == 0 && glide) {
                    sawCrowGlide = true;
                    crowGlideHorizontal += horizontal;
                    crowGlideDrop += drop;
                }
                if (pose.species == 1 && glide) {
                    sawHawkGlide = true;
                    hawkGlideHorizontal += horizontal;
                    hawkGlideDrop += drop;
                }
                if (pose.species == 1 && pose.action == BirdAction::Thermal) {
                    sawThermal = true;
                    hawkThermalGain += delta.y;
                }
            }
            if ((pose.state == BirdState::Perched || pose.state == BirdState::GroundFeed) &&
                pose.speed_mps < 0.01f) {
                groundedWasStopped = true;
                require(std::abs(pose.at.y - ground.sample(pose.at, input.clock,
                                                           LiveWorld::kGround).ground_y.value) <
                            0.02f || pose.at.y > 0.2f,
                        "landed feet stay on ground or perch");
            }
        }
        previous.assign(a.begin(), a.end());
    }

    std::cout << "max_step=" << largestStep << " vertical=" << largestVerticalStep
              << " ratios=" << crowGlideHorizontal / crowGlideDrop << ","
              << hawkGlideHorizontal / hawkGlideDrop << "\n";
    std::cout << "landings=" << landings << " contact=" << contact << " feet=" << feet
              << " bank_delta=" << bankDelta << " speed_delta=" << speedDelta
              << " escape=" << escaped << " mob=" << mobbed << "\n";
    require(landings && contact < 1.f && feet < .02f, "landing speed and foot placement");
    require(bankDelta <= .23f && speedDelta < 10.f, "bank and speed continuity");
    require(escaped && mobbed, "flock alarm and limited harassment");
    require(sawCrowGlide && sawHawkGlide, "crow and hawk both glide");
    require(crowGlideDrop > 0.05f && hawkGlideDrop > 0.05f, "glide has measurable descent");
    require(crowGlideHorizontal / crowGlideDrop > 6.0f &&
                crowGlideHorizontal / crowGlideDrop < 10.0f,
            "crow glide ratio is near 8");
    require(hawkGlideHorizontal / hawkGlideDrop > 9.0f &&
                hawkGlideHorizontal / hawkGlideDrop < 15.0f,
            "hawk glide ratio is near 12");
    require(sawThermal && hawkThermalGain > 0.1f, "sunny thermal climbs hawk");
    require(groundedWasStopped, "landing reaches near-zero speed");
    require(largestStep < 2.0f && largestVerticalStep < 0.8f, "flight and landing are continuous");

    std::cout << "PASS fauna_bird_flight_test (" << checks << " checks)"
              << " crow_ratio=" << crowGlideHorizontal / crowGlideDrop
              << " hawk_ratio=" << hawkGlideHorizontal / hawkGlideDrop
              << " thermal_gain=" << hawkThermalGain << " max_step=" << largestStep << "\n";
    return 0;
}
