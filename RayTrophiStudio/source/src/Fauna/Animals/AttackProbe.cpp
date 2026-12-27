#include "Fauna/Animals/AttackProbe.h"
#include "AnimalWorldImpl.h"
#include <algorithm>
#include <chrono>

namespace Fauna::Animals {
namespace {
struct Target {
    float hp = 100.f;
    unsigned bites = 0;
};
thread_local Target target;

float combat(bool player, float hp, float damage) {
    if (!player) {
        return std::max(0.f, hp - damage);
    }
    if (damage > 0.f) {
        ++target.bites;
        target.hp = std::max(0.f, target.hp - damage);
    }
    return target.hp;
}
}

nlohmann::json AttackProbe::run() {
    auto simulate = [](unsigned count, bool escape, float hp, int steps, bool animal = false) {
        AnimalWorldImpl world;
        AnimalSettings settings;
        settings.attack_player = true;
        world.configure(settings);
        auto& sp = world.species_.emplace_back();
        sp.id = "probe";
        sp.targets = {"prey"};
        sp.predator = sp.attack_player = true;
        sp.reach_m = 1.f;
        sp.detect_m = 10.f;
        sp.damage = 25.f;
        sp.cooldown_s = 2.f;
        for (unsigned i = 0; i < count; ++i) {
            auto& r = world.records_.emplace_back();
            r.key.source = 1;
            r.key.candidate = i;
            r.herd = 1;
            r.form = AnimalForm::Full;
            world.near_indices_.push_back(i);
        }
        AnimalInput input;
        if (animal) {
            world.species_.emplace_back().id = "prey";
            auto& prey = world.records_.emplace_back();
            prey.key.source = 2;
            prey.species = 1;
            prey.pos = Vec3(0.f, 0.f, 0.7f);
            prey.hp = hp;
            world.near_indices_.push_back(count);
        }
        input.player_present = !animal;
        input.player_at = Vec3(0.f, 0.f, 0.7f);
        input.bite_seconds = 0.25f;
        input.combat = combat;
        target = {hp, 0};
        unsigned peak = 0;
        double ms = 0;
        for (int step = 0; step < steps; ++step) {
            input.clock.seconds = (step + 1) * 0.1;
            if (escape && step == 3) {
                input.player_at.z = 3.f;
            }
            const auto start = std::chrono::steady_clock::now();
            unsigned active = 0;
            for (unsigned i = 0; i < count; ++i) {
                auto& r = world.records_[i];
                world.stepFastAnimal(r, input, input.clock, 0.1f);
                active += r.attacking ? 1u : 0u;
            }
            const auto elapsed = std::chrono::steady_clock::now() - start;
            ms += std::chrono::duration<double, std::milli>(elapsed).count();
            peak = std::max(peak, active);
        }
        if (animal) {
            const auto& prey = world.records_.back();
            return nlohmann::json{{"hp", prey.hp}, {"dead", prey.dead != 0},
                                  {"fleeing", prey.fleeing != 0}};
        }
        return nlohmann::json{{"hp", target.hp}, {"bites", target.bites},
                              {"peak", peak}, {"active", world.records_.front().attacking},
                              {"ms_per_tick", ms / steps}};
    };
    return {{"prey_hit", simulate(1, false, 100.f, 6, true)},
            {"prey_death", simulate(1, false, 25.f, 6, true)},
            {"miss", simulate(1, true, 100.f, 6)}, {"hit", simulate(1, false, 100.f, 6)},
            {"death", simulate(1, false, 25.f, 40)}, {"pack", simulate(32, false, 10000.f, 100)}};
}
}
