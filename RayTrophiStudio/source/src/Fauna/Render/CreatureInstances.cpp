#include "CreatureInstances.h"

#include "../AnimalHost.h"
#include "../FaunaHost.h"
#include "../AnimalSceneFeed.h"
#include "../BirdSceneFeed.h"
#include "../FishSceneFeed.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace Fauna::Render {
uint64_t modelMark();
namespace {

// Postures follow the act with a delay: an animal lowers its head, it does not snap down.
struct Posture {
    float neck = 0.0f, lie = 0.0f;
    uint64_t seen = 0;
};
std::unordered_map<LiveWorld::EntityKey, Posture, LiveWorld::EntityKeyHash> g_postures;
uint64_t g_postureFrame = 0;
std::chrono::steady_clock::time_point g_postureTime;
bool g_easing = false;
std::vector<CreatureInstance> g_creatures;

void put(float* out, const Vec3& v, float w) {
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = w;
}

// An animal and a bird may share a key.
uint64_t idOf(const LiveWorld::EntityKey& key, CreatureKind kind) {
    return LiveWorld::hashKey(key) * 4u + static_cast<uint64_t>(kind);
}

bool drawable(const AnimalPose& p, size_t kinds) {
    return p.species < kinds && p.species < kMaxBeastLooks && p.scale > 0.0f;
}

void addAnimals() {
    const auto poses = animalPoses();
    const auto now = std::chrono::steady_clock::now();
    const float dt = (std::min)(std::chrono::duration<float>(now - g_postureTime).count(), 0.1f);
    g_postureTime = now;
    ++g_postureFrame;
    g_easing = false;
    const auto& species = animalSpecies();
    for (const AnimalPose& p : poses) {
        if (!drawable(p, species.size())) continue;
        float neck = 0.0f, lie = 0.0f;
        switch (p.act) {
            case AnimalAct::Graze: case AnimalAct::Drink: neck = -1.0f; break;
            case AnimalAct::Alert: case AnimalAct::Flee: neck = 1.0f; break;
            case AnimalAct::Rest: lie = 1.0f; break;
            case AnimalAct::Sleep: lie = 1.0f; neck = -0.35f; break;
            default: break;
        }
        if (p.speed_mps > 0.3f && lie > 0.0f) lie = 0.0f; // nobody slides lying down
        const auto [entry, fresh] = g_postures.try_emplace(p.key);
        Posture& posture = entry->second;
        if (fresh) {
            posture.neck = neck;
            posture.lie = lie;
        }
        const auto ease = [&](float& value, float goal, float per_second) {
            const float step = std::clamp(goal - value, -per_second * dt, per_second * dt);
            value += step;
            g_easing |= std::fabs(goal - value) > 1e-3f;
        };
        ease(posture.neck, neck, p.act == AnimalAct::Alert || p.act == AnimalAct::Flee ? 4.0f : 1.4f);
        ease(posture.lie, lie, p.act == AnimalAct::Flee ? 3.0f : 0.7f);
        posture.seen = g_postureFrame;

        const AnimalSpeciesInfo& info = species[p.species];
        CreatureInstance c;
        c.kind = CreatureKind::Animal;
        if (species[p.species].modelSpec) {
            c.modelPose = static_cast<uint32_t>(&p - poses.data());
        }
        c.id = idOf(p.key, c.kind);
        c.at = p.at;
        c.size_m = info.shoulder_m * p.scale;
        c.reach_m = p.scale * (info.shoulder_m + info.length_m + info.look.neck_m + info.look.antler_m);
        put(c.body.place, p.at, p.scale);
        put(c.body.gait, Vec3(p.yaw, p.stride, p.stride_m), p.speed_mps);
        put(c.body.up, p.up, static_cast<float>(p.species));
        const uint64_t seed = LiveWorld::hashKey(p.key) * 0x9E3779B97F4A7C15ull;
        put(c.body.mood, Vec3(posture.neck, posture.lie, static_cast<float>(seed >> 48) / 65535.0f), 0.0f);
        g_creatures.push_back(c);
    }
    if (g_postures.size() > poses.size()) {
        std::erase_if(g_postures, [](const auto& e) { return e.second.seen != g_postureFrame; });
    }
}

void addBirds() {
    const auto species = birdSpecies();
    for (const auto& p : birdPoses()) {
        if (p.species >= species.size()) continue;
        const auto& look = species[p.species].look;
        CreatureInstance c;
        c.kind = CreatureKind::Bird;
        if (species[p.species].modelSpec) {
            c.modelPose = static_cast<uint32_t>(&p - birdPoses().data());
        }
        c.id = idOf(p.key, c.kind);
        c.at = p.at;
        c.size_m = c.reach_m = look.wingspan_m;
        put(c.body.place, p.at, look.body_length_m);
        put(c.body.gait, Vec3(p.yaw, p.wing_phase, 1.f - p.wing_fold), p.pitch);
        put(c.body.up, look.body_color, look.wingspan_m);
        put(c.body.mood, look.wing_color, p.state == BirdState::Glide ? 2.0f : 1.0f);
        g_creatures.push_back(c);
    }
}

void addFish() {
    const auto species = fishSpecies();
    for (const auto& p : fishPoses()) {
        if (p.species >= species.size()) continue;
        const auto& look = species[p.species].look;
        CreatureInstance c;
        c.kind = CreatureKind::Fish;
        if (species[p.species].modelSpec) {
            c.modelPose = static_cast<uint32_t>(&p - fishPoses().data());
        }
        c.id = idOf(p.key, c.kind);
        c.at = p.at;
        c.size_m = c.reach_m = look.length_m;
        put(c.body.place, p.at, look.length_m);
        put(c.body.gait, Vec3(p.yaw, p.tail_phase, look.height_m), p.pitch);
        put(c.body.up, look.body_color, look.width_m);
        put(c.body.mood, look.fin_color, 3.0f);
        g_creatures.push_back(c);
    }
}

void mixInto(uint64_t& mark, const float (&values)[5]) {
    uint32_t words[5];
    std::memcpy(words, values, sizeof(words));
    ++mark; // a creature at rest in the origin still counts
    for (uint32_t w : words) mark = (mark ^ w) * 0x9E3779B97F4A7C15ull;
}

} // namespace

uint32_t creatureLevel(CreatureKind kind, float pixels) {
    constexpr float limits[3][2] = {{220.0f, 50.0f}, {90.0f, 25.0f}, {70.0f, 16.0f}};
    const auto& limit = limits[static_cast<int>(kind)];
    return pixels > limit[0] ? 0u : pixels > limit[1] ? 1u : 2u;
}

std::span<const CreatureInstance> creatureInstances() {
    g_creatures.clear();
    addAnimals();
    addBirds();
    addFish();
    return g_creatures;
}

uint32_t creatureLooks(GpuBeastLook (&out)[kMaxBeastLooks]) {
    const auto species = animalSpecies();
    const auto kinds = static_cast<uint32_t>((std::min)(species.size(), std::size_t(kMaxBeastLooks)));
    for (uint32_t i = 0; i < kinds; ++i) {
        const AnimalSpeciesInfo& info = species[i];
        const AnimalLook& look = info.look;
        GpuBeastLook g{};
        put(g.coat, look.coat, info.shoulder_m);
        put(g.belly, look.belly, info.length_m);
        put(g.legs, look.legs, look.chest_m);
        put(g.parts, Vec3(look.neck_m, look.head_m, look.ear_m), look.tail_m);
        g.more[0] = look.antler_m;
        g.more[1] = look.bounds ? 1.0f : 0.0f;
        out[i] = g;
    }
    return kinds;
}

uint64_t creatureMark() {
    const auto animals = animalPoses();
    const auto birds = birdPoses();
    const auto fish = fishPoses();
    const auto land = animalSpecies();
    const auto air = birdSpecies();
    const auto water = fishSpecies();
    const size_t kinds = land.size();
    bool authored = false;
    uint64_t mark = (uint64_t(birds.size()) << 48) ^ (uint64_t(fish.size()) << 16);
    for (const auto& p : animals) {
        if (!drawable(p, kinds)) continue; // what is never drawn never moves the picture
        authored |= bool(land[p.species].modelSpec);
        mixInto(mark, {p.at.x, p.at.y, p.at.z, p.yaw, p.stride + p.act_seconds});
    }
    for (const auto& p : birds) {
        authored |= p.species < air.size() && bool(air[p.species].modelSpec);
        mixInto(mark, {p.at.x, p.at.y, p.at.z, p.wing_phase, p.yaw + 1.f - p.wing_fold});
    }
    const auto insects = drawFrame();
    for (const auto& p : insects.poses) {
        if (p.species >= insects.species.size() || !insects.species[p.species].modelSpec) continue;
        authored = true;
        mark ^= idOf(p.key, CreatureKind::Insect);
        mixInto(mark, {p.at.x, p.at.y, p.at.z, p.wing_phase, p.yaw});
    }
    // One fish speaks for the school: they are stepped together.
    if (!fish.empty()) {
        for (const auto& info : water) authored |= bool(info.modelSpec);
        const auto& p = fish.front();
        mixInto(mark, {p.at.x, p.at.y, p.at.z, p.tail_phase, p.yaw});
    }
    return authored ? mark ^ modelMark() : mark;
}

bool creaturesEasing() { return g_easing && !animalPoses().empty(); }

} // namespace Fauna::Render
