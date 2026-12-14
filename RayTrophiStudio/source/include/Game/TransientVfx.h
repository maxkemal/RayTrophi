#pragma once

#include "json.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct SceneData;

namespace Game {
class ModuleRegistry;
struct Event;
namespace TransientVfx {

struct Instance {
    std::array<float, 3> center{};
    std::array<float, 3> wind{};
    float radius = 1.f;
    float duration = 2.f;
    float age = 0.f;
    uint32_t kind = 0;
    uint32_t seed = 1;
    bool preview = false;
    float lightGain = 0.f;
    uint32_t particles = 0;
    std::string quality = "auto";
    bool physicsResponse = false;
    float minImpact = 0.f;
};

Instance defaults(const std::string& kind);
void reportFracture(const std::string& group, const std::array<float, 3>& point,
                    const std::array<float, 3>& normal, float speed);
void registerAction(ModuleRegistry& registry);
bool validateAction(nlohmann::json& action, std::string& error);
bool preview(const nlohmann::json& config, std::string& error);
void stop(bool previewsOnly = false);
void tick(const SceneData& scene, float dt);
bool pending();
std::vector<Instance> visible();
void reportGpu(uint64_t bytes, const char* issue = "");
void reportDraw(uint32_t lights, uint32_t particles, uint32_t steps);
nlohmann::json status();

} // namespace TransientVfx
} // namespace Game
