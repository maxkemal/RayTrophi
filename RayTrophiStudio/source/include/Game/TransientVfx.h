#pragma once

#include "json.hpp"
#include <array>
#include <memory>
#include <cstdint>
#include <string>
#include <vector>

struct SceneData;

namespace Game {
class ModuleRegistry;
struct Event;
namespace TransientVfx {
struct Asset;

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
    float viewModelScale = 0.f; // Only for live first-person breath snapshots.
    std::string playback = "volume";
    std::array<float, 3> lightDirection{0.f, .8f, .6f};
    uint32_t embers = 0;
    float heatDistortion = 0.f;
    float flameSpread = 0.f;
    float soot = 0.f;
    std::shared_ptr<const Asset> asset;
    std::string assetPath;
    std::string assetIssue;
    float emission = 1.f;
    float bloom = 0.f;
};

bool assetCommand(const std::string& operation, const nlohmann::json& config,
                  nlohmann::json& result, std::string& error);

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
void reportGpu(uint64_t bytes, const char* issue = "", bool cached = false);
void reportCache(uint32_t variants, const char* issue, const char* format = "");
void reportAssets(size_t resident, uint64_t bytes, uint32_t draws, const std::string& issue);
void reportDraw(uint32_t lights, uint32_t particles, uint32_t steps, uint32_t cacheDraws,
                uint32_t embers, uint32_t heatDraws, uint32_t bloomLevels);
nlohmann::json status();

} // namespace TransientVfx
} // namespace Game
