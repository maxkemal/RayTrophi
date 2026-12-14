#pragma once

#include "json.hpp"
#include <cstdint>
#include <string>

class Vec3;
class Renderer;
struct SceneData;

namespace Game {
class ModuleRegistry;

void registerDynamicTextures(ModuleRegistry& registry);
bool dynamicTexturesCommand(const std::string& operation, const nlohmann::json& config,
                            nlohmann::json& output, std::string& error);

// Substitute live pixels only in the backend snapshot. The authored material stays serializable.
void applyDynamicEmission(std::uint16_t material, std::int64_t& handle, Vec3& color,
                          float& strength);
#ifndef RT_PLAYER
bool publishStudioDynamicTextures(SceneData& scene, Renderer& renderer);
#endif
} // namespace Game
