#pragma once
#include <string>
struct UIContext;
struct SceneData;
class SceneUI;

namespace StudioUsd {
bool accepts(const std::string& path);
bool begin(SceneUI& ui, const std::string& path, std::string& error);
void poll(SceneUI& ui, UIContext& ctx);
void append(SceneData& scene, const std::string& path, const std::string& prefix);
std::string status();
}
