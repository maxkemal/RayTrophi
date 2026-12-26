#pragma once
#include <array>
#include <cstdint>
#include <string>
struct UIContext;
struct SceneData;
class SceneUI;

namespace StudioUsd {
enum class ImportMode { Scatter, Object };

struct ImportOptions {
    ImportMode mode = ImportMode::Scatter;
    uint64_t maxTriangles = 10000000000ull;
    std::string objectName;
    std::array<float, 3> position{0.f, 0.f, 0.f};
};

bool accepts(const std::string& path);
bool begin(SceneUI& ui, const std::string& path, std::string& error);
bool begin(SceneUI& ui, const std::string& path, const ImportOptions& options, std::string& error);
void poll(SceneUI& ui, UIContext& ctx);
void append(SceneData& scene, const std::string& path, const std::string& prefix);
std::string status();
}
