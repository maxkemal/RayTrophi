#pragma once

#include <filesystem>
#include <string>

namespace Fauna {
struct ModelSpec;
namespace Render {
struct ModelBake;
enum class CreatureKind : uint8_t;
namespace BakeCache {
std::filesystem::path entry(const std::string& source, const ModelSpec& spec, CreatureKind kind);
bool load(const std::filesystem::path& file, ModelBake& result) noexcept;
bool save(const std::filesystem::path& file, const ModelBake& result) noexcept;
}
}
}
