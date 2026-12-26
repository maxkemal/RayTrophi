#pragma once

#include "Fauna/CreatureRecipe.h"
#include <filesystem>

namespace Fauna {
struct ModelSpec;
namespace Authoring {

// Keep alive through bakeModelAsset. The existing cache hashes the complete GLB, including
// the canonical recipe and family version in asset.extras. No asset directory is modified.
class RecipeFiles {
    std::filesystem::path folder;
    bool create(std::string& error);

  public:
    RecipeFiles() = default;
    RecipeFiles(const RecipeFiles&) = delete;
    RecipeFiles& operator=(const RecipeFiles&) = delete;
    ~RecipeFiles();
    bool stage(const CreatureSource& source, unsigned level, std::string& path, std::string& error);
    bool prepare(const ModelSpec& input, ModelSpec& output, std::string& error);
    bool bake(const CreatureSource& source, unsigned level, const BakeSettings& settings,
              CreatureModel& out, std::string& error);
};

bool buildRecipeSurface(const Family& family, const Recipe& resolved, bool quick,
                        CreatureSource& source, std::string& error);
bool draftQuadruped(const Recipe& recipe, CreatureSource& out, std::string& error);
bool repaintQuadruped(const Recipe& resolved, bool quick, CreatureSource& source,
                      std::string& error);
bool storePaintAtlas(const Image& image, nlohmann::json& edits, std::string& error);

bool resolveMix(const Family& family, Recipe& recipe, std::string& error);

} // namespace Authoring
} // namespace Fauna
