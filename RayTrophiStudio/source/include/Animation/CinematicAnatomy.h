#pragma once
// Narrow scene-facing interface; no renderer ABI or scene struct fields.
#include "json.hpp"
#include <string>
#include <vector>
struct SceneData;
class Matrix4x4;
namespace CinematicAnatomy {
bool get(const SceneData&,const std::string&,nlohmann::json&,std::string&,bool samples=false);
bool set(SceneData&,const std::string&,const nlohmann::json&,nlohmann::json&,std::string&);
// Rest view bypasses secondary evaluation. Publish exactly the applied skin slots
// for on-demand CPU samples, without advancing shape or swing state.
void publishRestSkinPalette(const SceneData&,const std::string&,const std::vector<Matrix4x4>&);
void clear();
void recordRestoreError(const SceneData&,const std::string&,const std::string&,const std::string&);
}
