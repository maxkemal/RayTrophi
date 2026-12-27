#pragma once
#include "Api/RtApiResult.h"
#include "json.hpp"
#include <string>
namespace RigAuthoring { struct AuthoredSkin; }
namespace rtapi {
Result previewRigMeshBinding(const std::string& character,const std::string& mesh,bool axesConfirmed,nlohmann::json&);
// Binds meshes that carry their own weights; one undo step.
Result bindAuthoredSkin(const std::string& character,const RigAuthoring::AuthoredSkin& skin);
Result bindRigMesh(const std::string& character,const std::string& mesh,const nlohmann::json& preview);
Result unbindRigMesh(const std::string& character);
Result getRigMeshBinding(const std::string& character,nlohmann::json&);
}
