#pragma once
#include "Animation/RigEditing.h"
#include <memory>
#include <utility>
class TriangleMesh;
class Transform;
namespace DNA { class GeometryDetail; }
namespace RigAuthoring {
struct BindPartState {
    std::shared_ptr<TriangleMesh> mesh;
    std::shared_ptr<DNA::GeometryDetail> geometry;
    std::shared_ptr<Transform> transform;
};
struct BindMembershipState {std::string character;std::vector<std::shared_ptr<Hittable>> members;};
struct RigBindState {
    RigEditState rig;
    ViewState view;
    std::vector<BindPartState> parts;
    std::vector<BindMembershipState> memberships;
};
bool previewMeshBinding(const SceneData&,const std::string& character,const std::string& mesh,bool axesConfirmed,nlohmann::json&,std::string& error);
bool stageMeshBinding(const SceneData&,const std::string& character,const std::string& mesh,const nlohmann::json& preview,RigBindState&,std::string& error);
// Meshes that bring their own weights, such as a generated body. Weights index into bones, which
// are unique joint names of the rig; every point needs one to four, summing to one.
struct AuthoredSkin {
    std::vector<std::string> bones;
    struct Part {
        std::string mesh;
        std::vector<std::vector<std::pair<int,float>>> weights;
    };
    std::vector<Part> parts;
};
bool stageAuthoredBinding(const SceneData&,const std::string& character,const AuthoredSkin&,RigBindState&,std::string& error);
bool stageMeshUnbinding(const SceneData&,const std::string& character,RigBindState&,std::string& error);
bool meshBindingInfo(const SceneData&,const std::string& character,nlohmann::json&,std::string& error);
}
