#pragma once
// Private implementation compiled by the existing shared PhysicalAnimation TU.
#include "Animation/CinematicAnatomy.h"
#include "Animation/DeferredCpuSkinning.h"
#include "PerfProfile.h"
#include "globals.h"
#include "CinematicAnatomyData.h"
#include "CinematicSkinSnapshot.h"
#include "FleshSwing.h"
#include "Animation/RigBodyMotion.h"
#include "Animation/RigMotionSolver.h"
#include "Animation/CharacterSkinPalette.h"
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include <mutex>
#include <filesystem>
#include <unordered_map>
namespace CinematicAnatomy {
namespace Runtime {
using Model=SceneData::ImportedModelContext;
using Json=nlohmann::json;
namespace Swing=PhysicalAnimation::FleshSwing;
constexpr const char* kind="cinematic_anatomy_runtime";
struct Settings {
    std::string quality="game",view="skin";
    float multiplier=.8f, amount=1.f; bool swing=true;
};
struct Mesh {
    std::weak_ptr<TriangleMesh> object; std::string part;
    uint16_t material=MaterialManager::INVALID_MATERIAL_ID;
    uint16_t xrayMaterial=MaterialManager::INVALID_MATERIAL_ID;
    std::vector<uint16_t> savedMaterialIds;
};
struct State {
    Settings config; std::weak_ptr<AnimationController> owner;
    uint64_t revision=0,assetBytes=0,shapeBytes=0;
    std::string species,assetPath,requestedQuality,lastError;
    float scale=1.f,effort=0.f; bool changed=false,hasLoad=false,invalidRig=false;
    std::array<float,4> loads{},lastTargets{},coeff{},abd{}; std::array<Vec3,4> limb{};
    std::vector<std::string> joints;std::vector<unsigned> slots;
    std::vector<Matrix4x4> palette,bindGlobals;std::vector<Mesh> meshes;
    std::vector<std::weak_ptr<TriangleMesh>> addedOriginalMembers;
    std::vector<std::pair<std::weak_ptr<TriangleMesh>,bool>> savedVisibility;
    Swing::State driver;
};
inline std::mutex guard;
inline std::unordered_map<std::string,State> states;
inline Model* model(SceneData& scene,const std::string& name){for(auto& m:scene.importedModelContexts)if(m.importName==name)return &m;return nullptr;}
inline const Model* model(const SceneData& scene,const std::string& name){for(const auto& m:scene.importedModelContexts)if(m.importName==name)return &m;return nullptr;}
inline bool fits(const State& s,const Model& m){return m.animator&&s.owner.lock()==m.animator;}
inline bool active(const Model& m){std::lock_guard<std::mutex> l(guard);auto it=states.find(m.importName);return it!=states.end()&&fits(it->second,m)&&it->second.config.quality=="cinematic";}
inline bool changed(const Model& m){std::lock_guard<std::mutex> l(guard);auto it=states.find(m.importName);return it!=states.end()&&fits(it->second,m)&&it->second.config.quality=="cinematic"&&it->second.changed;}
inline std::string meshName(const std::string& c,const std::string& part){return c+"__Anatomy_"+part;}
inline bool isOwnMesh(const Model& m,const std::shared_ptr<TriangleMesh>& q){return q&&std::find(m.rigBoundMeshes.begin(),m.rigBoundMeshes.end(),q->nodeName)!=m.rigBoundMeshes.end();}
inline Vec3 p3(const std::vector<float>& a,const Part& p,size_t i,unsigned base=0){const auto n=p.vertexCount;return {lane(a,n,uint32_t(i),base),lane(a,n,uint32_t(i),base+1),lane(a,n,uint32_t(i),base+2)};}
inline Json vec(const Vec3& p){return Json::array({p.x,p.y,p.z});}
inline Json mat(const Matrix4x4& p){Json a=Json::array();for(int i=0;i<3;++i)for(int j=0;j<4;++j)a.push_back(p.m[i][j]);return a;}
inline bool parse(const Json& patch,Settings& q,std::string& error){
    auto fail=[&](const char* e){error=e;return false;};if(!patch.is_object())return fail("cinematic_anatomy_invalid_settings");
    for(auto i=patch.begin();i!=patch.end();++i)if(i.key()!="quality"&&i.key()!="view"&&i.key()!="effort_multiplier"&&i.key()!="swing")return fail("cinematic_anatomy_unknown_setting");
    auto readString=[&](const char* k,std::string& out){if(!patch.contains(k))return true;if(!patch[k].is_string())return false;out=patch[k].get<std::string>();return true;};
    if(!readString("quality",q.quality)||(q.quality!="game"&&q.quality!="cinematic"))return fail("cinematic_anatomy_invalid_quality");
    if(!readString("view",q.view)||(q.view!="skin"&&q.view!="muscle"&&q.view!="bone"&&q.view!="xray"))return fail("cinematic_anatomy_invalid_view");
    auto number=[](const Json& j,const char* key,float& out){if(!j.contains(key))return true;if(!j[key].is_number())return false;const auto v=j[key].get<double>();if(!std::isfinite(v)||v<0.||v>2.)return false;out=float(v);return true;};
    if(!number(patch,"effort_multiplier",q.multiplier))return fail("cinematic_anatomy_invalid_effort");
    if(patch.contains("swing")){const auto& s=patch["swing"];if(!s.is_object())return fail("cinematic_anatomy_invalid_swing");for(auto i=s.begin();i!=s.end();++i)if(i.key()!="enabled"&&i.key()!="amount")return fail("cinematic_anatomy_invalid_swing");if(s.contains("enabled")){if(!s["enabled"].is_boolean())return fail("cinematic_anatomy_invalid_swing");q.swing=s["enabled"].get<bool>();}if(!number(s,"amount",q.amount))return fail("cinematic_anatomy_invalid_swing");}
    return true;
}
// Actual instance must be the same authored rig, but a uniform instance height is legal.
inline bool validate(const SceneData& scene,const Model& m,RigMotion::Rig& rig,State& s,std::string& error){
    const Json* doc=nullptr;for(const auto& d:RigAuthoring::characterRigDefinitions())if(d.value("id",std::string())==m.rigTemplateId){doc=&d;break;}
    if(!doc||!RigMotion::readRig(*doc,rig,error)){error="cinematic_anatomy_rig_definition_missing";return false;}
    if(m.rigTemplateId.empty()||!m.animator||m.skeletonNodes.size()!=rig.names.size()){error="cinematic_anatomy_rig_identity_mismatch";return false;}
    for(const auto& body:RigBody::definitions())if(body.value("rig",std::string())==m.rigTemplateId){s.species=body.value("id",std::string());break;}
    if(s.species.empty()||s.species.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_")!=std::string::npos){error="cinematic_anatomy_species_missing";return false;}
    std::unordered_map<std::string,const Model::SkeletonNode*> nodes;for(const auto& n:m.skeletonNodes)nodes[n.name]=&n;
    double top=0;float actual=0;std::vector<const Model::SkeletonNode*> ordered;
    for(size_t i=0;i<rig.names.size();++i){const auto name=Swing::role(m,rig.names[i]);auto node=nodes.find(name);auto id=scene.boneData.boneNameToIndex.find(name);
        if(name.empty()||node==nodes.end()||id==scene.boneData.boneNameToIndex.end()||scene.boneData.boneOffsetMatrices.find(name)==scene.boneData.boneOffsetMatrices.end()){error="cinematic_anatomy_rig_identity_mismatch: "+rig.names[i];return false;}
        const auto* n=node->second;const auto want=rig.parent[i]<0?std::string():ordered[size_t(rig.parent[i])]->name;
        if(n->parentName!=want){error="cinematic_anatomy_rig_parent_mismatch: "+rig.names[i];return false;}
        s.joints.push_back(name);s.slots.push_back(id->second);s.bindGlobals.push_back(n->globalBindTransform);ordered.push_back(n);
        if(rig.rest[i].y>top){top=rig.rest[i].y;actual=n->globalBindTransform.m[1][3];}}
    s.scale=top>0?float(actual/top):0.f;if(!(s.scale>.001f&&std::isfinite(s.scale))){error="cinematic_anatomy_rig_scale";return false;}
    for(size_t i=0;i<ordered.size();++i){const auto& a=ordered[i]->globalBindTransform;const Vec3 want(float(rig.rest[i].x*s.scale),float(rig.rest[i].y*s.scale),float(rig.rest[i].z*s.scale));
        if((Swing::orig(a)-want).length()>std::max(2e-5f,2e-5f*s.scale)){error="cinematic_anatomy_rig_rest_mismatch: "+rig.names[i];return false;}
        for(int r=0;r<3;++r)for(int c=0;c<3;++c)if(std::abs(a.m[r][c]-(r==c?1.f:0.f))>1e-4f){error="cinematic_anatomy_rig_axis_mismatch: "+rig.names[i];return false;}}
    return true;
}
inline std::shared_ptr<TriangleMesh> gameBody(const SceneData& scene,const Model& m){for(const auto& o:scene.world.objects){auto q=std::dynamic_pointer_cast<TriangleMesh>(o);if(q&&q->nodeName==m.importName+"_Body"&&isOwnMesh(m,q)&&q->hasSkinWeights()&&q->transform)return q;}return {};}
inline DNA::MeshShape basis(const DNA::GeometryDetail& g,const Vec3* p,const Vec3* n,const std::vector<Vec3>& field,const std::string& name){auto sh=Swing::vectorBasis(g,p,n,field,name);sh.kind=kind;return sh;}
inline std::shared_ptr<TriangleMesh> build(const Part& a,const State& s,const std::shared_ptr<TriangleMesh>& body,uint16_t matId){
    auto mesh=std::make_shared<TriangleMesh>();mesh->nodeName=meshName(body->nodeName.substr(0,body->nodeName.size()-5),a.name);mesh->transient=true;mesh->visible=false;// Separate transform identity is required by the raster skin fallback grouping.
    mesh->transform=std::make_shared<Transform>(*body->transform);
    auto& g=*mesh->geometry;for(const char* key:{"P","P_orig","N","N_orig","coat_color"})g.add_attribute<Vec3>(key);g.add_attribute<Vec2>("uv");g.add_attribute<uint16_t>("materialID");g.resize_vertices(a.vertexCount);
    auto* p=g.get_attribute_data_mut<Vec3>("P");auto* p0=g.get_attribute_data_mut<Vec3>("P_orig");auto* n=g.get_attribute_data_mut<Vec3>("N");auto* n0=g.get_attribute_data_mut<Vec3>("N_orig");auto* uv=g.get_attribute_data_mut<Vec2>("uv");auto* ids=g.get_attribute_data_mut<uint16_t>("materialID");auto* colors=g.get_attribute_data_mut<Vec3>("coat_color");
    g.indices.assign(a.triangles.begin(),a.triangles.end());g.skin_weights.resize(a.vertexCount);
    for(uint32_t i=0;i<a.vertexCount;++i){p[i]=p0[i]=p3(a.p0,a,i)*s.scale;n[i]=n0[i]=p3(a.n0,a,i);uv[i]=Vec2(lane(a.uv,a.vertexCount,i,0),lane(a.uv,a.vertexCount,i,1));ids[i]=matId;colors[i]=p3(a.color,a,i);
        auto& w=g.skin_weights[i];for(uint32_t k=0;k<4;++k){const float v=lane(a.weights,a.vertexCount,i,k);if(v>0.f)w.emplace_back(int(s.slots[lane(a.joints,a.vertexCount,i,k)]),v);}}
    if(!a.dynamic)return mesh;
    // Compact pre-skin endpoints. Five scalar bases are equivalent to a weighted lerp;
    // bound individual load coefficients so convex region blends cannot overshoot E1.
    for(size_t k=0;k<5;++k){DNA::MeshShape sh;sh.kind=kind;sh.name="__anat_effort_"+std::to_string(k);sh.weight=k==0?.12f:0.f;
        for(uint32_t i=0;i<a.vertexCount;++i){const float w=k==0?1.f:lane(a.effort,a.vertexCount,i,uint32_t(k-1));if(w<=0.f)continue;const Vec3 d=(p3(a.p1,a,i)-p3(a.p0,a,i))*(s.scale*w),dn=(p3(a.n1,a,i)-p3(a.n0,a,i))*w;if(d.length_squared()>1e-14f||dn.length_squared()>1e-14f)sh.deltas.push_back({i,d,dn});}g.shapes.push_back(std::move(sh));}
    std::vector<Vec3> field(a.vertexCount);
    for(size_t k=0;k<4;++k)for(int axis=0;axis<3;++axis){for(uint32_t i=0;i<a.vertexCount;++i){const float w=lane(a.effort,a.vertexCount,i,uint32_t(k))*lane(a.flesh,a.vertexCount,i,3);Vec3 d(0.f);d[axis]=w*float(Swing::limitM)*s.driver.unitScale;field[i]=d;}g.shapes.push_back(basis(g,p0,n0,field,"__anat_swing_"+std::to_string(k)+"_"+std::to_string(axis)));}
    for(uint32_t k=0;k<4;++k){for(uint32_t i=0;i<a.vertexCount;++i)field[i]=p3(a.abdominal,a,i,k*3)*float(Swing::limitM)*s.scale;g.shapes.push_back(basis(g,p0,n0,field,"__anat_abd_"+std::to_string(k)));}
    return mesh;
}
inline uint16_t material(const std::string& c,const Part& part){
    Vec3 color(0.f);const size_t step=std::max<size_t>(1,part.vertexCount/4096);size_t count=0;for(size_t i=0;i<part.vertexCount;i+=step){color+=p3(part.color,part,i);++count;}color=color/float(std::max<size_t>(1,count));
    auto p=std::make_shared<PrincipledBSDF>(color,part.name=="eye"?.08f:part.name=="muscle"?.4f:.68f,0.f);
    const std::string name=meshName(c,part.name)+"_material";p->materialName=name;return MaterialManager::getInstance().getOrCreateMaterialID(name,p);
}
// Keep the normal material untouched, including on save/reopen while xray
// is active. The reserved clone is refreshed from the actual original slot
// on entry and uses only its diagnostic optical settings.
inline void configureXrayMaterial(PrincipledBSDF& clone, const PrincipledBSDF& original,
                                  const std::string& name, float opacity) {
    clone = original;
    clone.materialName = name;
    clone.gpuMaterial.reset(); // Never alias the original GPU material object.
    clone.opacityProperty.alpha = opacity;
    clone.opacityProperty.texture.reset();
    clone.transmissionProperty.texture.reset();
    clone.coverage.alphaCutout = false;
    clone.proceduralProgram.reset(); // Do not let a graph replace diagnostic opacity.
    clone.setTransmission(0.f, clone.getIOR());
}
inline uint16_t makeXrayMaterial(uint16_t originalId, const std::string& part) {
    auto& manager = MaterialManager::getInstance();
    const auto* original = dynamic_cast<PrincipledBSDF*>(manager.getMaterial(originalId));
    if (!original) return MaterialManager::INVALID_MATERIAL_ID;
    const std::string name = original->materialName + "__Xray";
    auto clone = std::make_shared<PrincipledBSDF>(*original);
    configureXrayMaterial(*clone, *original, name, part == "skin" ? .12f : .40f);
    return manager.getOrCreateMaterialID(name, clone);
}
inline bool bindXrayMaterial(Mesh& e, TriangleMesh& mesh, bool xray) {
    if (e.xrayMaterial == MaterialManager::INVALID_MATERIAL_ID || !mesh.geometry) {
        return false;
    }
    auto* ids = mesh.geometry->get_attribute_data_mut<uint16_t>("materialID");
    const size_t count = mesh.geometry->get_vertex_count();
    if (!ids || count == 0) return false;
    if (xray && e.savedMaterialIds.empty()) {
        // Save exact SoA slots (including a possible user-authored reassignment).
        e.savedMaterialIds.assign(ids, ids + count);
        auto& manager = MaterialManager::getInstance();
        const auto* original = dynamic_cast<PrincipledBSDF*>(manager.getMaterial(ids[0]));
        if (!original) original = dynamic_cast<PrincipledBSDF*>(manager.getMaterial(e.material));
        auto* clone = dynamic_cast<PrincipledBSDF*>(manager.getMaterial(e.xrayMaterial));
        if (clone && original && clone != original) {
            const std::string name = clone->materialName;
            configureXrayMaterial(*clone, *original, name, e.part == "skin" ? .12f : .40f);
        }
        std::fill(ids, ids + count, e.xrayMaterial);
        return true;
    }
    if (!xray && !e.savedMaterialIds.empty()) {
        if (e.savedMaterialIds.size() == count) {
            std::copy(e.savedMaterialIds.begin(), e.savedMaterialIds.end(), ids);
        } else {
            // Generated skin should never change topology in this view.
            std::fill(ids, ids + count, e.material);
        }
        e.savedMaterialIds.clear();
        return true;
    }
    return false;
}
inline bool view(State& s) {
    bool changed = false;
    for (auto& e : s.meshes) {
        if (auto m = e.object.lock()) {
            const bool xray = s.config.view == "xray";
            const bool show = xray ? e.part != "fascia"
                : s.config.view == "skin" ? (e.part == "skin" || e.part == "eye")
                : s.config.view == "muscle" ? (e.part == "muscle" || e.part == "fascia" ||
                                                 e.part == "eye")
                : e.part == "bone";
            if (m->visible != show) {
                m->visible = show;
                changed = true;
            }
            changed = bindXrayMaterial(e, *m, xray) || changed;
        }
    }
    return changed;
}
inline void detach(SceneData& scene,Model& m,State& s){
    for(auto& [weak,visible]:s.savedVisibility)if(auto q=weak.lock())q->visible=visible;
    for(auto& e:s.meshes)if(auto q=e.object.lock()){
        bindXrayMaterial(e, *q, false);
        auto& world=scene.world.objects;world.erase(std::remove(world.begin(),world.end(),q),world.end());
        auto& members=m.members;members.erase(std::remove(members.begin(),members.end(),q),members.end());
        auto& names=m.rigBoundMeshes;names.erase(std::remove(names.begin(),names.end(),q->nodeName),names.end());}
    for(auto& weak:s.addedOriginalMembers)if(auto q=weak.lock()){auto& members=m.members;members.erase(std::remove(members.begin(),members.end(),q),members.end());}
    s.meshes.clear();s.savedVisibility.clear();s.addedOriginalMembers.clear();s.driver=Swing::State{};s.palette.clear();s.joints.clear();s.slots.clear();s.bindGlobals.clear();s.assetBytes=s.shapeBytes=0;s.invalidRig=false;s.effort=0;s.loads={};s.coeff={};s.limb={};s.abd={};s.hasLoad=false;s.assetPath.clear();
}
inline bool update(State&,const Model&,const Matrix4x4&,float,const std::vector<Matrix4x4>&,const PhysicalAnimation::SecondaryPlaybackClock* clock=nullptr);
inline void seed(const SceneData& scene,const Model& m,State& s,bool all){
    // Publish into a local palette only; no scene bones or IK/clip mutation.
    std::vector<Matrix4x4> palette(scene.boneData.getBoneIndexCapacity(),Matrix4x4::identity());
    Animation::publishCharacterSkinPalette(scene.boneData,m.importName,m.rigJointGlobals,palette);
    if(auto body=s.driver.mesh.lock();body&&body->transform){update(s,m,body->transform->getFinal(),0.f,palette);for(auto& e:s.meshes)if(auto mesh=e.object.lock();mesh&&(all||mesh->visible))mesh->applySkinning(palette);}
}
inline bool stage(SceneData& scene,Model& m,State& s,std::string& error){
    RigMotion::Rig rig;if(!validate(scene,m,rig,s,error))return false;
    auto body=gameBody(scene,m);if(!body){error="cinematic_anatomy_body_missing";return false;}
    std::vector<Joint> expected;for(size_t i=0;i<rig.names.size();++i)expected.push_back({rig.names[i],rig.parent[i],{float(rig.rest[i].x),float(rig.rest[i].y),float(rig.rest[i].z)}});
    std::filesystem::path path;std::error_code ec;for(const auto& prefix:{"assets/characters/cinematic/","RayTrophiStudio/assets/characters/cinematic/"}){auto candidate=std::filesystem::path(prefix)/(s.species+".rtanat");if(std::filesystem::is_regular_file(candidate,ec)){path=candidate;break;}}if(path.empty()){error="cinematic_anatomy_file_missing: "+s.species+".rtanat";return false;}
    Asset asset;if(!read(path,s.species,expected,asset,error))return false;s.assetPath=path.string();s.assetBytes=std::filesystem::file_size(path,ec);
    s.driver.settings.enabled=s.config.swing;s.driver.settings.amount=s.config.amount;if(!Swing::bind(scene,m,s.driver,error,true))return false;
    std::vector<std::shared_ptr<TriangleMesh>> staged;std::vector<uint16_t> ids;
    std::vector<uint16_t> xrayIds;
    for(const auto& a:asset.parts){const auto name=meshName(m.importName,a.name);for(const auto& o:scene.world.objects)if(auto q=std::dynamic_pointer_cast<TriangleMesh>(o);q&&q->nodeName==name){error="cinematic_anatomy_mesh_name_conflict";return false;}
        auto id=material(m.importName,a);if(id==MaterialManager::INVALID_MATERIAL_ID){error="cinematic_anatomy_material_limit";return false;}ids.push_back(id);
        uint16_t xrayId = MaterialManager::INVALID_MATERIAL_ID;
        if (a.name == "skin" || a.name == "muscle") {
            xrayId = makeXrayMaterial(id, a.name);
            if (xrayId == MaterialManager::INVALID_MATERIAL_ID) {
                error = "cinematic_anatomy_material_limit";
                return false;
            }
        }
        xrayIds.push_back(xrayId);
        auto mesh=build(a,s,body,id);
        for(const auto& sh:mesh->geometry->shapes)s.shapeBytes+=sh.deltas.size()*sizeof(DNA::ShapeDelta);staged.push_back(std::move(mesh));}
    // No pose/bone data changes. Reserve all lists before publishing anything.
    std::vector<std::shared_ptr<TriangleMesh>> originals;for(const auto& o:scene.world.objects)if(auto q=std::dynamic_pointer_cast<TriangleMesh>(o);isOwnMesh(m,q))originals.push_back(q);
    scene.world.objects.reserve(scene.world.objects.size()+staged.size());m.members.reserve(m.members.size()+originals.size()+staged.size());m.rigBoundMeshes.reserve(m.rigBoundMeshes.size()+staged.size());s.meshes.reserve(staged.size());s.savedVisibility.reserve(originals.size());s.addedOriginalMembers.reserve(originals.size());
    for(size_t i=0;i<staged.size();++i)s.meshes.push_back({staged[i],asset.parts[i].name,ids[i],xrayIds[i],{}});
    seed(scene,m,s,true); // shape and skin allocations complete before publishing any geometry
    std::vector<std::string> newNames;newNames.reserve(staged.size());for(const auto& q:staged)newNames.push_back(q->nodeName);
    for(const auto& q:originals){s.savedVisibility.emplace_back(q,q->visible);if(std::find(m.members.begin(),m.members.end(),q)==m.members.end()){s.addedOriginalMembers.push_back(q);m.members.push_back(q);}q->visible=false;}
    for(size_t i=0;i<staged.size();++i){auto& q=staged[i];scene.world.objects.push_back(q);m.members.push_back(q);m.rigBoundMeshes.push_back(std::move(newNames[i]));}
    view(s);return true;
}
inline bool update(State& s,const Model& m,const Matrix4x4& world,float dt,const std::vector<Matrix4x4>& palette,const PhysicalAnimation::SecondaryPlaybackClock* clock){
    s.changed=false;if(s.config.quality!="cinematic")return false;
    if(s.invalidRig)return false;
    if(m.rigRevision!=s.revision){
        bool valid=m.skeletonNodes.size()==s.joints.size();
        for(size_t i=0;valid&&i<s.joints.size();++i){auto node=std::find_if(m.skeletonNodes.begin(),m.skeletonNodes.end(),[&](const auto& n){return n.name==s.joints[i];});
            if(node==m.skeletonNodes.end()||node->boneIndex!=int(s.slots[i])){valid=false;break;}
            for(int j=0;j<4;++j)for(int k=0;k<4;++k)if(std::abs(node->globalBindTransform.m[j][k]-s.bindGlobals[i].m[j][k])>1e-5f)valid=false;}
        if(!valid){s.invalidRig=true;s.lastError="cinematic_anatomy_rig_changed; switch to game and revalidate";s.requestedQuality="cinematic";for(auto& [weak,v]:s.savedVisibility)if(auto q=weak.lock())q->visible=v;for(auto& e:s.meshes)if(auto q=e.object.lock())q->visible=false;s.changed=true;return true;}
        s.revision=m.rigRevision;s.driver.revision=m.rigRevision;
    }
    auto body=s.driver.mesh.lock();if(!body||!body->transform)return false;
    const auto wInv=body->transform->getFinal().inverse();float ground=(std::min)({s.driver.restTipY[0],s.driver.restTipY[1],s.driver.restTipY[2],s.driver.restTipY[3]});
    for(size_t k=0;k<4;++k){auto a=m.rigJointGlobals.find(s.driver.tips[k]);const float y=a==m.rigJointGlobals.end()?s.driver.restTipY[k]:wInv.transform_point(world.transform_point(Swing::orig(a->second))).y;
        const float target=std::clamp(1.f-(y-ground)/(.05f*s.scale),0.f,1.f);if(!s.hasLoad||(!clock&&dt<=0)||(clock&&dt<=0&&std::abs(target-s.lastTargets[k])>1e-6f))s.loads[k]=target;else if(dt>0)s.loads[k]+=(target-s.loads[k])*float(1.-std::exp(-dt/.035));s.lastTargets[k]=target;s.coeff[k]=std::clamp(s.config.multiplier*s.loads[k],0.f,.88f);}
    s.hasLoad=true;s.effort=.12f+*std::max_element(s.coeff.begin(),s.coeff.end());
    s.driver.settings.enabled=s.config.swing;s.driver.settings.amount=s.config.amount;
    if(s.config.swing&&Swing::evaluateState(m,world,dt,palette,s.driver,true,clock)){
        for(size_t k=0;k<4;++k)s.limb[k]=s.driver.driveWeights[k]*float(Swing::limitM)*s.driver.unitScale;
        s.abd={s.driver.driveWeights[4].y*float(Swing::limitM)*s.scale,s.driver.driveWeights[4].z*float(Swing::limitM)*s.scale,s.driver.driveWeights[4].x*float(Swing::limitM)*s.scale,s.driver.chestWeight*float(Swing::limitM)*s.scale};
    }else {s.limb={};s.abd={};}
    snapshotSkinPalette(s.slots,palette,s.palette);
    for(auto& e:s.meshes)if(auto q=e.object.lock()){
        if(q->transform){const auto& source=body->transform->getFinal();const auto& dest=q->transform->getFinal();bool different=false;for(int r=0;r<4;++r)for(int c=0;c<4;++c)if(source.m[r][c]!=dest.m[r][c])different=true;if(different){*q->transform=*body->transform;q->transform->markDirty();s.changed=true;}}
        for(auto& sh:q->geometry->shapes){float w=sh.weight;const auto& name=sh.name;
            if(name.rfind("__anat_effort_",0)==0){const unsigned k=unsigned(name.back()-'0');w=k?s.coeff[k-1]:.12f;}
            else if(name.rfind("__anat_swing_",0)==0){const unsigned k=unsigned(name[name.size()-3]-'0'),axis=unsigned(name.back()-'0');w=s.limb[k][int(axis)]/(float(Swing::limitM)*s.driver.unitScale);}
            else if(name.rfind("__anat_abd_",0)==0){w=s.abd[unsigned(name.back()-'0')]/(float(Swing::limitM)*s.scale);}
            if(std::abs(w)<1e-7f)w=0.f;if(sh.weight!=w){sh.weight=w;s.changed=true;}}
    }return s.changed;
}
inline bool evaluate(const Model& m,const Matrix4x4& world,float dt,const std::vector<Matrix4x4>& palette,const PhysicalAnimation::SecondaryPlaybackClock* clock=nullptr){std::lock_guard<std::mutex> l(guard);auto it=states.find(m.importName);return it!=states.end()&&fits(it->second,m)&&update(it->second,m,world,dt,palette,clock);}
inline void report(const Model& m,const State& s,Json& out,bool samples){
    const bool loaded=s.config.quality=="cinematic"&&!s.meshes.empty()&&!s.invalidRig;out={{"pose_source",m.rigPoseSource},{"quality",s.config.quality},{"view",s.config.view},{"effort_multiplier",s.config.multiplier},{"swing",{{"enabled",s.config.swing},{"amount",s.config.amount}}},{"loaded",loaded},{"asset_bytes",s.assetBytes},{"shape_delta_bytes",s.shapeBytes},{"asset_path",s.assetPath},{"species",s.species},{"body_scale",s.scale},{"effort",s.effort},{"effort_loads",s.loads},{"effort_coefficients",s.coeff},{"abdominal_channels",s.abd},{"rig_changed",s.invalidRig||(loaded&&m.rigRevision!=s.revision)}};
    if(!s.lastError.empty()){out["last_error"]=s.lastError;out["requested_quality"]=s.requestedQuality;}
    out["game_visibility"]=Json::object();for(const auto& [weak,v]:s.savedVisibility)if(auto q=weak.lock())out["game_visibility"][q->nodeName]=v;
    out["swing_bind_weights"]=Json::array();for(const auto& x:s.limb)out["swing_bind_weights"].push_back(vec(x));out["meshes"]=Json::array();size_t vertices=0,triangles=0;
    // Explicit samples synchronize actual flat CPU P/N from this exact reported
    // pose (global indices reconstructed from the validated compact rig slots).
    // This is CPU geometry, never a claim of GPU readback.
    std::vector<Matrix4x4> samplePalette;
    bool fresh=samples&&loaded&&m.rigRevision==s.revision&&!s.palette.empty()&&s.palette.size()==s.slots.size();
    if(samples){out["skin_matrices"]=Json::array();for(const auto& x:s.palette)out["skin_matrices"].push_back(mat(x));out["gpu_readback"]=false;
        if(fresh){samplePalette.resize(size_t(*std::max_element(s.slots.begin(),s.slots.end()))+1,Matrix4x4::identity());for(size_t i=0;i<s.slots.size();++i)samplePalette[s.slots[i]]=s.palette[i];}}
    for(const auto& e:s.meshes)if(auto q=e.object.lock()){
        const size_t n=q->num_vertices();vertices+=n;triangles+=q->num_triangles();Json part={{"name",q->nodeName},{"part",e.part},{"vertices",n},{"triangles",q->num_triangles()},{"visible",q->visible}};
        if(samples&&fresh&&q->geometry&&q->transform){
            RTPERF_FRAME_SCOPE("anim.authoring.cpu_demand");
            RigAuthoring::forgetDeferredCpuMesh(*q);
            if(q->applySkinning(samplePalette))g_cpu_bvh_stale=true;
            const auto world=q->transform->getFinal();part["transform"]=mat(world);part["sample_indices"]=Json::array();part["sample_world_positions"]=Json::array();part["sample_bind_positions"]=Json::array();const auto* p=q->geometry->get_positions();const auto* bind=q->geometry->get_positions_orig();const size_t count=std::min(size_t(257),n);for(size_t k=0;k<count;++k){const size_t i=count>1?k*(n-1)/(count-1):0;part["sample_indices"].push_back(i);part["sample_world_positions"].push_back(vec(world.transform_point(p[i])));part["sample_bind_positions"].push_back(vec(bind[i]));}}
        if(samples&&(!q->geometry||!q->transform))fresh=false;
        out["meshes"].push_back(std::move(part));}
    if(samples){out["cpu_samples_fresh"]=fresh;out["sample_source"]=fresh?"cpu_geometry_on_demand":"cpu_geometry_unavailable";}
    out["vertices"]=vertices;out["triangles"]=triangles;
}
} // namespace Runtime
void publishRestSkinPalette(const SceneData& scene,const std::string& character,
                            const std::vector<Matrix4x4>& skin) {
    using namespace Runtime;
    std::lock_guard<std::mutex> lock(guard);
    auto it=states.find(character);
    if(it==states.end())return;
    const auto* m=model(scene,character);
    auto& s=it->second;
    if(!m||!fits(s,*m)||s.config.quality!="cinematic")return;
    if(s.invalidRig||s.revision!=m->rigRevision){s.palette.clear();return;}
    snapshotSkinPalette(s.slots,skin,s.palette);
}
bool get(const SceneData& scene,const std::string& character,nlohmann::json& out,std::string& error,bool samples){using namespace Runtime;std::lock_guard<std::mutex> l(guard);const auto* m=model(scene,character);if(!m){error="unknown_character";return false;}auto it=states.find(character);if(it==states.end()||!fits(it->second,*m)){State s;report(*m,s,out,samples);}else report(*m,it->second,out,samples);out["timeline_frame"]=scene.timeline.current_frame;const auto cpu=RigAuthoring::authoringCpuSkinStats(scene,character);out["cpu_skin_visible_meshes"]=cpu.visible;out["cpu_skin_hidden_meshes"]=cpu.hidden;out["cpu_skin_deferred_meshes"]=cpu.deferred;out["cpu_skin_updated_meshes"]=cpu.updated;return true;}
bool set(SceneData& scene,const std::string& character,const nlohmann::json& patch,nlohmann::json& out,std::string& error){using namespace Runtime;std::lock_guard<std::mutex> l(guard);auto* m=model(scene,character);if(!m){error="unknown_character";return false;}auto it=states.find(character);const bool stale=it!=states.end()&&!fits(it->second,*m);Settings q=it==states.end()||stale?Settings{}:it->second.config;if(!parse(patch,q,error))return false;if(stale){detach(scene,*m,it->second);states.erase(it);it=states.end();}
    const bool was=it!=states.end()&&it->second.config.quality=="cinematic";bool rebuild=false;
    if(was&&q.quality=="cinematic"&&it->second.invalidRig){error=it->second.lastError;return false;}
    try{if(q.quality=="cinematic"&&!was){
            const bool created=it==states.end();if(created)it=states.try_emplace(character).first;
            State next;next.owner=m->animator;next.revision=m->rigRevision;next.config=q;
            try{if(!stage(scene,*m,next,error)){if(created)states.erase(it);return false;}}
            catch(...){detach(scene,*m,next);if(created)states.erase(it);throw;}
            it->second=std::move(next);rebuild=true;}
        else if(was&&q.quality=="game"){detach(scene,*m,it->second);it->second.config=q;rebuild=true;}
        else if(it==states.end()){State next;next.owner=m->animator;next.revision=m->rigRevision;next.config=q;states.emplace(character,std::move(next));}
        else{const bool toggle=it->second.config.swing!=q.swing;const bool viewChanged=it->second.config.view!=q.view;it->second.config=q;if(toggle){it->second.driver.samples=0;it->second.driver.mass={};it->second.driver.followY=it->second.driver.followZ=it->second.driver.breathFollow=it->second.driver.chestFollow=0.;}if(was&&viewChanged)rebuild=view(it->second);}
        auto& s=states.at(character);s.lastError.clear();s.requestedQuality.clear();if(was&&s.config.quality=="cinematic")seed(scene,*m,s,false);
        report(*m,s,out,false);out["rebuild_geometry"]=rebuild;return true;
    }catch(const std::exception& e){error=std::string("cinematic_anatomy_runtime_error: ")+e.what();return false;}}
void clear(){std::lock_guard<std::mutex> l(Runtime::guard);Runtime::states.clear();}
void recordRestoreError(const SceneData& scene,const std::string& name,const std::string& quality,const std::string& error){using namespace Runtime;std::lock_guard<std::mutex> l(guard);if(const auto* m=model(scene,name)){auto& s=states[name];s.owner=m->animator;s.revision=m->rigRevision;s.lastError=error;s.requestedQuality=quality;}}
} // namespace CinematicAnatomy
