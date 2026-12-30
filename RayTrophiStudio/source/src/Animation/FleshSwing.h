#pragma once
// Private to PhysicalAnimation.cpp. Runtime-only morph bases use the existing
// CPU and Vulkan shape accumulation (same vertex/index ABI; no extra shader).
#include "FleshSwingMath.h"
#include "DNA/ShapeStaticRevision.h"
#include "SecondaryPlaybackClock.h"
#include "Animation/BodyCage.h"
#include <cctype>
#include <unordered_set>
#include "scene_data.h"
#include "TriangleMesh.h"
#include "AnimationController.h"
#include "Transform.h"
#include <array>
#include <cmath>
#include <unordered_map>
#include <limits>

namespace PhysicalAnimation::FleshSwing {
using Model=SceneData::ImportedModelContext;
using Json=nlohmann::json;
using FleshSwingMath::count;
inline constexpr const char* kind="flesh_swing_runtime";
inline constexpr double limitM=.035;
inline constexpr std::array<const char*,count> labels{"left_front","right_front","left_hind","right_hind","belly"};
struct Settings { bool enabled=false, bellyHzOverride=false, bellyDampOverride=false; double amount=1.; std::array<double,count> hz=FleshSwingMath::frequency, damp=FleshSwingMath::damping; };
struct State {
    Settings settings;
    std::weak_ptr<AnimationController> owner;
    std::weak_ptr<TriangleMesh> mesh;
    std::weak_ptr<DNA::GeometryDetail> geometry;
    uint64_t revision=0; size_t vertexCount=0;
    std::array<std::string,count> anchor;
    std::array<std::string,4> tips;
    std::array<unsigned,count> paletteIndex{};
    std::array<float,4> restTipY{};
    std::array<FleshSwingMath::Mass,count> mass{};
    std::array<Vec3,count> prior{},velocity{};
    std::array<float,4> priorTipY{},priorDown{};
    std::array<bool,4> low{};
    std::array<size_t,count> affected{};
    float unitScale=1.f, bodyScale=1.f; int samples=0; bool changed=false;
    FleshSwingMath::Abdomen abdomen;
    double followY=0,followZ=0,breathFollow=0,chestFollow=0,breathPhase=0,stridePeriod=0,sinceTouch=0;
    bool trackingTouch=false; std::array<Vec3,count> driveWeights{}; float chestWeight=0; size_t chestVertices=0; std::array<double,3> bindFluxResidual{};
};
inline std::unordered_map<std::string,State> states; // PhysicalAnimation guard owns it.
inline Vec3 orig(const Matrix4x4& m){return {m.m[0][3],m.m[1][3],m.m[2][3]};}
inline bool finiteV(Vec3 x){return std::isfinite(x.x)&&std::isfinite(x.y)&&std::isfinite(x.z);}
inline FleshSwingMath::V ar(Vec3 x){return {x.x,x.y,x.z};}
inline Vec3 vec(FleshSwingMath::V a){return {float(a[0]),float(a[1]),float(a[2])};}
inline float ease(float x){x=std::clamp(x,0.f,1.f);return x*x*(3.f-2.f*x);}
inline bool runtimeShape(const DNA::MeshShape& s){return s.kind==kind;}
inline std::string shapeName(size_t region,size_t axis){return std::string("__flesh_swing_")+labels[region]+"_"+std::to_string(axis);}
inline bool remove(State& s){
    auto g=s.geometry.lock(); if(!g)return false;
    const size_t before=g->shapes.size();
    g->shapes.erase(std::remove_if(g->shapes.begin(),g->shapes.end(),runtimeShape),g->shapes.end());
    if(g->shapes.size()!=before){ g->last_skinned_pose_hash=0; DNA::markShapeStaticChanged(); return true; } return false;
}
inline bool fits(const Model& m,const State& s){
    return s.owner.lock()==m.animator&&m.rigRevision==s.revision;
}
inline void release(const std::string& n){auto i=states.find(n);if(i!=states.end()){remove(i->second);states.erase(i);}}
inline void clear(){for(auto& [n,s]:states) remove(s);states.clear();}
inline bool changed(const std::string& n){auto i=states.find(n);return i!=states.end()&&i->second.changed;}
inline std::string role(const Model& m,const std::string& r){for(const auto& x:m.rigAnatomy.roles)if(x.role==r)return x.bone;return {};}
inline float segment(Vec3 p,Vec3 a,Vec3 b){const Vec3 d=b-a;const float l=d.length_squared();const float t=l>1e-12f?std::clamp((p-a).dot(d)/l,0.f,1.f):0.f;return (p-a-d*t).length();}
// Body-specific profile; solver does not hard-code a species or anatomy shape.
inline bool loadAbdomen(const Model& model,FleshSwingMath::Abdomen& q,std::string& error){
    for(const auto& body:RigBody::definitions()) {
        if(body.value("rig",std::string())!=model.rigTemplateId||!body.contains("abdominal_motion"))continue;
        const auto& j=body["abdominal_motion"];if(!j.is_object()){error="invalid_abdominal_profile";return false;}
        auto scalar=[&](const char* k,double& v,double lo,double hi){if(!j.contains(k)||!j[k].is_number())return false;v=j[k].get<double>();return std::isfinite(v)&&v>=lo&&v<=hi;};
        auto triple=[&](const char* k,FleshSwingMath::V& v,bool radius){if(!j.contains(k)||!j[k].is_array()||j[k].size()!=3)return false;for(size_t i=0;i<3;++i){if(!j[k][i].is_number())return false;v[i]=j[k][i].get<double>();if(!std::isfinite(v[i])||(radius&&v[i]<=0.))return false;}return true;};
        if(!triple("center_m",q.center,false)||!triple("radii_m",q.radii,true)||!triple("chest_center_m",q.chestCenter,false)||!triple("chest_radii_m",q.chestRadii,true)||
           !scalar("hz",q.hz,.5,20.)||!scalar("damping",q.damp,.01,.95)||!scalar("carry",q.gain,0.,4.)||!scalar("strike",q.strikeShare,0.,0.)||
           !scalar("vertical_limit_m",q.verticalLimit,0.,.04)||!scalar("longitudinal_limit_m",q.longitudinalLimit,0.,.04)||!scalar("skin_follow_tau_s",q.followTau,.001,.5)||
           !scalar("effort_stiffen",q.stiffen,0.,1.)||!scalar("idle_breath_hz",q.idleBreath,.05,4.)||!scalar("walk_breath_hz",q.walkBreath,.05,4.)||
           !scalar("breath_m",q.breathM,0.,.03)||!scalar("chest_sink_m",q.chestM,.01,.03)){error="invalid_abdominal_profile_field";return false;}
        q.enabled=true;return true;
    }
    return true;
}
// Build a general vector basis plus first-order inverse-transpose normal delta.
// Existing GPU shape pass only sees ordinary sparse position/normal deltas.
inline DNA::MeshShape vectorBasis(const DNA::GeometryDetail& g,const Vec3* p,const Vec3* n,const std::vector<Vec3>& f,const std::string& name){
    DNA::MeshShape sh;sh.kind=kind;sh.name=name;std::vector<Vec3> correction(f.size(),Vec3(0.f));std::vector<float> area(f.size());
    for(size_t i=0;i+2<g.indices.size();i+=3){const size_t a=g.indices[i],b=g.indices[i+1],c=g.indices[i+2];const Vec3 norm=(p[b]-p[a]).cross(p[c]-p[a]);const float d=norm.length_squared();if(d<1e-16f)continue;const float w=std::sqrt(d);
        const Vec3 A=norm.cross(p[c]-p[b])*(w/d),B=norm.cross(p[a]-p[c])*(w/d),C=norm.cross(p[b]-p[a])*(w/d);
        const size_t idx[]={a,b,c};for(size_t v:idx){area[v]+=w;correction[v]-=A*n[v].dot(f[a])+B*n[v].dot(f[b])+C*n[v].dot(f[c]);}}
    for(size_t i=0;i<f.size();++i){const Vec3 d=area[i]>1e-12f?correction[i]/area[i]:Vec3(0.f);if(f[i].length_squared()>1e-12f||d.length_squared()>1e-12f)sh.deltas.push_back({uint32_t(i),f[i],d});}
    return sh;
}
inline void appendAbdomenBasis(const DNA::GeometryDetail& g,const Vec3* p,const Vec3* n,const std::vector<float>& limb,const std::vector<float>& trunk,const std::vector<float>& area,State& s,std::vector<DNA::MeshShape>& shapes){
    const size_t size=limb.size(); std::vector<std::array<Vec3,3>> basis(size);std::vector<float> support(size);std::vector<Vec3> chest(size,Vec3(0.f));
    const float scale=s.bodyScale*float(limitM);double denom=0.;std::array<double,3> flux{};
    std::vector<Vec3> fluxNormal(size,Vec3(0.f));
    for(size_t i=0;i+2<g.indices.size();i+=3){const size_t a=g.indices[i],b=g.indices[i+1],c=g.indices[i+2];const Vec3 q=(p[b]-p[a]).cross(p[c]-p[a]);fluxNormal[a]+=q;fluxNormal[b]+=q;fluxNormal[c]+=q;}
    for(auto& v:fluxNormal){const float l=v.length();if(l>1e-15f)v=v/l;}
    for(size_t i=0;i<size;++i){const auto q=FleshSwingMath::abdominalBasis(s.abdomen,ar(p[i]/s.bodyScale),limb[i],trunk[i]);support[i]=float(q.support);denom+=double(area[i])*support[i];
        for(size_t k=0;k<3;++k){basis[i][k]=vec(q.field[k]);flux[k]+=double(area[i])*fluxNormal[i].dot(basis[i][k]);}
        chest[i]=Vec3(0.f,-float(q.chest)*scale,0.f);if(q.chest>1e-5)++s.chestVertices;if(q.support>1e-5)++s.affected[4];}
    // Limb attenuation breaks analytic divergence-free field. Restore zero
    // first-order surface flux on the actual bind mesh using area-weighted support.
    for(size_t k=0;k<3;++k){std::vector<Vec3> f(size,Vec3(0.f));const float correction=denom>1e-12?float(flux[k]/denom):0.f;
        for(size_t i=0;i<size;++i){const Vec3 v=basis[i][k]-fluxNormal[i]*(support[i]*correction);s.bindFluxResidual[k]+=double(area[i])*fluxNormal[i].dot(v);f[i]=v*scale;}
        shapes.push_back(vectorBasis(g,p,n,f,shapeName(4,k)));}
    shapes.push_back(vectorBasis(g,p,n,chest,"__flesh_swing_chest"));
}
inline bool bind(SceneData& scene,const Model& m,State& s,std::string& error,bool driverOnly=false){
    if(!m.animator||m.rigAnatomy.family!="quadruped") {error="swing_requires_quadruped";return false;}
    std::shared_ptr<TriangleMesh> mesh;
    for(const auto& o:scene.world.objects) {auto q=std::dynamic_pointer_cast<TriangleMesh>(o);if(q&&q->nodeName==m.importName+"_Body"&&q->geometry&&q->hasSkinWeights()){mesh=q;break;}}
    if(!mesh){error="swing_body_mesh_missing";return false;}
    auto g=mesh->geometry; const size_t n=g->get_vertex_count();const auto* p=g->get_positions_orig();const auto* normals=g->get_normals_orig();
    if(!n||!p||!normals||g->get_positions_orig_count()<n||g->get_core_attribute_count(DNA::Attr::N_orig)<n||g->skin_weights.size()!=n){error="swing_body_bind_invalid";return false;}
    const auto it=scene.boneData.perModelInverses.find(m.importName);
    const auto inv=it==scene.boneData.perModelInverses.end()?scene.boneData.globalInverseTransform:it->second;
    std::unordered_map<std::string,Vec3> rest;
    for(const auto& node:m.skeletonNodes)rest[node.name]=inv.transform_point(orig(node.globalBindTransform));
    for(size_t i=0;i<count;++i){s.anchor[i]=role(m,i<4?std::string(labels[i])+".upper":"spine.2");if(i<4)s.tips[i]=role(m,std::string(labels[i])+".tip");
        auto slot=scene.boneData.boneNameToIndex.find(s.anchor[i]);if(s.anchor[i].empty()||!rest.count(s.anchor[i])||slot==scene.boneData.boneNameToIndex.end()||(i<4&&(s.tips[i].empty()||!rest.count(s.tips[i])))){error="swing_joint_missing";return false;}
        s.paletteIndex[i]=slot->second;if(i<4)s.restTipY[i]=rest[s.tips[i]].y;
    }
    const auto pelvis=role(m,"pelvis");if(!rest.count(pelvis)){error="swing_pelvis_missing";return false;}
    const float ground=(std::min)({s.restTipY[0],s.restTipY[1],s.restTipY[2],s.restTipY[3]});
    s.unitScale=std::clamp((rest[pelvis].y-ground)/1.36f,.05f,20.f);
    s.bodyScale=std::clamp((rest[pelvis].y-ground)/(1.36f-.012f),.05f,20.f);
    if(!loadAbdomen(m,s.abdomen,error))return false;
    if(s.abdomen.enabled){if(!s.settings.bellyHzOverride)s.settings.hz[4]=s.abdomen.hz;if(!s.settings.bellyDampOverride)s.settings.damp[4]=s.abdomen.damp;}
    if(driverOnly){s.owner=m.animator;s.revision=m.rigRevision;s.mesh=mesh;s.geometry=g;s.vertexCount=n;return true;}
    std::vector<std::pair<Vec3,Vec3>> segments;
    for(const auto& node:m.skeletonNodes)if(rest.count(node.parentName)&&rest.count(node.name))segments.emplace_back(rest[node.parentName],rest[node.name]);
    if(segments.empty()){error="swing_bone_segments_missing";return false;}
    // Classify existing weights, not new bones. Distal/head/ear/eye/tail weights do not swing.
    std::unordered_map<int,int> region;std::unordered_set<int> limbBone;
    for(const auto& r:m.rigAnatomy.roles){auto id=scene.boneData.boneNameToIndex.find(r.bone);if(id==scene.boneData.boneNameToIndex.end())continue;
        int k=-1;for(int l=0;l<4;++l){const std::string base=std::string(labels[l])+".";if(r.role.rfind(base,0)==0){limbBone.insert(int(id->second));const auto suffix=r.role.substr(base.size());if(suffix=="upper"||suffix=="lower"||suffix=="scapula")k=l;break;}}
        if(r.role=="pelvis"||r.role=="chest"||r.role.rfind("spine.",0)==0)k=4;
        region[int(id->second)]=k;
    }
    using Weights=std::array<float,count>; std::vector<Weights> mask(n),gradMask(n); std::vector<float> tissue(n),limb(n),trunk(n);
    for(size_t i=0;i<n;++i){if(!finiteV(p[i])){error="swing_nonfinite_vertex";return false;}float depth=std::numeric_limits<float>::max();for(const auto& e:segments)depth=(std::min)(depth,segment(p[i],e.first,e.second));
        tissue[i]=std::clamp((depth/s.unitScale-.022f)/.11f,0.f,1.f);
        for(const auto& w:g->skin_weights[i]){auto k=region.find(w.first);if(k!=region.end()&&k->second>=0&&w.second>0)mask[i][size_t(k->second)]+=w.second*tissue[i];if(w.second>0){if(limbBone.count(w.first))limb[i]+=w.second;if(k!=region.end()&&k->second==4)trunk[i]+=w.second;}}
        // Belly restricted below the trunk spine; fade toward hard dorsal skin.
        mask[i][4]*=ease((rest[s.anchor[4]].y-p[i].y)/(.22f*s.unitScale));
    }
    // Two bounded smoothing passes over the indexed surface. No per-frame bone/vertex work here.
    std::vector<size_t> deg(n);for(size_t i=0;i+2<g->indices.size();i+=3){auto a=g->indices[i],b=g->indices[i+1],c=g->indices[i+2];if(a>=n||b>=n||c>=n){error="swing_index_invalid";return false;}deg[a]+=2;deg[b]+=2;deg[c]+=2;}
    for(int pass=0;pass<2;++pass){std::fill(gradMask.begin(),gradMask.end(),Weights{});for(size_t i=0;i+2<g->indices.size();i+=3){const size_t ids[]={g->indices[i],g->indices[i+1],g->indices[i+2]};for(int v=0;v<3;++v)for(size_t k=0;k<count;++k)gradMask[ids[v]][k]+=mask[ids[(v+1)%3]][k]+mask[ids[(v+2)%3]][k];}
        for(size_t i=0;i<n;++i){float old=0;for(float w:mask[i])old+=w;if(old<=1e-5f)continue;for(size_t k=0;k<count;++k)if(deg[i])mask[i][k]=.5f*mask[i][k]+.5f*gradMask[i][k]/float(deg[i]);}}
    // Analytic first-order normal correction for a scalar skin field.
    std::vector<std::array<Vec3,count>> grad(n);std::vector<float> area(n,0.f);
    for(auto& q:grad)for(auto& v:q)v=Vec3(0.f);
    for(size_t i=0;i+2<g->indices.size();i+=3){const size_t a=g->indices[i],b=g->indices[i+1],c=g->indices[i+2];const Vec3 nn=(p[b]-p[a]).cross(p[c]-p[a]);const float d=nn.length_squared();if(d<1e-16f)continue;const float w=std::sqrt(d);area[a]+=w;area[b]+=w;area[c]+=w;
        for(size_t k=0;k<count;++k){const Vec3 t=(nn.cross(p[c]-p[b])*mask[a][k]+nn.cross(p[a]-p[c])*mask[b][k]+nn.cross(p[b]-p[a])*mask[c][k])*(w/d);grad[a][k]+=t;grad[b][k]+=t;grad[c][k]+=t;}}
    std::vector<DNA::MeshShape> shapes;shapes.reserve(count*3+1);s.affected={};
    for(size_t k=0;k<count;++k){if(k==4&&s.abdomen.enabled)continue;for(size_t v=0;v<n;++v)if(mask[v][k]>1e-5f)++s.affected[k];
        for(size_t axis=0;axis<3;++axis){DNA::MeshShape sh;sh.name=shapeName(k,axis);sh.kind=kind;sh.deltas.reserve(s.affected[k]);
            Vec3 d(0.f);d[int(axis)]=float(limitM)*s.unitScale;
            for(size_t v=0;v<n;++v){const float w=mask[v][k];if(w<=1e-5f)continue;const Vec3 correction=area[v]>1e-12f?grad[v][k]*(-normals[v].dot(d)/area[v]):Vec3(0.f);sh.deltas.push_back({uint32_t(v),d*w,correction});}
            shapes.push_back(std::move(sh));}}
    if(s.abdomen.enabled)appendAbdomenBasis(*g,p,normals,limb,trunk,area,s,shapes);
    if(std::none_of(s.affected.begin(),s.affected.end(),[](size_t n){return n>0;})){error="swing_empty_skin_mask";return false;}
    g->shapes.erase(std::remove_if(g->shapes.begin(),g->shapes.end(),runtimeShape),g->shapes.end());
    for(auto& sh:shapes)g->shapes.push_back(std::move(sh));g->last_skinned_pose_hash=0;DNA::markShapeStaticChanged();
    s.owner=m.animator;s.revision=m.rigRevision;s.mesh=mesh;s.geometry=g;s.vertexCount=n;return true;
}
inline bool parse(const Json& p,Settings& q,std::string& error){
    if(!p.is_object()){error="invalid_swing_settings";return false;}
    auto value=[&](const Json& obj,const char* key,double& out,double lo,double hi){if(!obj.contains(key))return true;if(!obj[key].is_number())return false;const double x=obj[key].get<double>();if(!std::isfinite(x)||x<lo||x>hi)return false;out=x;return true;};
    if(p.contains("enabled")){if(!p["enabled"].is_boolean()){error="invalid_swing_enabled";return false;}q.enabled=p["enabled"].get<bool>();}
    if(!value(p,"amount",q.amount,0.,2.)){error="invalid_swing_amount";return false;}
    if(p.contains("regions")){const auto& regions=p["regions"];if(!regions.is_object()){error="invalid_swing_regions";return false;}
        for(auto i=regions.begin();i!=regions.end();++i){const auto found=std::find_if(labels.begin(),labels.end(),[&](const char* s){return i.key()==s;});if(found==labels.end()||!i.value().is_object()){error="unknown_swing_region";return false;}const size_t k=size_t(found-labels.begin());if(!value(i.value(),"frequency",q.hz[k],.5,20.)||!value(i.value(),"damping",q.damp[k],.01,.95)){error="invalid_swing_region_settings";return false;}if(k==4){if(i.value().contains("frequency"))q.bellyHzOverride=true;if(i.value().contains("damping"))q.bellyDampOverride=true;}}}
    return true;
}
inline bool configure(SceneData& scene,const Model& model,const Json& p,Json& output,std::string& error){
    auto i=states.find(model.importName); if(i!=states.end()&&!fits(model,i->second)){remove(i->second);states.erase(i);i=states.end();}
    State* old=i==states.end()?nullptr:&i->second;Settings q=old?old->settings:Settings{};if(!parse(p,q,error))return false;
    bool rebound=false;
    if(q.enabled&&(!old||!old->settings.enabled||old->geometry.expired())){State next;next.settings=q;if(!bind(scene,model,next,error))return false;states[model.importName]=std::move(next);rebound=true;}
    else if(old){if(old->settings.enabled&&!q.enabled)rebound=remove(*old);if(old->settings.enabled!=q.enabled){old->samples=0;old->mass={};}old->settings=q;}
    else {State next;next.settings=q;next.owner=model.animator;next.revision=model.rigRevision;states[model.importName]=std::move(next);}
    State& st=states.at(model.importName);Json reg=Json::object();for(size_t k=0;k<count;++k)reg[labels[k]]={{"frequency",st.settings.hz[k]},{"damping",st.settings.damp[k]},{"masked_vertices",st.affected[k]}};
    output={{"enabled",st.settings.enabled},{"amount",st.settings.amount},{"regions",reg},{"rebind_geometry",rebound},{"confidence","estimate"},{"abdominal_mass",st.abdomen.enabled},{"chest_vertices",st.chestVertices},{"bind_flux_residual",st.bindFluxResidual}};return true;
}
inline bool evaluateState(const Model& model,const Matrix4x4& world,float dt,const std::vector<Matrix4x4>& palette,State& s,bool driverOnly=false,const SecondaryPlaybackClock* clock=nullptr){
    s.changed=false;
    if(!fits(model,s)){if(!driverOnly)s.changed=remove(s);return s.changed;}
    if(!s.settings.enabled)return false;auto mesh=s.mesh.lock();auto g=s.geometry.lock();if(!mesh||!g||mesh->geometry!=g||g->get_vertex_count()!=s.vertexCount){if(!driverOnly)s.changed=remove(s);s.settings.enabled=false;return s.changed;}
    if(!mesh->transform||!model.animator||model.rigJointGlobals.empty())return false;
    const bool running=(clock||!model.animator->isPaused())&&std::isfinite(dt)&&dt>1e-6f;
    std::array<Vec3,count> anchors;std::array<float,4> tipY;std::array<bool,4> contact;
    const float worldScale=world.transform_vector(Vec3(0.f,1.f,0.f)).length();
    if(!(worldScale>1e-6f&&std::isfinite(worldScale)))return false;
    for(size_t k=0;k<count;++k){auto a=model.rigJointGlobals.find(s.anchor[k]);if(a==model.rigJointGlobals.end())return false;anchors[k]=world.transform_point(orig(a->second));if(!finiteV(anchors[k]))return false;}
    const auto wInv=mesh->transform->getFinal().inverse(); // posed mesh space from world
    for(size_t k=0;k<4;++k){auto a=model.rigJointGlobals.find(s.tips[k]);if(a==model.rigJointGlobals.end())return false;const auto tip=world.transform_point(orig(a->second));if(!finiteV(tip))return false;tipY[k]=tip.y;contact[k]=wInv.transform_point(tip).y<=s.restTipY[k]+.012f*s.unitScale;}
    bool discontinuity=s.samples==0||(!clock&&dt>.1f);
    if(running&&!discontinuity)for(size_t k=0;k<count;++k)if((anchors[k]-s.prior[k]).length()>.6f*s.unitScale*worldScale)discontinuity=true;
    const bool strideTouch=contact[2]&&!s.low[2]&&(!clock||!clock->rebase);
    if(clock&&clock->rebase){s.samples=1;s.prior=anchors;s.velocity={};s.priorTipY=tipY;s.low=contact;s.priorDown={};}
    if(running){if(discontinuity){if(!clock){s.mass={};s.followY=s.followZ=s.breathFollow=0;s.breathPhase=s.stridePeriod=s.sinceTouch=0;s.trackingTouch=false;s.chestFollow=0.;}s.samples=1;s.prior=anchors;s.priorTipY=tipY;s.low=contact;s.priorDown={};}
        else{for(size_t k=0;k<4;++k){const double down=(s.priorTipY[k]-tipY[k])/dt;
                if(contact[k]&&!s.low[k])FleshSwingMath::strike(s.mass,k,(std::max)({0.,down,double(s.priorDown[k])}),s.abdomen.enabled?0.:.16);
                s.priorDown[k]=float(down);s.low[k]=contact[k];s.priorTipY[k]=tipY[k];}
            for(size_t k=0;k<count;++k){const Vec3 v=(anchors[k]-s.prior[k])/dt;const Vec3 accel=s.samples>1?(v-s.velocity[k])/dt:Vec3(0.f);s.prior[k]=anchors[k];s.velocity[k]=v;
                if(k==4&&s.abdomen.enabled){
                    // One abdominal bag in authored reference coordinates; no old translational belly wob or strike.
                    Vec3 local=wInv.transform_vector(accel)/s.bodyScale; // Same model-space Y/Z as reference frames.
                    local.x=0;FleshSwingMath::advanceSpan(s.mass[k],ar(local),dt,s.settings.hz[k],s.settings.damp[k],s.abdomen.gain,clock!=nullptr);
                }else FleshSwingMath::advanceSpan(s.mass[k],ar(accel),dt,s.settings.hz[k],s.settings.damp[k],FleshSwingMath::carry[k],clock!=nullptr);}s.samples=2;}}
    if(s.abdomen.enabled&&running){
        std::string clip=clock?std::string(clock->clip):model.animator->getCurrentClipName();std::transform(clip.begin(),clip.end(),clip.begin(),[](unsigned char c){return char(std::tolower(c));});
        const bool sprint=clip.find("sprint")!=std::string::npos,gallop=clip.find("gallop")!=std::string::npos,walk=clip.find("walk")!=std::string::npos,trot=clip.find("trot")!=std::string::npos;
        const bool idle=clip.empty()||clip.find("idle")!=std::string::npos;
        const double effort=sprint?1.:gallop?.8:trot?.5:idle?0.:.25;const double retain=1.-s.abdomen.stiffen*effort;
        s.followY=FleshSwingMath::follow(s.followY,retain*FleshSwingMath::signedBound(s.mass[4].x[1],s.abdomen.verticalLimit),dt,s.abdomen.followTau);
        s.followZ=FleshSwingMath::follow(s.followZ,retain*FleshSwingMath::signedBound(s.mass[4].x[2],s.abdomen.longitudinalLimit),dt,s.abdomen.followTau);
        s.chestFollow=FleshSwingMath::follow(s.chestFollow,s.abdomen.chestM*.5*(double(contact[0])+double(contact[1])),dt,s.abdomen.followTau);
        if(sprint||gallop){
            // One breath/stride. Authored gait clip phase is initial lock;
            // observed left hind landing intervals maintain it for repeated cycles.
            s.sinceTouch+=dt;
            if(strideTouch){if(s.trackingTouch&&s.sinceTouch>.15&&s.sinceTouch<1.5)s.stridePeriod=s.sinceTouch;s.trackingTouch=true;s.sinceTouch=0.;if(s.stridePeriod>0.)s.breathPhase=0.;}
            if(s.stridePeriod>0.)s.breathPhase=std::fmod(s.breathPhase+dt/s.stridePeriod,1.);
            else s.breathPhase=clock?clock->phase:model.animator->getNormalizedTime();
        }else{s.stridePeriod=s.sinceTouch=0.;s.trackingTouch=false;s.breathPhase=std::fmod(s.breathPhase+dt*(idle?s.abdomen.idleBreath:s.abdomen.walkBreath),1.);}
        s.breathFollow=s.abdomen.breathM*std::sin(6.283185307179586*s.breathPhase);
    }
    // Four original limb offsets; abdomen has its own three conservative
    // vector basis weights plus chest sag, instead of a second belly wobble.
    std::array<Vec3,count> weights;
    for(size_t k=0;k<count;++k){
        if(k==4&&s.abdomen.enabled){weights[k]=Vec3(float(s.breathFollow),float(s.followY),float(s.followZ))*float(s.settings.amount/limitM);continue;}
        const double lim=limitM*s.unitScale*worldScale;auto offset=vec(FleshSwingMath::bound(s.mass[k].x,lim))*float(s.settings.amount);if(offset.length()<1e-7f)offset=Vec3(0.f);
        Vec3 bind(0.f);if(s.paletteIndex[k]<palette.size())bind=palette[s.paletteIndex[k]].inverse().transform_vector(wInv.transform_vector(offset));
        if(!finiteV(bind))bind=Vec3(0.f);weights[k]=bind/(float(limitM)*s.unitScale);}
    s.driveWeights=weights;s.chestWeight=float(s.chestFollow*s.settings.amount/limitM);
    if(driverOnly)return true;
    auto setWeight=[&](DNA::MeshShape& shape,float w){if(std::abs(w)<1e-6f)w=0;if(shape.weight!=w){shape.weight=w;s.changed=true;}};
    for(auto& shape:g->shapes)if(runtimeShape(shape)){
        if(s.abdomen.enabled&&shape.name=="__flesh_swing_chest"){setWeight(shape,float(s.chestFollow*s.settings.amount/limitM));continue;}
        for(size_t k=0;k<count;++k)for(size_t axis=0;axis<3;++axis)if(shape.name==shapeName(k,axis))setWeight(shape,weights[k][int(axis)]);
    }
    return s.changed;
}
inline bool evaluate(const Model& model,const Matrix4x4& world,float dt,const std::vector<Matrix4x4>& palette,const SecondaryPlaybackClock* clock=nullptr){
    auto i=states.find(model.importName);return i!=states.end()&&evaluateState(model,world,dt,palette,i->second,false,clock);
}
} // namespace PhysicalAnimation::FleshSwing
