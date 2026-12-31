/*
 * RayTrophi Studio - deterministic hair/groom scripting facade (Faz 5.4a)
 */

#include "RtApiInternal.h"
#include "Api/RtApiHairLighting.h"
#include "Api/RtApiHairMaterial.h"
#include "HairMaterialEdit.h"
#include "../Hair/HairCinematicLighting.h"
#include "../Hair/HairGroomEdit.h"
#include "../Hair/HairGuideDynamicsRuntime.h"
#include "Hair/BodyMane.h"
#include "Hair/HairSystem.h"
#include "ProjectManager.h"
#include "Renderer.h"
#include "SceneHistory.h"
#include "Triangle.h"
#include "TriangleMesh.h"
#include <algorithm>
#include <optional>
#include "Api/RtApiMeshTools.h"

namespace rtapi {
namespace {

HairSettings fromCore(const Hair::HairGenerationParams& p) {
    HairSettings s;
    s.guide_count = p.guideCount; s.children_per_guide = p.interpolatedPerGuide;
    s.points_per_strand = p.pointsPerStrand; s.length = p.length;
    s.length_variation = p.lengthVariation; s.root_radius = p.rootRadius;
    s.tip_radius = p.tipRadius; s.clumpiness = p.clumpiness;
    s.child_radius = p.childRadius; s.curl_frequency = p.curlFrequency;
    s.curl_radius = p.curlRadius; s.wave_frequency = p.waveFrequency;
    s.wave_amplitude = p.waveAmplitude; s.frizz = p.frizz;
    s.roughness = p.roughness; s.gravity = p.gravity;
    s.force_influence = p.forceInfluence; s.use_dynamics = p.useDynamics;
    s.physics_damping = p.physicsDamping; s.physics_stiffness = p.physicsStiffness;
    s.physics_mass = p.physicsMass; s.use_tangent_shading = p.useTangentShading;
    s.use_bspline = p.useBSpline; s.subdivisions = p.subdivisions;
    s.use_mesh_map = p.useMeshMap; s.lift = p.lift;
    return s;
}

Hair::HairGenerationParams toCore(const HairSettings& s) {
    Hair::HairGenerationParams p;
    p.guideCount = s.guide_count; p.interpolatedPerGuide = s.children_per_guide;
    p.pointsPerStrand = s.points_per_strand; p.length = s.length;
    p.lengthVariation = s.length_variation; p.rootRadius = s.root_radius;
    p.tipRadius = s.tip_radius; p.clumpiness = s.clumpiness;
    p.childRadius = s.child_radius; p.curlFrequency = s.curl_frequency;
    p.curlRadius = s.curl_radius; p.waveFrequency = s.wave_frequency;
    p.waveAmplitude = s.wave_amplitude; p.frizz = s.frizz;
    p.roughness = s.roughness; p.gravity = s.gravity;
    p.forceInfluence = s.force_influence; p.useDynamics = s.use_dynamics;
    p.physicsDamping = s.physics_damping; p.physicsStiffness = s.physics_stiffness;
    p.physicsMass = s.physics_mass; p.useTangentShading = s.use_tangent_shading;
    p.useBSpline = s.use_bspline; p.subdivisions = s.subdivisions;
    p.useMeshMap = s.use_mesh_map; p.lift = s.lift;
    return p;
}

Result validate(const HairSettings& s) {
    if (s.points_per_strand < 2 || s.points_per_strand > 64)
        return Result::fail("hair points_per_strand must be between 2 and 64");
    if (!std::isfinite(s.length) || s.length <= 0.0f) return Result::fail("hair length must be finite and greater than zero");
    if (!std::isfinite(s.length_variation) || s.length_variation<0.f || s.length_variation>1.f)
        return Result::fail("hair length_variation must be between 0 and 1");
    if (!std::isfinite(s.root_radius)||!std::isfinite(s.tip_radius)||s.root_radius < 0.0f || s.tip_radius < 0.0f)
        return Result::fail("hair radii cannot be negative");
    if (s.subdivisions > 8) return Result::fail("hair subdivisions must be between 0 and 8");
    if (!std::isfinite(s.lift) || s.lift < 0.0f || s.lift > 1.0f)
        return Result::fail("hair lift must be between 0 and 1");
    return Result::success();
}

HairGroomInfo describe(const Hair::HairGroom& groom) {
    HairGroomInfo info;
    info.name = groom.name; info.bound_mesh = groom.boundMeshName;
    info.guide_count = groom.guides.size();
    size_t guidePoints = 0;
    for (const auto& strand : groom.guides) guidePoints += strand.points.size();
    if (groom.interpolated.empty() && groom.params.interpolatedPerGuide > 0) {
        info.child_count = groom.guides.size() * static_cast<size_t>(groom.params.interpolatedPerGuide);
        info.point_count = guidePoints * (1u + static_cast<size_t>(groom.params.interpolatedPerGuide));
    } else {
        info.child_count = groom.interpolated.size();
        info.point_count = guidePoints;
        for (const auto& strand : groom.interpolated) info.point_count += strand.points.size();
    }
    info.material = groom.materialName; info.visible = groom.isVisible;
    info.dirty = groom.isDirty; info.settings = fromCore(groom.params);
    return info;
}

std::vector<std::shared_ptr<Triangle>> meshTriangles(UIContext& ctx, const std::string& mesh_name) {
    std::vector<std::shared_ptr<Triangle>> triangles;
    for (const auto& object : ctx.scene.world.objects) {
        if (auto tri = std::dynamic_pointer_cast<Triangle>(object)) {
            if (tri->getNodeName() == mesh_name) triangles.push_back(tri);
        } else if (auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object)) {
            if (mesh->nodeName == mesh_name && mesh->geometry) {
                triangles.reserve(triangles.size() + mesh->num_triangles());
                for (size_t i = 0; i < mesh->num_triangles(); ++i)
                    triangles.push_back(std::make_shared<Triangle>(mesh, static_cast<uint32_t>(i)));
            }
        }
    }
    return triangles;
}

std::string uniqueName(Hair::HairSystem& system, const std::string& requested) {
    const std::string base = requested.empty() ? "HairGroom" : requested;
    std::string candidate = base;
    for (int suffix = 1; system.exists(candidate); ++suffix)
        candidate = base + "_" + std::to_string(suffix);
    return candidate;
}

void syncHairRenderer(UIContext& ctx) {
    auto& renderer = ctx.renderer;
    renderer.getHairSystem().buildBVH(!renderer.hideInterpolatedHair);
    renderer.uploadHairToGPU();
    renderer.resetCPUAccumulation();
}

void syncHairRenderer() {
    if (g_ctx) syncHairRenderer(*g_ctx);
}

class HairGroomCommand final : public SceneCommand {
  public:
    HairGroomCommand(std::optional<Hair::HairGroom> before,
                     std::optional<Hair::HairGroom> after,
                     std::string description)
        : before_(std::move(before)),
          after_(std::move(after)),
          description_(std::move(description)) {
        if(g_ctx){
            const auto& system=g_ctx->renderer.getHairSystem();
            if(before_)beforeLighting_=Hair::CinematicLighting::get(system,before_->name);
            if(after_)afterLighting_=Hair::CinematicLighting::get(system,after_->name);
        }
    }

    void execute(UIContext& ctx) override { apply(ctx, after_, before_, afterLighting_); }
    void undo(UIContext& ctx) override { apply(ctx, before_, after_, beforeLighting_); }
    Type getType() const override { return Type::Heavy; }
    std::string getDescription() const override { return description_; }

  private:
    static void apply(UIContext& ctx,
                      const std::optional<Hair::HairGroom>& target,
                      const std::optional<Hair::HairGroom>& previous,unsigned lighting) {
        auto& system = ctx.renderer.getHairSystem();
        if (previous.has_value() && system.exists(previous->name)) {
            system.removeGroom(previous->name);
        }
        if (target.has_value()) {
            if (system.exists(target->name)) {
                system.removeGroom(target->name);
            }
            if(system.appendGroom(Hair::HairGroom(*target)))
                Hair::CinematicLighting::set(system,target->name,lighting);
        }
        syncHairRenderer(ctx);
        ProjectManager::getInstance().markModified();
    }

    std::optional<Hair::HairGroom> before_;
    std::optional<Hair::HairGroom> after_;
    std::string description_;
    unsigned beforeLighting_=0,afterLighting_=0;
};

// One history item and one GPU publication for a generated coat + long-groom
// family. Intermediate publications in the old runAtomic loop repeatedly
// resized acceleration/material buffers against in-flight RT traces.
class HairGroomCreateGroupCommand final : public SceneCommand {
public:
    explicit HairGroomCreateGroupCommand(std::vector<Hair::HairGroom> g)
        :grooms_(std::move(g)){
        if(g_ctx){
            const auto& system=g_ctx->renderer.getHairSystem();
            for(const auto& h:grooms_)lighting_.push_back(Hair::CinematicLighting::get(system,h.name));
        }else lighting_.resize(grooms_.size());
    }
    void execute(UIContext& ctx) override {
        auto& system=ctx.renderer.getHairSystem();
        for(size_t i=0;i<grooms_.size();++i){
            const auto& h=grooms_[i];if(system.exists(h.name))system.removeGroom(h.name);
            if(system.appendGroom(Hair::HairGroom(h)))Hair::CinematicLighting::set(system,h.name,lighting_[i]);
        }
        syncHairRenderer(ctx);ProjectManager::getInstance().markModified();
    }
    void undo(UIContext& ctx) override {
        auto& system=ctx.renderer.getHairSystem();
        for(auto i=grooms_.rbegin();i!=grooms_.rend();++i)if(system.exists(i->name))system.removeGroom(i->name);
        syncHairRenderer(ctx);ProjectManager::getInstance().markModified();
    }
    Type getType()const override{return Type::Heavy;}
    std::string getDescription()const override{return "Create hair groom family "+grooms_.front().name;}
private:
    std::vector<Hair::HairGroom> grooms_;
    std::vector<unsigned> lighting_;
};

// Parameter-only command: never remove/reinsert a groom just to toggle visible,
// edit children or physics. Only actual guide shape edits retain guide snapshots.
class HairInPlaceCommand final : public SceneCommand {
public:
    HairInPlaceCommand(const Hair::HairGroom& g,Hair::HairGenerationParams next,bool visible,Hair::GroomEdit::Plan plan)
        : name_(g.name),before_(g.params),after_(next),visibleBefore_(g.isVisible),visibleAfter_(visible),plan_(plan) {
        if(plan_.guides())guidesBefore_=g.guides; // arm rollback before any mutation
    }
    void execute(UIContext& ctx) override {apply(ctx,true);}
    void undo(UIContext& ctx) override {apply(ctx,false);}
    Type getType() const override {return Type::Generic;}
    std::string getDescription() const override {return "Update hair groom "+name_;}
private:
    void apply(UIContext& ctx,bool forward) {
        auto& system=ctx.renderer.getHairSystem();
        auto* g=system.getGroom(name_);if(!g)return;
        g->params=forward?after_:before_;g->isVisible=forward?visibleAfter_:visibleBefore_;
        system.markDirty(name_);
        if(plan_.dynamics||plan_.shape||plan_.length)Hair::GuideDynamics::forget(system,name_);
        if(!captured_&&forward) {
            if(plan_.guides()) {
                Hair::GroomEdit::editGuideDimensions(*g,before_,plan_);
                if(plan_.shape) system.restyleGroom(name_); // use the authored curve as the rest path
                guidesAfter_=g->guides;
            }
            if(!plan_.shape&&(plan_.children||plan_.guides()))Hair::GroomEdit::refreshChildren(system,*g);
            captured_=true;
        } else {
            if(plan_.guides())g->guides=forward?guidesAfter_:guidesBefore_;
            if(plan_.children||plan_.guides())Hair::GroomEdit::refreshChildren(system,*g);
        }
        syncHairRenderer(ctx);
        ctx.start_render=true;
        ProjectManager::getInstance().markModified();
    }
    std::string name_;
    Hair::HairGenerationParams before_,after_;
    bool visibleBefore_,visibleAfter_,captured_=false;
    Hair::GroomEdit::Plan plan_;
    std::vector<Hair::HairStrand> guidesBefore_,guidesAfter_;
};

void applyHairLighting(UIContext& ctx,const std::string& name,unsigned count) {
    auto& system=ctx.renderer.getHairSystem();
    if(!system.exists(name))return;
    Hair::CinematicLighting::set(system,name,count);
    // The material-only path now matches the active backend's actual slot IDs.
    ctx.renderer.setHairMaterial(ctx.renderer.getHairMaterial());
    ctx.start_render=true;
    ProjectManager::getInstance().markModified();
}
class HairLightingCommand final : public SceneCommand {
public:
    HairLightingCommand(std::string name,unsigned oldValue,unsigned nextValue)
        : name_(std::move(name)),old_(oldValue),next_(nextValue) {}
    void execute(UIContext& ctx) override {applyHairLighting(ctx,name_,next_);}
    void undo(UIContext& ctx) override {applyHairLighting(ctx,name_,old_);}
    Type getType() const override {return Type::Generic;}
    std::string getDescription() const override {return "Change cinematic hair lighting "+name_;}
private:
    std::string name_;unsigned old_,next_;
};

struct HairMaterialState {
    Hair::HairMaterialParams material;
    std::string sharedName;
};
void applyHairMaterial(UIContext& ctx,const std::string& name,const HairMaterialState& s) {
    if(auto* groom=ctx.renderer.getHairSystem().getGroom(name)) {
        groom->material=s.material;
        groom->materialName=s.sharedName;
        // Publish shading only; never copy strands, regenerate children or rebuild BVHs.
        ctx.renderer.setHairMaterial(ctx.renderer.getHairMaterial());
        ctx.start_render=true;
        ProjectManager::getInstance().markModified();
    }
}
class HairMaterialCommand final : public SceneCommand {
public:
    HairMaterialCommand(std::string name,HairMaterialState before,HairMaterialState after)
        : name_(std::move(name)),before_(std::move(before)),after_(std::move(after)) {}
    void execute(UIContext& ctx) override {applyHairMaterial(ctx,name_,after_);}
    void undo(UIContext& ctx) override {applyHairMaterial(ctx,name_,before_);}
    Type getType() const override {return Type::Generic;}
    std::string getDescription() const override {return "Edit hair material "+name_;}
private:
    std::string name_;
    HairMaterialState before_,after_;
};
const Hair::HairMaterialParams& effectiveHairMaterial(const Hair::HairSystem& system,const Hair::HairGroom& groom) {
    if(!groom.materialName.empty())
        if(const auto* shared=system.getSharedMaterial(groom.materialName))return *shared;
    return groom.material;
}
} // namespace

Result getHairMaterialParams(const std::string& name,nlohmann::json& out) {
    if(!g_ctx)return notBound();
    const auto& system=g_ctx->renderer.getHairSystem();
    const auto* groom=system.getGroom(name);
    if(!groom)return Result::fail("hair groom not found: "+name);
    out=hair_edit::read(effectiveHairMaterial(system,*groom));
    return Result::success();
}
Result updateHairMaterialParams(const std::string& name,const nlohmann::json& edits) {
    if(!g_ctx)return notBound();
    if(renderJobActive())return Result::fail("cannot edit hair material during render");
    const auto& system=g_ctx->renderer.getHairSystem();
    const auto* groom=system.getGroom(name);
    if(!groom)return Result::fail("hair groom not found: "+name);
    const auto& base=effectiveHairMaterial(system,*groom);
    HairMaterialState next;
    auto r=hair_edit::patch(edits,base,next.material);
    if(!r.ok||hair_edit::read(next.material)==hair_edit::read(base))return r;
    // Editing an assigned shared material makes a private override. Other grooms
    // are untouched; undo restores both the hidden local snapshot and the link.
    if(g_history)g_history->executeAndRecord(*g_ctx,std::make_unique<HairMaterialCommand>(
        name,HairMaterialState{groom->material,groom->materialName},std::move(next)));
    else applyHairMaterial(*g_ctx,name,next);
    return Result::success();
}

Result getHairCinematicBounces(const std::string& name,unsigned& count) {
    if(!g_ctx)return notBound();
    const auto& system=g_ctx->renderer.getHairSystem();
    if(!system.exists(name))return Result::fail("hair groom not found: "+name);
    count=Hair::CinematicLighting::get(system,name);
    return Result::success();
}
Result setHairCinematicBounces(const std::string& name,int count) {
    if(!g_ctx)return notBound();
    if(renderJobActive())return Result::fail("cannot change hair lighting during render");
    if(count<0||count>static_cast<int>(Hair::CinematicLighting::MaxBounces))
        return Result::fail("cinematic_bounces must be an integer from 0 to 16");
    unsigned old=0;
    auto r=getHairCinematicBounces(name,old);if(!r.ok)return r;
    if(old==static_cast<unsigned>(count))return Result::success();
    if(g_history)g_history->executeAndRecord(*g_ctx,
        std::make_unique<HairLightingCommand>(name,old,static_cast<unsigned>(count)));
    else applyHairLighting(*g_ctx,name,static_cast<unsigned>(count));
    return Result::success();
}

Result listHairGrooms(std::vector<HairGroomInfo>& out_grooms) {
    if (!g_ctx) return notBound();
    out_grooms.clear();
    auto& system = g_ctx->renderer.getHairSystem();
    for (const auto& name : system.getGroomNames()) {
        if (const auto* groom = system.getGroom(name)) out_grooms.push_back(describe(*groom));
    }
    std::sort(out_grooms.begin(), out_grooms.end(),
              [](const HairGroomInfo& a, const HairGroomInfo& b) { return a.name < b.name; });
    return Result::success();
}

Result getHairGroom(const std::string& groom_name, HairGroomInfo& out_info, bool include_strands) {
    if (!g_ctx) return notBound();
    const auto* groom = g_ctx->renderer.getHairSystem().getGroom(groom_name);
    if (!groom) return Result::fail("hair groom not found: " + groom_name);
    out_info = describe(*groom);
    if (include_strands) {
        const size_t limit = (std::min)(size_t(1000), groom->guides.size());
        out_info.strands.reserve(limit);
        for (size_t i = 0; i < limit; ++i) {
            const auto& g = groom->guides[i];
            HairStrandSample s;
            s.points.reserve(g.points.size());
            for (const auto& pt : g.points) s.points.push_back(pt.position);
            s.has_coat_color = g.hasCoatColor;
            s.coat_color = g.coatColor;
            out_info.strands.push_back(std::move(s));
        }
    }
    return Result::success();
}

Result createHairGroom(const std::string& mesh_name, const std::string& requested_name,
                       const HairSettings& settings, HairGroomInfo& out_info) {
    if (!g_ctx) return notBound();
    Result valid = validate(settings); if (!valid.ok) return valid;
    auto triangles = meshTriangles(*g_ctx, mesh_name);
    if (triangles.empty()) return Result::fail("hair target mesh not found or has no triangles: " + mesh_name);
    auto& system = g_ctx->renderer.getHairSystem();
    const std::string name = uniqueName(system, requested_name);
    const Hair::HairGenerationParams coreParams = toCore(settings);
    system.generateOnMesh(triangles, coreParams, name);
    std::vector<Hair::HairGroom> createdExtra;
    Hair::maybeCreateBodyManeGroom(*g_ctx, mesh_name, name, coreParams, triangles, &createdExtra);
    if (g_history) {
        if (const auto* created = system.getGroom(name)) {
            // Capture *all* newly authored per-groom budgets while they still
            // exist. removeGroom erases their external cinematic registry entries.
            std::vector<Hair::HairGroom> family;family.reserve(createdExtra.size()+1);
            family.push_back(*created);
            for(auto& eg:createdExtra)family.push_back(std::move(eg));
            auto command=std::make_unique<HairGroomCreateGroupCommand>(std::move(family));
            // execute replaces generated previews, preserving lighting, and publishes once.
            g_history->executeAndRecord(*g_ctx,std::move(command));
        }
    } else {
        syncHairRenderer();
    }
    return getHairGroom(name, out_info);
}

Result removeHairGroom(const std::string& groom_name) {
    if (!g_ctx) return notBound();
    auto& system = g_ctx->renderer.getHairSystem();
    const auto* existing = system.getGroom(groom_name);
    if (!existing) return Result::fail("hair groom not found: " + groom_name);
    if (g_history) {
        Hair::HairGroom before(*existing);
        g_history->executeAndRecord(
            *g_ctx,
            std::make_unique<HairGroomCommand>(std::move(before), std::nullopt,
                                               "Remove hair groom " + groom_name));
    } else {
        system.removeGroom(groom_name);
        syncHairRenderer();
    }
    return Result::success();
}

Result renameHairGroom(const std::string& groom_name, const std::string& new_name,
                       HairGroomInfo& out_info) {
    if (!g_ctx) return notBound();
    if (new_name.empty()) return Result::fail("hair groom name cannot be empty");
    auto& system = g_ctx->renderer.getHairSystem();
    if (!system.exists(groom_name)) return Result::fail("hair groom not found: " + groom_name);
    if (system.exists(new_name)) return Result::fail("hair groom already exists: " + new_name);
    if (!system.renameGroom(groom_name, new_name)) return Result::fail("failed to rename hair groom");
    syncHairRenderer();
    return getHairGroom(new_name, out_info);
}

Result updateHairGroom(const std::string& groom_name, const HairSettings& settings,
                       const bool* visible) {
    if (!g_ctx) return notBound();
    if(renderJobActive())return Result::fail("cannot edit groom during render");
    Result valid = validate(settings); if (!valid.ok) return valid;
    auto& system = g_ctx->renderer.getHairSystem();
    auto* groom = system.getGroom(groom_name);
    if (!groom) return Result::fail("hair groom not found: " + groom_name);
    auto next=toCore(settings);
    next.defaultMaterialID=groom->params.defaultMaterialID; // not exposed by HairSettings
    const auto plan=Hair::GroomEdit::plan(groom->params,next);
    const bool nextVisible=visible?*visible:groom->isVisible;
    if(!plan.reseed) {
        if(!plan.changed()&&nextVisible==groom->isVisible)return Result::success();
        auto command=std::make_unique<HairInPlaceCommand>(*groom,next,nextVisible,plan);
        if(g_history)g_history->executeAndRecord(*g_ctx,std::move(command));
        else command->execute(*g_ctx);
        return Result::success();
    }
    Hair::HairGroom before(*groom);
    const auto material=groom->material;
    const std::string material_name=groom->materialName;
    // Only a new guide distribution, point topology or root mesh map needs source sampling.
    if (!system.regenerateGroom(groom_name,next))
        return Result::fail("hair groom has no live bound mesh: " + groom_name);
    groom = system.getGroom(groom_name);
    groom->material = material; groom->materialName = material_name;
    groom->isVisible=nextVisible;
    if (g_history) {
        Hair::HairGroom after(*groom);
        g_history->executeAndRecord(
            *g_ctx,
            std::make_unique<HairGroomCommand>(std::move(before), std::move(after),
                                               "Update hair groom " + groom_name));
    } else {
        syncHairRenderer();
    }
    return Result::success();
}

Result restyleHairGroom(const std::string& groom_name) {
    if (!g_ctx) return notBound();
    auto& system = g_ctx->renderer.getHairSystem();
    if (!system.exists(groom_name)) return Result::fail("hair groom not found: " + groom_name);
    system.restyleGroom(groom_name); syncHairRenderer();
    return Result::success();
}

Result listHairPresets(std::vector<std::string>& out_presets) {
    out_presets = {"straight", "soft_clumps", "curly", "wavy", "wet", "short_fur", "wild_grass"};
    return Result::success();
}

Result applyHairPreset(const std::string& groom_name, const std::string& preset) {
    HairGroomInfo info;
    Result r = getHairGroom(groom_name, info); if (!r.ok) return r;
    HairSettings& s = info.settings;
    if (preset == "straight") {
        s.clumpiness = 0.0f; s.curl_frequency = 0.0f; s.wave_frequency = 0.0f;
        s.wave_amplitude = 0.0f; s.frizz = 0.0f; s.roughness = 0.0f;
    } else if (preset == "soft_clumps") {
        s.clumpiness = 0.65f; s.child_radius = 0.012f; s.frizz = 0.03f;
    } else if (preset == "curly") {
        s.curl_frequency = 6.0f; s.curl_radius = std::max(0.002f, s.length * 0.08f);
        s.clumpiness = 0.35f; s.frizz = 0.08f;
    } else if (preset == "wavy") {
        s.wave_frequency = 5.0f; s.wave_amplitude = std::max(0.002f, s.length * 0.06f);
        s.clumpiness = 0.25f;
    } else if (preset == "wet") {
        s.clumpiness = 0.95f; s.frizz = 0.0f; s.gravity = 1.5f;
        s.child_radius = 0.015f;
    } else if (preset == "short_fur") {
        s.length = 0.008f; s.length_variation = 0.12f; s.gravity = 0.05f;
        s.clumpiness = 0.15f; s.frizz = 0.08f;
    } else if (preset == "wild_grass") {
        s.length = 0.12f; s.length_variation = 0.6f; s.root_radius = 0.002f;
        s.tip_radius = 0.0004f; s.clumpiness = -0.4f; s.wave_frequency = 8.0f;
        s.wave_amplitude = 0.02f; s.frizz = 0.1f; s.gravity = 0.3f;
    } else {
        return Result::fail("unknown hair preset: " + preset);
    }
    return updateHairGroom(groom_name, s, nullptr);
}

Result trimHairGroom(const std::string& groom_name, float length_factor) {
    if (!g_ctx) return notBound();
    if (length_factor <= 0.0f || length_factor > 1.0f)
        return Result::fail("hair trim length_factor must be greater than 0 and at most 1");
    auto& system = g_ctx->renderer.getHairSystem();
    auto* groom = system.getGroom(groom_name);
    if (!groom) return Result::fail("hair groom not found: " + groom_name);
    for (auto& strand : groom->guides) {
        if (strand.groomedPositions.empty()) continue;
        strand.baseLength *= length_factor;
        const Vec3 root = strand.groomedPositions.front();
        for (size_t i = 1; i < strand.groomedPositions.size(); ++i)
            strand.groomedPositions[i] = root + (strand.groomedPositions[i] - root) * length_factor;
    }
    groom->params.length *= length_factor;
    groom->isDirty = true;
    system.bakeGroomToRest(groom_name);
    system.regenerateInterpolated(groom_name);
    syncHairRenderer();
    return Result::success();
}

Result growHairGroom(const std::string& groom_name, float length_factor) {
    if (!g_ctx) return notBound();
    if (length_factor <= 1.0f || length_factor > 100.0f)
        return Result::fail("hair grow length_factor must be greater than 1 and at most 100");
    auto& system = g_ctx->renderer.getHairSystem();
    auto* groom = system.getGroom(groom_name);
    if (!groom) return Result::fail("hair groom not found: " + groom_name);
    for (auto& strand : groom->guides) {
        if (strand.groomedPositions.empty()) continue;
        strand.baseLength *= length_factor;
        const Vec3 root = strand.groomedPositions.front();
        for (size_t i = 1; i < strand.groomedPositions.size(); ++i)
            strand.groomedPositions[i] = root + (strand.groomedPositions[i] - root) * length_factor;
    }
    groom->params.length *= length_factor;
    groom->isDirty = true;
    system.bakeGroomToRest(groom_name);
    system.regenerateInterpolated(groom_name);
    syncHairRenderer();
    return Result::success();
}

Result combHairGroom(const std::string& groom_name, Vec3 world_direction,
                     float strength, float root_stiffness) {
    if (!g_ctx) return notBound();
    if (strength < 0.0f || strength > 1.0f)
        return Result::fail("hair comb strength must be between 0 and 1");
    if (root_stiffness < 0.0f || root_stiffness > 1.0f)
        return Result::fail("hair comb root_stiffness must be between 0 and 1");
    if (world_direction.length() < 1e-6f)
        return Result::fail("hair comb direction cannot be zero");
    auto& system = g_ctx->renderer.getHairSystem();
    auto* groom = system.getGroom(groom_name);
    if (!groom) return Result::fail("hair groom not found: " + groom_name);
    Vec3 target = groom->transform.inverse().transform_vector(world_direction);
    const float target_length = target.length();
    if (target_length < 1e-6f) return Result::fail("hair comb direction became invalid in groom space");
    target = target / target_length;
    for (auto& strand : groom->guides) {
        auto& points = strand.groomedPositions;
        if (points.size() < 2) continue;
        const float segment_length = strand.baseLength / static_cast<float>(points.size() - 1);
        for (size_t i = 1; i < points.size(); ++i) {
            Vec3 current = points[i] - points[i - 1];
            const float current_length = current.length();
            current = current_length > 1e-6f ? current / current_length : strand.rootNormal;
            const float t = static_cast<float>(i) / static_cast<float>(points.size() - 1);
            const float influence = strength * ((1.0f - root_stiffness) + root_stiffness * t);
            Vec3 direction = Vec3::mix(current, target, influence);
            const float direction_length = direction.length();
            if (direction_length > 1e-6f) direction = direction / direction_length;
            points[i] = points[i - 1] + direction * segment_length;
        }
    }
    groom->isDirty = true;
    system.bakeGroomToRest(groom_name);
    system.regenerateInterpolated(groom_name);
    syncHairRenderer();
    return Result::success();
}

Result smoothHairGroom(const std::string& groom_name, float strength, int iterations) {
    if (!g_ctx) return notBound();
    if (strength < 0.0f || strength > 1.0f)
        return Result::fail("hair smooth strength must be between 0 and 1");
    if (iterations < 1 || iterations > 64)
        return Result::fail("hair smooth iterations must be between 1 and 64");
    auto& system = g_ctx->renderer.getHairSystem();
    auto* groom = system.getGroom(groom_name);
    if (!groom) return Result::fail("hair groom not found: " + groom_name);
    for (int pass = 0; pass < iterations; ++pass) {
        for (auto& strand : groom->guides) {
            auto& points = strand.groomedPositions;
            if (points.size() < 3) continue;
            std::vector<Vec3> next = points;
            for (size_t i = 1; i + 1 < points.size(); ++i)
                next[i] = Vec3::mix(points[i], (points[i - 1] + points[i + 1]) * 0.5f, strength);
            const float segment_length = strand.baseLength / static_cast<float>(points.size() - 1);
            for (size_t i = 1; i < next.size(); ++i) {
                Vec3 direction = next[i] - next[i - 1];
                const float length = direction.length();
                if (length > 1e-6f) next[i] = next[i - 1] + direction * (segment_length / length);
            }
            points = std::move(next);
        }
    }
    groom->isDirty = true;
    system.bakeGroomToRest(groom_name);
    system.regenerateInterpolated(groom_name);
    syncHairRenderer();
    return Result::success();
}

Result resetHairSimulation(const std::string& groom_name) {
    if (!g_ctx) return notBound();
    auto& system = g_ctx->renderer.getHairSystem();
    auto* groom = system.getGroom(groom_name);
    if (!groom) return Result::fail("hair groom not found: " + groom_name);
    auto reset = [](std::vector<Hair::HairStrand>& strands) {
        for (auto& strand : strands) strand.prevPositions = strand.groomedPositions;
    };
    reset(groom->guides); reset(groom->interpolated);
    groom->isDirty = true;
    syncHairRenderer();
    return Result::success();
}

Result bakeHairGroom(const std::string& groom_name) {
    if (!g_ctx) return notBound();
    auto& system = g_ctx->renderer.getHairSystem();
    if (!system.exists(groom_name)) return Result::fail("hair groom not found: " + groom_name);
    system.bakeGroomToRest(groom_name);
    system.regenerateInterpolated(groom_name);
    syncHairRenderer();
    return Result::success();
}

} // namespace rtapi
