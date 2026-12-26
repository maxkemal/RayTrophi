#include "../Vegetation/BiomeRules.h"
#include "../LiveWorld/EngineEnvironment.h"
#include "LiveWorld/WorldState.h"
#include "RtApiInternal.h"
#include "InstanceManager.h"
#include "ProjectManager.h"

namespace Vegetation::Biome {
namespace {
class ChangeTarget final : public SceneCommand {
    Target target_;
    int alternate_;
  public:
    ChangeTarget(Target target,int count):target_(std::move(target)),alternate_(count) {}
    void execute(UIContext&) override {
        auto* g=InstanceManager::getInstance().getGroup(target_.group);
        if (g && exchangeCount(*g,target_,alternate_)) ProjectManager::getInstance().markModified();
    }
    void undo(UIContext& ctx) override { execute(ctx); }
    Type getType() const override { return Type::Generic; }
    bool handlesUiCacheSync() const override { return true; }
    std::string getDescription() const override { return "Apply ecosystem density"; }
};
}

bool inspect(int group,Vec3 at,Target& out,LiveWorld::EnvironmentSample& s) {
    using namespace LiveWorld;
    const auto* g=InstanceManager::getInstance().getGroup(group);
    if (!g || g->transient || g->brush_settings.target_count<0) return false;
    out={g->id,g->brush_settings.target_count,g->scatter.id};
    EngineEnvironment env;
    const auto clock=worldState().clock;
    s=env.sample(at,clock,kGround|kSlope);
    if (s.ground_y.known) at.y=s.ground_y.value;
    auto weather=env.sample(at,clock,kTemperature|kSoilMoisture);
    s.temperature_k=weather.temperature_k;
    s.soil_moisture=weather.soil_moisture;
    return true;
}

bool commit(const Target& target,int count) {
    if (!rtapi::g_ctx || !rtapi::g_history) return false;
    auto* g=InstanceManager::getInstance().getGroup(target.group);
    if (!g || g->transient || g->scatter.id!=target.identity ||
        g->brush_settings.target_count!=target.count) return false;
    rtapi::g_history->executeAndRecord(*rtapi::g_ctx,std::make_unique<ChangeTarget>(target,count));
    return true;
}
} // namespace Vegetation::Biome
