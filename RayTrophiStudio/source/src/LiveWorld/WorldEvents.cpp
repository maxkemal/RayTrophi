#include "WorldEventModule.h"
#include "../Game/HealthDamage.h"
#include "Game/GameCombat.h"
#include "Fauna/AnimalWorld.h"
#include "Animation/RigBodyMotion.h"
#include "Game/GameModule.h"
#include "Fauna/AnimalSceneFeed.h"
#include "Calendar.h"
#include <array>
#include <deque>
#include <memory>
#include <stdexcept>
#include <unordered_set>

namespace LiveWorld {
Vec3 eventViewer(const SceneData&);
namespace {
constexpr std::array types={"animal.seen","animal.fled","animal.died","herd.approached",
                            "world.day_started","world.night_started","world.season_changed"};
constexpr std::array seasons={"winter","spring","summer","autumn"};
struct Events {
    using Keys=std::unordered_set<EntityKey,EntityKeyHash>;
    Keys visible,fleeing;
    std::unordered_set<uint64_t> close;
    bool started=false,daylight=false;
    int season=0;
    double previous=0;
    uint64_t revision=0,total=0;
    double nextDeath=-1;
    std::deque<nlohmann::json> recent;

    void emit(int index,std::string target,std::string other={},Vec3 at=Vec3(0),float value=1) {
        Game::Event e;
        e.type=types[index];
        e.target=std::move(target);
        e.other=std::move(other);
        e.time_s=worldState().clock.seconds;
        e.position[0]=at.x;
        e.position[1]=at.y;
        e.position[2]=at.z;
        e.value=value;
        if (recent.size()==32) recent.pop_front();
        recent.push_back({{"type",e.type},{"target",e.target},{"other",e.other},
                          {"time_s",e.time_s},{"value",value}});
        ++total;
        Game::postEvent(std::move(e));
    }
    void tick(Vec3 eye) {
        const auto& state=worldState();
        const auto now=state.clock.seconds;
        auto species=Fauna::animalSpecies();
        if (now<previous) {
            started=false;
            visible.clear();
            fleeing.clear();
            close.clear();
        }
        // A ledger entry can be loaded in advance. Never report historical deaths on load.
        if (!started || revision!=state.ledger.revision() || (nextDeath>=0 && now>=nextDeath)) {
            nextDeath=-1;
            for (auto& c:state.ledger.list()) {
                if (c.kind!=ChangeKind::Removed || c.restore_seconds>=0) continue;
                auto it=std::find_if(species.begin(),species.end(),[&](auto& s){return sourceId(s.id)==c.key.source;});
                if (it==species.end()) continue;
                if (c.at_seconds>now) {
                    if (nextDeath<0 || nextDeath>c.at_seconds) nextDeath=c.at_seconds;
                } else if (started && c.at_seconds>=previous && dead.insert(c.key).second) {
                    emit(2,it->id,std::to_string(hashKey(c.key)));
                } else dead.insert(c.key);
            }
            revision=state.ledger.revision();
        }
        Keys seen,flight;
        std::unordered_set<uint64_t> herds;
        for (auto& a:Fauna::animalPoses()) {
            if (a.form==Fauna::AnimalForm::Record || a.species>=species.size() ||
                state.ledger.holds(a.key,ChangeKind::Removed,now)) continue;
            const auto& id=species[a.species].id;
            Vec3 delta=a.at-eye;
            float d2=delta.dot(delta);
            if (d2<=50*50 && seen.insert(a.key).second && !visible.contains(a.key))
                emit(0,id,std::to_string(hashKey(a.key)),a.at);
            if (a.act==Fauna::AnimalAct::Flee && flight.insert(a.key).second && !fleeing.contains(a.key))
                emit(1,id,std::to_string(hashKey(a.key)),a.at,a.speed_mps);
            if (a.herd && d2<=15*15 && herds.insert(a.herd).second && !close.contains(a.herd))
                emit(3,id,std::to_string(a.herd),a.at);
        }
        visible.swap(seen);
        fleeing.swap(flight);
        close.swap(herds);
        auto v=calendarView();
        bool light=v.sun.y>0;
        int current=v.day<60 || v.day>=335 ? 0 : v.day<152 ? 1 : v.day<244 ? 2 : 3;
        if (v.latitude<0) current=(current+2)%4;
        if (started && light!=daylight) emit(light?4:5,"world");
        if (started && current!=season) emit(6,seasons[current],seasons[season]);
        daylight=light;
        season=current;
        previous=now;
        started=true;
    }
    Keys dead;
};
}
namespace {
bool combatRegistered = false;
bool playerCombatActive = false;

float contactDamage(bool player, float hp, float damage) {
    if (!player) {
        Game::HealthComponent health;
        health.enabled = true;
        health.current = hp;
        health.on_damage_event.clear();
        health.on_death_event.clear();
        std::vector<Game::Event> ignored;
        Game::damageHealth(health, {}, damage, 0.0, ignored);
        return health.current;
    }
    auto& entities = Game::components();
    const auto* target = entities.find("player");
    if (!target || !target->health.enabled || target->health.dead) {
        return 0.f;
    }
    if (damage > 0.f) {
        std::vector<Game::Event> events;
        std::string error;
        if (entities.applyDamage("player", damage, Game::runtimeClockSeconds(), events, error)) {
            for (auto& event : events) {
                Game::postEvent(std::move(event));
            }
        }
    }
    return target->health.current;
}
}

void bindCombat(Fauna::AnimalInput& input) {
    if (combatRegistered) {
        static const float seconds = RigAuthoring::lungeBiteSeconds();
        input.bite_seconds = seconds;
        input.combat = contactDamage;
        input.player_present = input.player_present && playerCombatActive;
    }
}

void registerWorldEvents(Game::ModuleRegistry& registry) {
    Game::ModuleHooks hooks;
    hooks.module="living_world";
    hooks.display_name="Living World";
    hooks.optional=false;
    auto events=std::make_shared<Events>();
    hooks.before_project_open = [events] {
        *events = Events{};
        playerCombatActive = false;
    };
    hooks.playtest_start = [events](SceneData&) {
        *events = Events{};
        playerCombatActive = true;
    };
    hooks.playtest_stop = [events](SceneData&) {
        *events = Events{};
        playerCombatActive = false;
    };
    hooks.live_tick = [events](SceneData& scene, float) {
        playerCombatActive = true;
        events->tick(eventViewer(scene));
    };
    hooks.playtest_status=[events](SceneData&){
        return nlohmann::json{{"total",events->total},{"recent",events->recent}};
    };
    std::string error;
    for (auto type:types)
        if (!registry.registerEventType(type,hooks.module,error)) throw std::logic_error(error);
    if (!registry.registerHooks(std::move(hooks),error)) throw std::logic_error(error);
    combatRegistered = true;
}
} // namespace LiveWorld
