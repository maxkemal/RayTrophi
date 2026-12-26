#include "EcosystemWhy.h"
#include "Api/RtApiFauna.h"
#include "../Fauna/AnimalHost.h"
#include "../Fauna/Animals/AnimalSpecies.h"
#include "LiveWorld/WorldState.h"
#include <algorithm>
#include <filesystem>

namespace rtapi {
namespace {
using Json=nlohmann::json;
using namespace LiveWorld;
using Species=Fauna::Animals::AnimalSpecies;
HabitatReader readHabitat=nullptr;

Result catalog(std::vector<Species>& rows) {
    namespace fs=std::filesystem;
    std::error_code ec;
    fs::path dir="assets/fauna/animals";
    if (!fs::is_directory(dir,ec)) dir=fs::path("RayTrophiStudio")/dir;
    std::vector<Species> data;
    for (fs::directory_iterator it(dir,ec),end; !ec && it!=end; it.increment(ec)) {
        if (it->path().extension()!=".json") continue;
        Species sp;
        std::string error;
        if (!Fauna::Animals::loadAnimalSpeciesFile(it->path().string(),sp,error))
            return Result::fail("animals: "+error);
        data.push_back(std::move(sp));
    }
    if (ec || data.empty()) return Result::fail("animals: missing species catalog");
    std::sort(data.begin(),data.end(),[](const auto& a,const auto& b){return a.id<b.id;});
    rows=std::move(data);
    return Result::success();
}

Json animal(const Species& s,const Vec3& p,const Habitat* land) {
    const auto settings=Fauna::animalSettings();
    const auto clock=worldState().clock;
    Json factors=Json::object(),unknown=Json::array();
    float low=1;
    std::string reason;
    auto add=[&](const char* name,bool known,float value){
        if (!known || !std::isfinite(value)) {unknown.push_back(name);return;}
        value=std::clamp(value,0.f,1.f);
        factors[name]=value;
        if (reason.empty() || value<low) {low=value;reason=name;}
    };
    if (!settings.enabled || !s.enabled) add("disabled",true,0);
    else if (settings.density<=0) add("density",true,0);
    else {
        auto sample=land?land->sample(p,clock):HabitatSample{};
        auto food=land?land->find(s.food_kind,p,100,clock):Place{};
        auto water=land?land->find(Resource::Water,p,250,clock):Place{};
        add("walkable",sample.walkable.known,sample.walkable.value);
        add(s.food_kind==Resource::Browse?"browse":"pasture",food.known,
            food.found ? food.amount/std::max(.001f,s.daily_intake_kg) : 0.f);
        add("water",water.known,water.found?1.f:0.f);
    }
    return {{"id",s.id},{"total",reason.empty()?Json(nullptr):Json(low)},
            {"reason",reason.empty()?"unknown":reason},{"factors",factors},{"unknown_channels",unknown}};
}
}
void setEcosystemHabitatReader(HabitatReader reader){readHabitat=reader;}

Result explainFauna(const Json& at,Json& out) {
    Json insects;
    auto result=faunaSample({{"at",at}},insects);
    if (!result) return result;
    static std::vector<Species> species;
    if (species.empty()) {
        auto loaded=catalog(species);
        if (!loaded) return loaded;
    }
    auto rows=Json::array();
    constexpr const char* labels[]={"hour","season","temperature","rain","wind","attractor","water"};
    for (const auto& sample:insects.at("species")) {
        auto row=sample;
        if (row.at("reason")=="present") {
            float low=2;
            for (auto name:labels) {
                float factor=sample.at(name).get<float>();
                if (factor<low) {low=factor;row["reason"]=name;}
            }
        }
        rows.push_back(std::move(row));
    }
    out["insects"]=std::move(rows);
    auto animals=Json::array();
    Vec3 p(at[0].get<float>(),at[1].get<float>(),at[2].get<float>());
    auto* land=readHabitat?readHabitat():nullptr;
    for (const auto& s:species) animals.push_back(animal(s,p,land));
    out["animals"]=std::move(animals);
    out["at"]=at;
    return Result::success();
}
} // namespace rtapi
