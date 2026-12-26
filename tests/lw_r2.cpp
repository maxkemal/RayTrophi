#include "LiveWorld/EngineEnvironment.h"
#include "Atmosphere/AtmosphereClimate.h"
#include "Atmosphere/AtmosphereLocalWeather.h"
#include "Atmosphere/WeatherSurfaceField.h"
#include "Water/WaterInteractionQueue.h"
#include <cstdio>
#include <cstdlib>
namespace rtperf {
void recordFast(const std::string&, double) {}
}
using namespace LiveWorld;
class World {};
namespace atmosphere {
static int samples, slopes;
static auto field = std::make_shared<LocalWeatherEnvironment>();
std::shared_ptr<const LocalWeatherEnvironment> localWeatherEnvironment() { return field; }
bool TerrainField::sample(float x, float, float& h, float& m) const {
    ++samples;
    h = m = x;
    return x >= 0;
}
bool TerrainField::gradient(float, float, float& x, float& z) const {
    ++slopes;
    x = 1; z = 0;
    return true;
}
static bool ready;
AmbientSnapshot ambientSnapshot() {
    AmbientSnapshot snap;
    snap.revision = ready;
    return snap;
}
LocalWeatherPoint sampleLocalWeather(const World&, float, const Vec3&) {
    LocalWeatherPoint p;
    p.rain_now = .5f;
    return p;
}
ClimateSample sampleClimate(const ClimateState&, float) { return {}; }
DerivedWeather deriveWeather(const ClimateState&, float) {
    DerivedWeather w;
    w.precipitation_mm_h = 10;
    return w;
}
surface::ContactWeather surface::sampleContact(float, float, float) { return {}; }
}
namespace Water {
static uint64_t version;
WaterInteractionQueue& WaterInteractionQueue::global() {
    static WaterInteractionQueue queue;
    return queue;
}
uint64_t WaterInteractionQueue::shoreFieldVersion() const { return version; }
bool WaterInteractionQueue::copyShoreFieldIfNewer(uint64_t, ShoreFieldData& f, uint64_t& v) const {
    v = version;
    f.desc.width = version == 1 ? 2 : 0;
    f.desc.waterElevation = 8;
    return version == 1;
}
bool ShoreFieldData::valid() const { return desc.width != 0; }
ShoreFieldSample ShoreFieldData::sampleWorld(float, float) const { return {1, -1}; }
}
void check(bool ok, const char* name) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) std::exit(1);
}
#include "Fauna/FaunaHostState.h"
#include "Fauna/Render/CreatureFur.h"
#include "Api/RtApiFauna.h"
#include "Api/RtIpcFauna.h"
#include "LiveWorld/WorldState.h"
#include "Vegetation/ScatterAttractors.h"
#include <fstream>
#include <type_traits>

struct UIContext {};
static unsigned reads;
LiveWorld::WorldState& LiveWorld::worldState() { ++reads; static WorldState w; return w; }
namespace Fauna::Render {
// This isolated insect test does not link the animal renderer or a Vulkan device.
void reportCreatureModels(nlohmann::json& rows) {
    rows = nlohmann::json::array();
}
}
using namespace Fauna;
using Json = nlohmann::json;

Json call(const std::string& name, Json p = Json::object()) {
    Json out;
    auto queue = [](auto fn) { UIContext ctx; return fn(ctx); };
    if (!dispatchFaunaIpc("fauna." + name,p,queue,out)) std::exit(2);
    return out;
}
Json poses() {
    Json result = Json::array();
    for (const auto& p : drawFrame().poses)
        result.push_back({p.key.source,p.key.cell.x,p.key.cell.z,p.key.candidate,
                          p.at.x,p.at.y,p.at.z,p.yaw,p.pitch,p.roll,p.scale,p.wing_phase,
                          p.wing_stroke,p.wing_rest,p.glow,p.species});
    return result;
}

int main(int argc, char** argv) {
    std::vector<Render::FurCandidate> candidates;
    for (unsigned i : {6, 2, 4, 3, 1, 5}) {
        candidates.push_back({i, float(i), 0.4f, 0, i});
    }
    const auto cutoff = Render::rankFur(candidates, 4);
    check(candidates.size() == 4 && candidates.front().id == 1 &&
          candidates.back().id == 4 && cutoff == 5, "G6 nearest");
    auto animal = candidates.front();
    float previous = 16;
    for (int i = 0; i <= 2100; ++i) {
        animal.metres = float(i) / 100;
        auto push = Render::shellPush(animal, 3, 21);
        float active = push.layers ? push.layers - 1 + push.lastOpacity : 0;
        if (active > previous || previous - active > 0.02f ||
            (i <= 400 && active != 16) || (i >= 2000 && active != 0)) {
            check(false, "G6 distance fade");
        }
        previous = active;
    }
    check(previous == 0, "G6 distance fade");
    HostInput h;
    Vegetation::ScatterAttractors plants;
    h.scatter = &plants;
    h.dayOrigin = h.yearOrigin = 0.5;
    for (int i = 0; i < 10000; ++i) tickFauna(.1,h);
    auto zero = call("status");
    check(!faunaEnabled() && !detail::running && !reads && !atmosphere::samples &&
          drawFrame().poses.empty() && drawFrame().looks.empty() &&
          zero["individuals"] == 0 && zero["rebuilds"] == 0 && zero["step_us_max"] == 0 &&
          zero["known_attractors"].empty(), "R2.1 off");
    auto list = call("species");
    if (list.contains("__error")) std::puts(list.dump().c_str());
    check(list["species"].size() >= 2 && call("get")["enabled"] == false,"R2.6 catalog");
    check(call("get")["fur_nearest"] == 4, "G6 default");
    check(call("set", {{"fur_nearest", 0}})["fur_nearest"] == 0, "G6 disable");
    call("set", {{"fur_nearest", 513}});
    check(call("get")["fur_nearest"] == 0, "G6 atomic limit");
    call("set", {{"fur_nearest", 4}});
    auto saved = call("set",{{"enabled",true},{"seed",42},{"ring_m",25},{"max_individuals",200}});
    check(saved["enabled"] == true && saved["seed"] == 42,"R2.4 enable");
    auto& w = worldState();
    w.clock.seconds = 120;
    auto before = reads;
    tickFauna(.1,h);
    auto& in = detail::running->input;
    check(reads == before+1 && in.ledger == &w.ledger && in.environment &&
          detail::running->publisher == &plants && in.clock.day_fraction > .5f &&
          in.clock.year_fraction > .5f && call("status")["rebuilds"] == 1, "R2.2 D1 P3 calendar ledger");
    auto frame = drawFrame();
    static_assert(std::is_const_v<decltype(frame.poses)::element_type>);
    static_assert(std::is_const_v<decltype(frame.looks)::element_type>);
    bool valid = !frame.poses.empty() && frame.looks.size() == list["species"].size();
    for (const auto& p : frame.poses)
        valid &= p.species < frame.looks.size() && frame.looks[p.species].body_length_m > 0 &&
                 p.scale > 0 && std::isfinite(p.wing_phase+p.yaw+p.pitch+p.roll);
    check(valid,"R2.5 readonly poses and looks");
    auto first = poses();
    if (argc == 2) std::ofstream(argv[1],std::ios::binary) << first.dump();
    auto status = call("status");
    w.clock.jumped = true;
    tickFauna(0,h);
    check(status == call("status") && poses() == first,"R2.2 paused");
    w.clock.jumped = false;
    tickFauna(.1,h);
    check(call("status")["rebuilds"] == 2 && poses() == first,"R2.2 deferred jump");
    w.clock.seconds += .2;
    tickFauna(.2,h);
    check(detail::running->insects->stats().steps == 2,"R2.2 clock steps");
    Json rejects = {{{"density","bad"}},{{"ring_m",0}},{{"seed",-1}},{{"max_individuals",2.5}},
                    {{"species",{{"missing",true}}}},{{"species",{{"insect.butterfly",1}}}},{{"other",1}}};
    for (auto p : rejects) {
        auto field = p.begin().key();
        p["enabled"] = false;
        auto e = call("set",p);
        check(e.contains("__error") && e.dump().find(field) != std::string::npos &&
              call("get") == saved,"R2.4 atomic");
    }
    auto xyz = Json::array({0,0,0});
    auto sample = call("sample",{{"at",xyz}});
    check(sample["species"].size() == list["species"].size() &&
          sample["species"][0]["unknown_channels"].is_array() &&
          call("disturb",{{"at",xyz},{"radius",1}}).empty() &&
          call("status",{{"junk",1}}).contains("__error") &&
          call("sample",{{"at",false}}).contains("__error") &&
          call("disturb",{{"at",xyz},{"radius",-1}}).contains("__error"),"R2.6 IPC");
    Json project;
    saveFauna(project);
    std::string error;
    check(!loadFauna({{"fauna",{{"enabled","no"}}}},error) && call("get") == saved &&
          loadFauna(Json::object(),error) && !faunaEnabled() && call("status") == zero,"R2.4 legacy");
    check(loadFauna(Json::parse(project.dump()),error) && call("get") == saved,"R2.4 project");
    w.clock.seconds = 120;
    tickFauna(.1,h);
    check(poses() == first,"R2.3 restart");
}
