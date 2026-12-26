#pragma once
#include "FaunaHost.h"
#include "LiveWorld/EngineEnvironment.h"
#include <optional>

namespace Fauna::detail {
struct Settings {
    InsectSettings core{false, 1, 1};
    float ring = 25;
    uint32_t limit = 200;
    uint32_t furNearest = 4;
    nlohmann::json species = nlohmann::json::object();
};
struct Runtime {
    std::unique_ptr<InsectWorld> insects = makeInsectWorld();
    std::vector<SpeciesInfo> species;
    std::vector<Look> looks;
    std::vector<Attractor> points;
    std::optional<LiveWorld::EngineEnvironment> environment;
    const World* world = nullptr;
    const Vegetation::ScatterAttractors* publisher = nullptr;
    InsectInput input{};
    uint64_t scatterRevision = 0, lightRevision = 0;
    double lastUs = 0, maxUs = 0;
    bool jump = true;
};
extern Settings settings;
extern std::unique_ptr<Runtime> running;
std::unique_ptr<Runtime> create(std::string& error);
nlohmann::json encode(const Settings& s);
bool apply(const nlohmann::json& patch, bool replace, std::string& error);
} // namespace Fauna::detail
