#include "../RayTrophiStudio/source/src/Fauna/SpeciesFiles.h"
#include "Fauna/BirdWorld.h"
#include "Fauna/InsectWorld.h"
#include "Fauna/AnimalWorld.h"
#include "Fauna/FishWorld.h"
#include "../RayTrophiStudio/source/src/Fauna/FaunaHabitatRegions.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void require(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

std::string readText(const char* path) {
    std::ifstream in(path);
    require(in.is_open(), std::string("open ") + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool mockTerrainMask(const std::string& mask, float x, float z, bool& known, void*) {
    if (mask == "alpine_rock") {
        known = true;
        return x >= 10.0f && z >= 10.0f;
    }
    known = false;
    return false;
}

} // namespace

int main() {
    using namespace Fauna;
    HabitatRegionRegistry reg;
    std::string err;

    // 1. Unknown/missing terrain mask must fail closed and record lastError (never silently allow).
    SpeciesHabitatRule maskRule;
    maskRule.kind = HabitatRegionKind::TerrainMask;
    maskRule.terrainMask = "alpine_rock";
    require(reg.setRule("animal.mountain_goat", maskRule, err), "set mask rule: " + err);
    require(!reg.allowsPoint("animal.mountain_goat", 15.0f, 15.0f, nullptr),
            "missing evaluator fails closed");
    require(!reg.lastError().empty(), "missing evaluator records error");
    require(reg.allowsPoint("animal.mountain_goat", 15.0f, 15.0f, &mockTerrainMask),
            "known mask inside");
    require(!reg.allowsPoint("animal.mountain_goat", 5.0f, 5.0f, &mockTerrainMask),
            "known mask outside");

    maskRule.terrainMask = "unknown_layer";
    require(reg.setRule("animal.mountain_goat", maskRule, err), "set unknown mask");
    require(!reg.allowsPoint("animal.mountain_goat", 15.0f, 15.0f, &mockTerrainMask),
            "unknown mask fails closed");
    require(reg.lastError().find("unknown_layer") != std::string::npos,
            "unknown mask named in error");
    reg.clearAll();
    SpeciesHabitatRule scatter;
    scatter.kind = HabitatRegionKind::ScatterGroup;
    scatter.scatterGroup = "trees";
    require(reg.setRule("bird.crow", scatter, err), "scatter rule");
    reg.replaceScatterPoints({{"trees", {{1.f, 2.f}}}});
    require(reg.allowsPoint("bird.crow", 1.f, 2.f), "scatter published");
    const auto revision = reg.revision();
    reg.replaceScatterPoints({{"trees", {{1.f, 2.f}}}});
    require(reg.revision() == revision, "identical scatter snapshot is stable");
    reg.replaceScatterPoints({});
    require(!reg.allowsPoint("bird.crow", 1.f, 2.f), "deleted scatter group expires");
    reg.clearAll();

    // 2. Real makeInsectWorld() test:
    //    - Baseline (no rule) vs empty registry makeSpawnFilter() -> bit-identical.
    //    - A bee polygon must leave wasp keys and positions unchanged.
    const std::string beeJson = readText("RayTrophiStudio/assets/fauna/insects/bee.json");
    const std::string waspJson = readText("RayTrophiStudio/assets/fauna/insects/wasp.json");

    auto runInsects = [&](const SpawnFilter& filter) {
        auto world = makeInsectWorld();
        std::string e;
        require(world->setSpecies(beeJson, e), "bee setSpecies: " + e);
        require(world->setSpecies(waspJson, e), "wasp setSpecies: " + e);
        InsectSettings cfg;
        cfg.enabled = true;
        cfg.seed = 11;
        cfg.density = 2.0f;
        world->configure(cfg);

        InsectInput in;
        in.clock.seconds = 10.0;
        in.clock.day_fraction = 0.5;
        in.clock.year_fraction = 0.5;
        in.clock.jumped = true;
        in.viewer = {Vec3(0.0f, 0.0f, 0.0f), 20.0f, 1000};
        in.spawnFilter = filter;
        world->advance(in);
        std::vector<Pose> out(world->poses().begin(), world->poses().end());
        return out;
    };

    const auto baseline = runInsects({});
    const auto emptyReg = runInsects(reg.makeSpawnFilter());
    require(baseline.size() == emptyReg.size() && !baseline.empty(), "baseline non-empty & identical");
    for (size_t i = 0; i < baseline.size(); ++i) {
        require(baseline[i].key == emptyReg[i].key &&
                baseline[i].at.x == emptyReg[i].at.x &&
                baseline[i].at.z == emptyReg[i].at.z,
                "no-rule filter is bit-identical");
    }

    SpeciesHabitatRule beeBox;
    beeBox.kind = HabitatRegionKind::Polygon;
    beeBox.polygonXZ = {{0.0f, 0.0f}, {12.0f, 0.0f}, {12.0f, 12.0f}, {0.0f, 12.0f}};
    require(reg.setRule("insect.bee", beeBox, err), "set bee polygon: " + err);
    const auto filtered = runInsects(reg.makeSpawnFilter());

    // A revision must also filter an already-live world, without rebuilding a second world.
    auto revisedInsects = makeInsectWorld();
    require(revisedInsects->setSpecies(beeJson, err), "revision bee");
    require(revisedInsects->setSpecies(waspJson, err), "revision wasp");
    InsectSettings insectCfg;
    insectCfg.enabled = true;
    insectCfg.seed = 11;
    insectCfg.density = 2.0f;
    revisedInsects->configure(insectCfg);
    InsectInput revisedInput;
    revisedInput.clock.seconds = 10.0;
    revisedInput.clock.day_fraction = 0.5;
    revisedInput.clock.year_fraction = 0.5;
    revisedInput.clock.jumped = true;
    revisedInput.viewer = {Vec3(0.0f, 0.0f, 0.0f), 20.0f, 1000};
    revisedInsects->advance(revisedInput);
    const size_t revisedBefore = revisedInsects->poses().size();
    require(revisedBefore > 0, "revision insect baseline populated");
    std::vector<Pose> revisedWasps;
    for (const auto& p : revisedInsects->poses()) {
        if (p.species == 1) revisedWasps.push_back(p);
    }
    require(!revisedWasps.empty(), "revision other species populated");
    // Keep the clock at the same step so preserved species can be compared bit-for-bit.
    revisedInput.clock.seconds = 10.0;
    revisedInput.clock.jumped = false;
    revisedInput.spawnFilter = reg.makeSpawnFilter();
    revisedInsects->advance(revisedInput);
    for (const auto& p : revisedInsects->poses()) {
        if (p.species == 0) {
            require(p.at.x >= -0.001f && p.at.x <= 12.001f &&
                    p.at.z >= -0.001f && p.at.z <= 12.001f,
                    "revision bee outside polygon");
        }
    }
    size_t revisedWaspIndex = 0;
    for (const auto& p : revisedInsects->poses()) {
        if (p.species != 1) continue;
        require(revisedWaspIndex < revisedWasps.size() &&
                    p.key == revisedWasps[revisedWaspIndex].key &&
                    p.at.x == revisedWasps[revisedWaspIndex].at.x &&
                    p.at.z == revisedWasps[revisedWaspIndex].at.z,
                "revision other species key and position preserved");
        ++revisedWaspIndex;
    }
    require(revisedWaspIndex == revisedWasps.size(), "revision other species count preserved");

    size_t beesInside = 0, waspsBaseline = 0, waspsFiltered = 0;
    std::vector<Pose> baseWasps, filtWasps;
    for (const auto& p : baseline) {
        if (p.species == 1) { ++waspsBaseline; baseWasps.push_back(p); }
    }
    for (const auto& p : filtered) {
        if (p.species == 0) {
            require(p.at.x >= -0.001f && p.at.x <= 12.001f &&
                    p.at.z >= -0.001f && p.at.z <= 12.001f,
                    "bee spawned outside polygon");
            ++beesInside;
        } else if (p.species == 1) {
            ++waspsFiltered;
            filtWasps.push_back(p);
        }
    }
    require(beesInside > 0, "at least one bee spawned inside polygon");
    require(waspsBaseline == waspsFiltered && waspsBaseline > 0,
            "other species count unchanged");
    for (size_t i = 0; i < baseWasps.size(); ++i) {
        require(baseWasps[i].key == filtWasps[i].key &&
                baseWasps[i].at.x == filtWasps[i].at.x &&
                baseWasps[i].at.z == filtWasps[i].at.z,
                "other species keys & positions bit-identical");
    }

    // 3. Real makeBirdWorld() test with polygon filter:
    {
        auto bworld = makeBirdWorld();
        std::string e;
        require(bworld->setSpecies(readText("RayTrophiStudio/assets/fauna/birds/crow.json"), e), "crow: " + e);
        require(bworld->applySettingsJson(R"({"enabled":true,"density":1.0,"max_birds":32})", e), "bird cfg: " + e);
        HabitatRegionRegistry breg;
        SpeciesHabitatRule crowPoly;
        crowPoly.kind = HabitatRegionKind::Polygon;
        crowPoly.polygonXZ = {{-500.0f, -500.0f}, {-490.0f, -500.0f}, {-490.0f, -490.0f}, {-500.0f, -490.0f}};
        require(breg.setRule("bird.crow", crowPoly, e), "crow poly");
        BirdInput bi;
        bi.clock.seconds = 5.0;
        bi.clock.day_fraction = 0.5;
        bi.clock.jumped = true;
        bi.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
        bi.spawnFilter = {};
        bworld->advance(bi);
        require(!bworld->poses().empty(), "bird baseline populated");
        bi.clock.seconds = 5.0;
        bi.clock.jumped = false;
        bi.spawnFilter = breg.makeSpawnFilter();
        bworld->advance(bi);
        require(bworld->poses().empty(), "0 birds remain outside changed polygon");
        crowPoly.polygonXZ = {{-300, -300}, {300, -300}, {300, 300}, {-300, 300}};
        require(breg.setRule("bird.crow", crowPoly, e), "restore local habitat");
        bi.spawnFilter = breg.makeSpawnFilter();
        bworld->advance(bi);
        require(!bworld->poses().empty(), "local flock restored");
        bi.viewer.at = Vec3(5000, 0, 5000);
        bi.clock.seconds += 0.5;
        bworld->advance(bi);
        require(!bworld->poses().empty(), "flock retained when no new home qualifies");
        for (const auto& bird : bworld->poses()) {
            require(breg.allowsPoint("bird.crow", bird.at.x, bird.at.z),
                    "far viewer cannot move the flock to a forbidden home");
        }
    }

    // 4. Real makeAnimalWorld() test: a live population is rebuilt from the same
    // deterministic candidates and a restrictive rule removes every out-of-region record.
    {
        const std::string wolfJson = readText("RayTrophiStudio/assets/fauna/animals/wolf.json");
        auto animal = makeAnimalWorld();
        require(animal->setSpecies(wolfJson, err), "wolf: " + err);
        AnimalSettings cfg;
        cfg.seed = 37;
        cfg.density = 2.0f;
        cfg.region_m = 1000.0f;
        animal->configure(cfg);
        AnimalInput ai;
        ai.clock.seconds = 0.0;
        ai.clock.day_fraction = 0.5f;
        ai.clock.jumped = true;
        ai.viewer.at = Vec3(0.0f, 0.0f, 0.0f);
        animal->advance(ai);
        require(animal->stats().records > 0, "animals baseline populated");
        SpeciesHabitatRule nowhere;
        nowhere.kind = HabitatRegionKind::Polygon;
        nowhere.polygonXZ = {{10000.0f, 10000.0f}, {10010.0f, 10000.0f},
                             {10010.0f, 10010.0f}, {10000.0f, 10010.0f}};
        HabitatRegionRegistry areg;
        require(areg.setRule("animal.wolf", nowhere, err), "wolf distant polygon");
        ai.clock.seconds = 0.0;
        ai.clock.jumped = false;
        ai.spawnFilter = areg.makeSpawnFilter();
        animal->advance(ai);
        require(animal->stats().records == 0,
                "animal living records removed outside changed region");
    }

    // 5. Real makeFishWorld() test: the same region rule is applied to fish schools.
    {
        auto fish = makeFishWorld();
        require(fish->setSpecies(readText("RayTrophiStudio/assets/fauna/fish/trout.json"), err),
                "trout: " + err);
        FishSettings cfg;
        cfg.enabled = true;
        cfg.seed = 23;
        cfg.density = 1.0f;
        cfg.max_fish = 200;
        fish->configure(cfg);
        FishInput fi;
        fi.clock.seconds = 0.0;
        fi.clock.day_fraction = 0.5f;
        fi.clock.jumped = true;
        fi.volume.center = Vec3(0.0f, 0.0f, 0.0f);
        fi.volume.half_extent = Vec3(20.0f, 4.0f, 20.0f);
        fi.volume.surface_y = 2.0f;
        fi.volume.bed_y = -2.0f;
        fish->advance(fi);
        require(!fish->poses().empty(), "fish baseline populated");
        SpeciesHabitatRule nowhere;
        nowhere.kind = HabitatRegionKind::Polygon;
        nowhere.polygonXZ = {{10000.0f, 10000.0f}, {10010.0f, 10000.0f},
                             {10010.0f, 10010.0f}, {10000.0f, 10010.0f}};
        HabitatRegionRegistry freg;
        require(freg.setRule("fish.trout", nowhere, err), "trout distant polygon");
        fi.clock.seconds = 0.0;
        fi.clock.jumped = false;
        fi.spawnFilter = freg.makeSpawnFilter();
        fish->advance(fi);
        require(fish->poses().empty(), "fish schools removed outside changed region");
    }

    // Exercise the same catalog transaction as the three biome setters.
    const auto biomes = nlohmann::json::parse(
        readText("RayTrophiStudio/assets/fauna/biome_presets.json")).at("presets");
    auto checkSelection = [&](const std::string& group, auto factory) {
        auto baselineWorld = factory();
        require(readSpeciesFiles(group, *baselineWorld, err), "read group " + group);
        for (const auto& biome : biomes) {
            auto flags = nlohmann::json::object();
            for (const auto& sp : baselineWorld->species()) {
                flags[sp.id] = false;
            }
            for (const auto& id : biome.at(group)) {
                flags.at(id.get<std::string>()) = true;
            }
            auto selected = factory();
            require(selectSpecies(group, flags, *selected, err), "apply biome " + group);
            require(selected->species().size() == flags.size(), "keep catalog indices");
            for (const auto& sp : selected->species()) {
                require(flags.at(sp.id) == sp.enabled, "world selection " + sp.id);
            }
        }
        const auto before = projectSpecies;
        auto rejected = factory();
        require(!selectSpecies(group, {{"invalid.missing", true}}, *rejected, err),
                "unknown biome species rejected");
        require(projectSpecies == before, "invalid edit preserves project catalog");
    };
    checkSelection("animals", makeAnimalWorld);
    checkSelection("birds", makeBirdWorld);
    checkSelection("fish", makeFishWorld);

    std::cout << "PASS fauna_habitat_regions_test (" << g_checks
              << " checks, real InsectWorld + BirdWorld + AnimalWorld + FishWorld)\n";
    return 0;
}
