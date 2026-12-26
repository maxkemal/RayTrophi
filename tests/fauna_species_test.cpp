#include "InsectSpecies.h"
#include "LiveWorld/EntityKey.h"
#include "json.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using Fauna::Insects::InsectSpecies;
using Fauna::Insects::evaluateWindows;
using Fauna::Insects::loadInsectSpeciesFile;
using Fauna::Insects::parseInsectSpecies;
using Json = nlohmann::json;

namespace {

int g_checks = 0;

void require(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

std::string readText(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    require(f.is_open(), "open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct BadCase {
    std::string name;
    std::string expected_field;
    std::string payload;
};

} // namespace

int main(int argc, char** argv) {
    const std::string assets_dir = argc > 1 ? argv[1] : "RayTrophiStudio/assets/fauna/insects";
    const std::string butterfly_path = assets_dir + "/butterfly.json";
    const std::string firefly_path = assets_dir + "/firefly.json";

    // 1. Valid assets: butterfly and firefly.
    InsectSpecies butterfly;
    std::string error;
    require(loadInsectSpeciesFile(butterfly_path, butterfly, error),
            "load butterfly.json: " + error);
    require(butterfly.id == "insect.butterfly", "butterfly.id");
    require(butterfly.source_id == LiveWorld::sourceId("insect.butterfly"),
            "butterfly.source_id");
    require(std::fabs(butterfly.attraction.absent_factor - 0.3f) < 1e-5f,
            "butterfly absent_factor 0.3");
    require((butterfly.attraction.kind_mask & Fauna::kindBit(Fauna::AttractorKind::Flower)) != 0,
            "butterfly wants flower");
    require(butterfly.look.wing_pairs == 2, "butterfly wing_pairs == 2");
    require(evaluateWindows(butterfly.activity.hour, 0.5f) > 0.99f, "butterfly active at noon");
    require(evaluateWindows(butterfly.activity.hour, 0.0f) < 0.01f,
            "butterfly inactive at midnight");

    InsectSpecies firefly;
    require(loadInsectSpeciesFile(firefly_path, firefly, error),
            "load firefly.json: " + error);
    require(firefly.id == "insect.firefly", "firefly.id");
    require(firefly.source_id == LiveWorld::sourceId("insect.firefly"), "firefly.source_id");
    require(firefly.look.glow_color.y > 0.9f, "firefly glows");
    require(firefly.glow_pulse_hz > 0.0f, "firefly pulse");
    require(evaluateWindows(firefly.activity.hour, 0.0f) > 0.99f, "firefly active at midnight");
    require(evaluateWindows(firefly.activity.hour, 0.5f) < 0.01f, "firefly inactive at noon");

    const Fauna::SpeciesInfo binfo = butterfly.toInfo();
    require(binfo.id == butterfly.id && binfo.name == butterfly.name &&
                binfo.look.wing_pairs == 2,
            "SpeciesInfo::toInfo preserves look");

    // 2. Build 22 malformed cases from a valid base document.
    const std::string base_text = readText(butterfly_path);
    const Json base = Json::parse(base_text);

    auto mutate = [&](auto fn) -> std::string {
        Json copy = base;
        fn(copy);
        return copy.dump();
    };

    const std::vector<BadCase> bad_cases = {
        {"bad_json_syntax", "json", "{not valid json"},
        {"root_not_object", "root", "[1,2,3]"},
        {"wrong_schema_version", "schema_version",
         mutate([](Json& j) { j["schema_version"] = 99; })},
        {"float_schema_version", "schema_version",
         mutate([](Json& j) { j["schema_version"] = 1.5; })},
        {"missing_id", "id", mutate([](Json& j) { j.erase("id"); })},
        {"empty_id", "id", mutate([](Json& j) { j["id"] = ""; })},
        {"name_wrong_type", "name", mutate([](Json& j) { j["name"] = 42; })},
        {"enabled_not_bool", "enabled", mutate([](Json& j) { j["enabled"] = "true"; })},
        {"density_negative", "density", mutate([](Json& j) { j["density"] = -0.5; })},
        {"density_is_bool", "density", mutate([](Json& j) { j["density"] = true; })},
        {"group_size_float", "group_size",
         mutate([](Json& j) { j["group_size"] = Json::array({1.2, 2.0}); })},
        {"flight_speed_inverted", "flight.speed_mps",
         mutate([](Json& j) { j["flight"]["speed_mps"] = Json::array({2.0, 1.0}); })},
        {"flight_height_wrong_len", "flight.height_m",
         mutate([](Json& j) { j["flight"]["height_m"] = Json::array({0.5}); })},
        {"activity_hour_not_array", "activity.hour",
         mutate([](Json& j) { j["activity"]["hour"] = 0.5; })},
        {"activity_hour_empty", "activity.hour",
         mutate([](Json& j) { j["activity"]["hour"] = Json::array(); })},
        {"activity_hour_non_monotone", "activity.hour",
         mutate([](Json& j) { j["activity"]["hour"] = Json::array({{0.5, 0.2, 0.7, 0.8}}); })},
        {"activity_temp_out_of_range", "activity.temperature_k",
         mutate([](Json& j) { j["activity"]["temperature_k"] = Json::array({10, 20, 30, 500}); })},
        {"attraction_unknown_kind", "attraction.kinds",
         mutate([](Json& j) { j["attraction"]["kinds"] = Json::array({"unicorn", "shrub"}); })},
        {"attraction_weights_mismatch", "attraction.weights",
         mutate([](Json& j) { j["attraction"]["weights"] = Json::array({1.0}); })},
        {"attraction_duplicate_kind", "attraction.kinds",
         mutate([](Json& j) { j["attraction"]["kinds"] = Json::array({"flower", "flower"}); })},
        {"water_required_zero_dist", "water.max_distance_m",
         mutate([](Json& j) {
             j["water"]["required"] = true;
             j["water"]["max_distance_m"] = 0.0;
         })},
        {"look_wing_color_bad_len", "look.wing_color",
         mutate([](Json& j) { j["look"]["wing_color"] = Json::array({0.5, 0.5}); })},
        {"look_wing_pairs_too_high", "look.wing_pairs",
         mutate([](Json& j) { j["look"]["wing_pairs"] = 3; })},
    };

    for (const BadCase& c : bad_cases) {
        InsectSpecies target = butterfly; // sentinel: must stay unchanged on failure
        std::string err;
        const bool ok = parseInsectSpecies(c.payload, target, err);
        require(!ok, c.name + " should be rejected");
        require(err.find(c.expected_field) != std::string::npos,
                c.name + " error '" + err + "' should name '" + c.expected_field + "'");
        require(target.id == butterfly.id && target.density == butterfly.density,
                c.name + " must leave destination unchanged on error");
    }

    std::cout << "PASS fauna_species_test (" << g_checks << " checks, " << bad_cases.size()
              << " malformed cases rejected)\n";
    return 0;
}
