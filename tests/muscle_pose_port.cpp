// Offline parity executable. Input matrices are indexed by the Python rig's names.
#include "Animation/BodyCage.h"
#include "Animation/MusclePose.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using Json = nlohmann::json;
using namespace MusclePose;

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Json read(const std::string& path) {
    std::ifstream file("RayTrophiStudio/assets/characters/" + path);
    check(file.is_open(), "Cannot open " + path);
    return Json::parse(file);
}

void checkFailures(const RigMotion::Rig& rig, const RigBody::Part& part, const Json& body,
                   const Json& profile, const Binding& binding, Revision revision) {
    Result result;
    std::string error;
    const Matrix identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    std::vector<Matrix> pose(rig.names.size(), identity);
    check(binding.evaluate(pose, revision, result, error), error);
    check(result.points.size() == binding.indices().size(), "sparse size");
    for (const auto changed : {Revision{2, 1, 1, 1}, Revision{1, 2, 1, 1},
                               Revision{1, 1, 2, 1}, Revision{1, 1, 1, 2}}) {
        check(!binding.evaluate(pose, changed, result, error) && error == "stale_binding"
              && result.points.empty() && result.coefficients.empty(), "revision guard");
    }
    pose[0][0] = std::numeric_limits<double>::quiet_NaN();
    check(!binding.evaluate(pose, revision, result, error), "nonfinite matrix accepted");
    pose.clear();
    check(!binding.evaluate(pose, revision, result, error), "empty pose accepted");

    Binding trial = binding;
    const Revision updated{1, 2, 1, 1};
    check(trial.ensureBound(rig, part, body, profile, updated, error), error);
    check(trial.matches(updated) && !trial.matches(revision), "cage not rebound");
    auto reject = [&](const Json& document, const Json& tissue, const std::string& expected) {
        check(!trial.bind(rig, part, document, tissue, revision, error), "invalid bind accepted");
        check(!trial.matches(revision) && trial.indices().empty(), "stale result after failure");
        check(error.find(expected) != std::string::npos, "wrong diagnostic: " + error);
    };
    auto bad = profile;
    bad["drivers"][0]["origin"] = "absent";
    reject(body, bad, "missing_attachment");
    bad = profile;
    bad["drivers"].push_back(profile.at("drivers").at(0));
    reject(body, bad, "duplicate_driver");
    bad = profile;
    bad["drivers"][0]["peak_mm"] = std::numeric_limits<double>::infinity();
    reject(body, bad, "nonfinite_number");
    auto malformed = body;
    for (auto& form : malformed.at("muscles")) {
        if (form.at("name") == profile.at("drivers").at(0).at("name")) {
            form["to"] = form.at("from");
            break;
        }
    }
    reject(malformed, profile, "invalid_length");
    check(trial.bind(rig, part, body, profile, revision, error), error);
    check(trial.indices() == binding.indices(), "rebind changed mask order");
}

void run() {
    const auto body = read("bodies/horse.json");
    RigMotion::Rig rig;
    std::string error;
    check(RigMotion::readRig(read("rigs/horse.json"), rig, error), error);
    std::vector<RigBody::Part> parts;
    check(RigBody::build(body, rig, 2, parts, error), error);
    const auto part = std::find_if(parts.begin(), parts.end(), [](const auto& item) {
        return item.name == "Body";
    });
    check(part != parts.end(), "Body missing");
    Json profile;
    check(loadProfile("RayTrophiStudio/assets/characters/tissues/horse.json", profile, error),
          error);
    const Revision revision{1, 1, 1, 1};
    Binding binding;
    check(binding.ensureBound(rig, *part, body, profile, revision, error), error);
    checkFailures(rig, *part, body, profile, binding, revision);

    const auto input = Json::parse(std::cin);
    const auto names = input.at("names").get<std::vector<std::string>>();
    check(names.size() == rig.names.size(), "rig size mismatch");
    std::vector<std::size_t> order;
    for (const auto& name : rig.names) {
        const auto found = std::find(names.begin(), names.end(), name);
        check(found != names.end(), "missing joint " + name);
        order.push_back(static_cast<std::size_t>(found - names.begin()));
    }

    std::vector<Matrix> matrices(order.size());
    Result result;
    std::cout << "{\"vertices\":" << part->points.size()
              << ",\"ids\":" << Json(binding.indices()).dump() << ",\"frames\":[";
    bool first = true;
    for (const auto& frame : input.at("frames")) {
        check(frame.size() == order.size(), "invalid frame");
        for (std::size_t i = 0; i < order.size(); ++i) {
            const auto& values = frame.at(order[i]);
            check(values.size() == 12, "invalid matrix");
            matrices[i] = values.get<Matrix>();
        }
        check(binding.evaluate(matrices, revision, result, error), error);
        Json points = Json::array();
        for (const auto& p : result.points) {
            points.push_back({p.x, p.y, p.z});
        }
        if (!first) {
            std::cout << ',';
        }
        first = false;
        const Json row = {{"coefficients", result.coefficients}, {"points", std::move(points)}};
        std::cout << row.dump();
    }
    std::cout << "]}\n";
}
} // namespace

int main() {
    try {
        run();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
