#include "Api/RtApiGameFlow.h"

#include "Api/RtApiResult.h"
#include "Game/GameFlow.h"

#include <cmath>

namespace rtapi {

namespace {
// Reads an optional non-negative integer; absent keeps the default.
bool optionalInt(const nlohmann::json &config, const char *key, double lo, double hi,
                 double &value, std::string &error) {
    if (!config.contains(key) || config[key].is_null()) {
        return true;
    }
    if (!config[key].is_number_integer() && !config[key].is_number_unsigned()) {
        error = std::string(key) + " must be an integer";
        return false;
    }
    const double v = config[key].get<double>();
    if (!std::isfinite(v) || v < lo || v > hi) {
        error = std::string(key) + " out of range";
        return false;
    }
    value = v;
    return true;
}
} // namespace

Result gameTrace(const nlohmann::json &config, nlohmann::json &output) {
    if (!config.is_object()) {
        return Result::fail("game.trace config must be an object");
    }
    std::string op = "status";
    if (config.contains("op")) {
        if (!config["op"].is_string()) {
            return Result::fail("game.trace op must be a string");
        }
        op = config["op"].get<std::string>();
    }
    std::string error;
    auto &trace = Game::trace();
    if (op == "start") {
        double max_frames = 600;
        if (!optionalInt(config, "max_frames", 1, 20000, max_frames, error)) {
            return Result::fail(error);
        }
        if (!trace.start(static_cast<int>(max_frames), error)) {
            return Result::fail(error);
        }
        output = trace.status();
        return Result::success();
    }
    if (op == "stop") {
        trace.stop();
        output = trace.status();
        return Result::success();
    }
    if (op == "status") {
        output = trace.status();
        return Result::success();
    }
    if (op == "read") {
        double since = 0;
        double limit = 2000;
        if (!optionalInt(config, "since", 0, 9e15, since, error) ||
            !optionalInt(config, "limit", 1, 20000, limit, error)) {
            return Result::fail(error);
        }
        output = trace.read(static_cast<std::uint64_t>(since), static_cast<int>(limit));
        return Result::success();
    }
    return Result::fail("unknown game.trace op: " + op);
}

Result requestSceneLoad(const std::string &path, const nlohmann::json &spawn,
                        nlohmann::json &output) {
    std::string error;
    if (!Game::requestSceneLoad(path, spawn, output, error)) {
        return Result::fail(error);
    }
    return Result::success();
}

Result gameSaveProgress(const std::string &slot, nlohmann::json &output) {
    std::string error;
    return Game::saveProgress(slot, output, error) ? Result::success() : Result::fail(error);
}

Result gameLoadProgress(const std::string &slot, nlohmann::json &output) {
    std::string error;
    return Game::loadProgress(slot, output, error) ? Result::success() : Result::fail(error);
}

Result gameListProgress(nlohmann::json &output) {
    std::string error;
    return Game::listProgress(output, error) ? Result::success() : Result::fail(error);
}

Result gameDeleteProgress(const std::string &slot, nlohmann::json &output) {
    std::string error;
    return Game::deleteProgress(slot, output, error) ? Result::success() : Result::fail(error);
}

} // namespace rtapi
