#include "Api/RtApiGameInputRecord.h"

#include "Game/GameRuntime.h"
#include "Game/InputRecorder.h"
#include "RtApiInternal.h"

#include <cmath>
#include <exception>
#include <string>
#include "Api/RtApiProject.h"

namespace rtapi {

namespace {

// Same guard as game.input_inject.
Result requireLivePlayer() {
#ifndef RT_PLAYER
    if (!Game::playtestActive()) {
        return Result::fail("start Studio Playtest before recording or replaying player input");
    }
    if (Game::playtest().ejected) {
        return Result::fail("possess the Playtest character before recording or replaying");
    }
#endif
    return Result::success();
}

bool readNumber(const nlohmann::json &config, const char *key, double &out, std::string &error) {
    const auto it = config.find(key);
    if (it == config.end()) {
        return true;
    }
    if (!it->is_number() || !std::isfinite(it->get<double>()) || it->get<double>() < 0.0) {
        error = std::string(key) + " must be a finite number >= 0";
        return false;
    }
    out = it->get<double>();
    return true;
}

bool readBool(const nlohmann::json &config, const char *key, bool &out, std::string &error) {
    const auto it = config.find(key);
    if (it == config.end()) {
        return true;
    }
    if (!it->is_boolean()) {
        error = std::string(key) + " must be a boolean";
        return false;
    }
    out = it->get<bool>();
    return true;
}

bool readPath(const nlohmann::json &config, std::string &path, std::string &error) {
    const auto it = config.find("path");
    if (it == config.end() || !it->is_string() || it->get_ref<const std::string &>().empty()) {
        error = "path must be a non-empty string";
        return false;
    }
    path = it->get<std::string>();
    return true;
}

} // namespace

Result gameInputRecordCommand(const std::string &operation, const nlohmann::json &config,
                              nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("game.input_record config must be an object");
    }
    const bool read_only = operation == "status" || operation == "replay_status";
    if (!read_only && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    try {
        std::string error;
        if (operation == "status") {
            output = Game::inputRecordStatus();
            return Result::success();
        }
        if (operation == "replay_status") {
            output = Game::inputReplayStatus();
            return Result::success();
        }
        if (operation == "start") {
            if (const auto guard = requireLivePlayer(); !guard.ok) {
                return guard;
            }
            Game::InputRecordStartOptions options;
            options.scene = currentProjectPath();
            if (const auto it = config.find("watch"); it != config.end()) {
                if (!it->is_array()) {
                    return Result::fail("watch must be an array of \"scope:name\" strings");
                }
                for (const auto &entry : *it) {
                    if (!entry.is_string()) {
                        return Result::fail("watch must be an array of \"scope:name\" strings");
                    }
                    options.watch.push_back(entry.get<std::string>());
                }
            }
            double every = options.checkpoint_every;
            double max_ticks = 0.0;
            if (!readNumber(config, "checkpoint_every", every, error) ||
                !readNumber(config, "max_ticks", max_ticks, error)) {
                return Result::fail(error);
            }
            if (every > 1e9 || max_ticks > 1e12) {
                return Result::fail("checkpoint_every / max_ticks out of range");
            }
            options.checkpoint_every = static_cast<int>(every);
            options.max_ticks = static_cast<std::uint64_t>(max_ticks);
            if (!Game::inputRecordStart(options, error)) {
                return Result::fail(error);
            }
            output = Game::inputRecordStatus();
            return Result::success();
        }
        if (operation == "stop") {
            if (!Game::inputRecordStop(output, error)) {
                return Result::fail(error);
            }
            return Result::success();
        }
        if (operation == "save") {
            std::string path;
            if (!readPath(config, path, error) || !Game::inputRecordSave(path, output, error)) {
                return Result::fail(error);
            }
            return Result::success();
        }
        if (operation == "load") {
            std::string path;
            if (!readPath(config, path, error) || !Game::inputRecordLoad(path, output, error)) {
                return Result::fail(error);
            }
            return Result::success();
        }
        if (operation == "replay") {
            if (const auto guard = requireLivePlayer(); !guard.ok) {
                return guard;
            }
            Game::InputReplayOptions options;
            if (!readNumber(config, "position_tolerance_m", options.position_tolerance_m,
                            error) ||
                !readNumber(config, "angle_tolerance_rad", options.angle_tolerance_rad, error) ||
                !readBool(config, "use_recorded_dt", options.use_recorded_dt, error) ||
                !readBool(config, "align_start", options.align_start, error)) {
                return Result::fail(error);
            }
            if (config.contains("path")) {
                std::string path;
                nlohmann::json info;
                if (!readPath(config, path, error) || !Game::inputRecordLoad(path, info, error)) {
                    return Result::fail(error);
                }
            }
            if (!Game::inputReplayStart(options, output, error)) {
                return Result::fail(error);
            }
            return Result::success();
        }
        if (operation == "replay_stop") {
            if (!Game::inputReplayStop(output, error)) {
                return Result::fail(error);
            }
            return Result::success();
        }
        return Result::fail("game.input_record operation must be start, stop, status, save, "
                            "load, replay, replay_stop or replay_status");
    } catch (const std::exception &e) {
        return Result::fail(std::string("game.input_record: ") + e.what());
    }
}

} // namespace rtapi
