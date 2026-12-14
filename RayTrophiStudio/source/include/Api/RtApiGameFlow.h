#pragma once
#include "Api/RtApiResult.h"
// Game flow API: playtest trace, scene-load queue, progress saves.
// Engine logic lives in Game/GameFlow.h; this layer validates JSON parameters.

#include "json.hpp"
#include <string>

namespace rtapi {


// op: start {max_frames?=600} | stop | status | read {since?, limit?}.
// The trace is recorded by the frame loop; this call never steps frames.
Result gameTrace(const nlohmann::json &config, nlohmann::json &output);

// Records a scene-load request (consumed by the host loop on a later frame).
// Studio never loads: output.deferred_in_studio is true.
Result requestSceneLoad(const std::string &path, const nlohmann::json &spawn,
                        nlohmann::json &output);

// Progress saves (Blackboard persistent scope + scene path), separate from the project.
Result gameSaveProgress(const std::string &slot, nlohmann::json &output);
Result gameLoadProgress(const std::string &slot, nlohmann::json &output);
Result gameListProgress(nlohmann::json &output);
Result gameDeleteProgress(const std::string &slot, nlohmann::json &output);

} // namespace rtapi
