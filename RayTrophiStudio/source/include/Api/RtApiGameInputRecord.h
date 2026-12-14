#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

#include <string>

namespace rtapi {

// Player input recording and replay (Game/InputRecorder.h), IPC game.input_record.
//   start {watch?, checkpoint_every?, max_ticks?}  -> begins recording controller input
//   stop                                           -> ends it, adds a final checkpoint
//   status                                         -> recording + last replay report
//   save {path} / load {path}                      -> JSON file ("rt_input_recording" v1)
//   replay {path?, position_tolerance_m?, angle_tolerance_rad?, use_recorded_dt?,
//           align_start?}                          -> replays through the virtual-input channel
//   replay_stop / replay_status
// start/replay need a possessed Studio Playtest (the Player always qualifies), like
// game.input_inject.
Result gameInputRecordCommand(const std::string &operation, const nlohmann::json &config,
                              nlohmann::json &output);

} // namespace rtapi
