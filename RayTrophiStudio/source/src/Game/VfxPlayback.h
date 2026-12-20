#pragma once

#include "Game/VfxAsset.h"
#include "Game/TransientVfx.h"

namespace Game::TransientVfx {
std::vector<Instance> visibleForRaster(uint32_t& automaticMask);

struct PlaybackStats {
    uint32_t requests{}, unique{}, hits{}, uploads{}, ready{}, layers{}, workers{};
    uint64_t bytes{}, mappedBytes{};
    double waitMs{}, readMs{}, decodeMs{};
};

#ifndef __ANDROID__
struct Playback;
std::shared_ptr<Playback> startPlayback(const Asset&, unsigned slots, unsigned workers);
uint32_t playbackWorkers(const Playback&);
void planPlayback(Playback&, const std::vector<uint32_t>& demand,
                  const std::vector<uint32_t>& predictions);
const char* takeFrame(Playback&, const std::vector<uint32_t>& demand, uint32_t& frame,
                      std::vector<uint8_t>& data, uint32_t& count, PlaybackStats& stats);
#endif
void reportPlayback(size_t resident, uint64_t bytes, uint32_t draws,
                    const std::string& issue, const PlaybackStats& stats);
} // namespace Game::TransientVfx
