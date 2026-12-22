#include "Audio/AudioRuntime.h"

#include "Audio/AcousticScene.h"
#include "Audio/AudioAuthoring.h"
#include "Audio/AudioService.h"
#include "Audio/AudioThunderBridge.h"
#include "Audio/AudioWaterVoices.h"
#include "Audio/AudioWeatherBridge.h"
#include "Camera.h"
#include "UIContext.h"
#include "scene_data.h"
#include "PerfProfile.h"
#include "Water/WaterFalls.h"
#include "Water/WaterWorld.h"

namespace audio {

void tickRuntime(UIContext& ctx, double transport_seconds, bool playing) {
    if (!ctx.scene.audio) {
        return;
    }
    // Per phase: player.advance.audio was 3.3 ms per call with no breakdown.
    {
        RTPERF_FRAME_SCOPE("audio.tick.transport");
        ctx.scene.audio->syncTransport(transport_seconds, playing);
    }
    {
        RTPERF_FRAME_SCOPE("audio.tick.sync_scene");
        syncScene(ctx);
    }
    if (!ctx.scene.camera) {
        {
            RTPERF_FRAME_SCOPE("audio.tick.acoustics");
            tickSceneAcoustics(ctx);
        }
        RTPERF_FRAME_SCOPE("audio.tick.thunder");
        tickCloudThunder(ctx);
        return;
    }
    const auto& camera = *ctx.scene.camera;
    const Vec3 direction = camera.lookat - camera.lookfrom;
    {
        RTPERF_FRAME_SCOPE("audio.tick.listener");
        ctx.scene.audio->listener(camera.lookfrom.x, camera.lookfrom.y, camera.lookfrom.z,
                                  direction.x, direction.y, direction.z,
                                  camera.vup.x, camera.vup.y, camera.vup.z);
    }
    {
        RTPERF_FRAME_SCOPE("audio.tick.weather_reactions");
        tickWeatherReactions(ctx);
    }
    {
        RTPERF_FRAME_SCOPE("audio.tick.water");
        std::vector<WaterVoiceTarget> water;
        for (const Water::WaterSoundSource& s :
             Water::collectWaterSounds(Water::WaterWorld::global(), camera.lookfrom)) {
            water.push_back({s.key, {s.position.x, s.position.y, s.position.z},
                             s.gain, s.pitch, s.minDistance, s.maxDistance});
        }
        ctx.scene.audio->tickWater(water);
    }
    {
        RTPERF_FRAME_SCOPE("audio.tick.acoustics");
        tickSceneAcoustics(ctx);
    }
    RTPERF_FRAME_SCOPE("audio.tick.thunder");
    tickCloudThunder(ctx);
}

} // namespace audio
