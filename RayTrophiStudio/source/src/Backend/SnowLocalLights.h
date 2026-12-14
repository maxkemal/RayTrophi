#pragma once

namespace Backend {

// Last 20 vec4s of the scene pass frame buffer, after the surface packet.
struct SnowLocalLights {
    struct Lamp {
        float positionRange[4];
        float energyFalloff[4];
        float directionOuter[4];
        float boxMinInner[4];
        float boxMaxEnabled[4];
    };
    Lamp lamps[4];
};
static_assert(sizeof(SnowLocalLights) == 320);

} // namespace Backend
