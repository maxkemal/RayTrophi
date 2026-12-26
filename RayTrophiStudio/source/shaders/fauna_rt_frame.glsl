#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require

struct Stamp {
    vec4 centre;          // screen xy, pixel radius, range
    vec4 color;           // linear reflectance
    vec4 eyePhase;
    ivec2 corner;
    float facing;
    float spread;
    vec4 worldVisibility; // centre in scene space, direct sun visibility
    vec4 emission;
};

layout(buffer_reference, std430, buffer_reference_align = 16) buffer Wildlife {
    vec4 sunlight;
    vec4 ambient;
    vec4 sunView;
    vec4 sunWorld;
    Stamp stamps[];
};

// Bytes 40..71 remain live from tonemap.comp on the same pipeline layout.
// Only the debug controls and camera position in the prefix are repurposed.
layout(push_constant) uniform Overlay {
    uvec2 frameAddress;
    uint first;
    uint count;
    uvec2 tlasAddress;
    uint abi;
    layout(offset = 40) float postExposure;
    float postGamma;
    float postSaturation;
    float postColorTemperature;
    float postVignetteStrength;
    uint postToneMapping;
    uint postVignetteEnabled;
    float postCameraExposure;
} pc;
