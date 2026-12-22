#version 450
#extension GL_GOOGLE_include_directive : enable

#include "water_fall.glsl"

// W6b: the torn outer curtain and the spray cards of a waterfall
// (WaterFalls.h). Stateless: a card is a function of water time.

layout(location = 0) in vec4 inPosKind; // w: 0 = curtain, 1 = haze, 2 = splash
layout(location = 1) in vec4 inA;       // curtain: fall direction, seconds since the lip | card: launch velocity, life
layout(location = 2) in vec4 inB;       // curtain: outward normal, metres fallen | card: corner xy, size, phase
layout(location = 3) in vec4 inC;       // curtain: across, half width, unit discharge, strength
                                        // card: pool height, half spread, across angle, strength

layout(push_constant) uniform RiverPush {
    mat4 viewProj;
    vec4 timeParams; // x = timeSeconds (wrapped)
    vec4 cameraDyn;  // xy = camera world XZ, z = dynamic waves live, w = camera world Y
} pc;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) flat out float outKind;
layout(location = 2) out vec4 outA; // curtain: fall direction, seconds | card: corner xy, age 0..1, opacity
layout(location = 3) out vec4 outB; // curtain: normal, metres fallen | card: pool height, size, seed, -
layout(location = 4) out vec4 outC; // curtain: across, half width, unit discharge, strength

float hash1(float n) {
    uint h = floatBitsToUint(n) * 1597334677u;
    h = (h ^ (h >> 15)) * 2246822519u;
    return float((h ^ (h >> 13)) & 0xffffffu) * (1.0 / 16777215.0);
}

void main() {
    vec3 cam = vec3(pc.cameraDyn.x, pc.cameraDyn.w, pc.cameraDyn.y);
    vec3 pos = inPosKind.xyz;
    outKind = inPosKind.w;
    if (inPosKind.w < 0.5) {
        outA = inA;
        outB = inB;
        outC = inC;
        // Thrown clear of the main sheet in tongues, wider the further it fell.
        float loose = waterFallBulge(inC.x * 1.13 + 7.0, inA.w * 0.97, pc.timeParams.x);
        float reach = (0.05 + 0.40 * smoothstep(0.0, 6.0, inB.w)) * smoothstep(0.0, 0.6, inB.w);
        pos += inB.xyz * ((0.35 + loose) * reach);
    } else {
        float life = max(inA.w, 0.1);
        float turns = pc.timeParams.x / life + inB.w;
        float age01 = fract(turns);
        float age = age01 * life;
        // Every life starts somewhere else along the foot of the fall.
        float seed = floor(turns) + inB.w * 511.0;
        float lat = (hash1(seed + 0.37) * 2.0 - 1.0) * inC.y;
        float vary = 0.7 + 0.6 * hash1(seed + 0.71);
        bool splash = inPosKind.w > 1.5;
        vec3 side = vec3(cos(inC.z), 0.0, sin(inC.z));
        pos += side * lat;
        // Drag: the haze slows to the air it is in, the splash hardly does.
        float drag = splash ? 0.35 : 0.9;
        float travel = (1.0 - exp(-drag * age)) / drag;
        pos.xz += inA.xz * vary * travel;
        pos += side * (hash1(seed + 0.13) - 0.5) * (splash ? 1.2 : 0.5) * age;
        pos.y += inA.y * vary * travel - (splash ? 0.5 * 9.81 * age * age * 0.85 : 0.0);
        float size = inB.z * (splash ? 0.55 + 0.9 * age01 : 0.45 + 1.1 * age01);
        // Splash leaves the water as a dense clump, haze gathers and thins.
        float alpha = splash
            ? smoothstep(0.0, 0.06, age01) * (1.0 - age01) * 0.75
            : smoothstep(0.0, 0.22, age01) * (1.0 - smoothstep(0.4, 1.0, age01)) * 0.30;
        alpha *= clamp(0.4 + 0.6 * inC.w, 0.0, 1.0);

        vec3 view = pos - cam;
        float dist = max(length(view), 1e-3);
        view /= dist;
        // A card filling the screen costs a full-screen pass and hides the scene.
        alpha *= smoothstep(0.6, 2.0, dist / max(size, 1e-3));
        vec3 right = cross(view, vec3(0.0, 1.0, 0.0));
        float rl = length(right);
        right = rl > 1e-3 ? right / rl : vec3(1.0, 0.0, 0.0);
        vec3 up = cross(right, view);
        float spin = hash1(seed + 0.91) * 6.2831853;
        vec2 corner = inB.xy;
        vec2 r = vec2(corner.x * cos(spin) - corner.y * sin(spin), corner.x * sin(spin) + corner.y * cos(spin));
        // Splashes are drawn out along their flight.
        pos += (right * r.x + up * r.y * (splash ? 1.35 : 0.8)) * (alpha > 0.002 ? size : 0.0);
        outA = vec4(corner, age01, alpha);
        outB = vec4(inC.x, size, hash1(seed + 0.53), 0.0);
        outC = inC;
    }
    outWorldPos = pos;
    gl_Position = pc.viewProj * vec4(pos, 1.0);
}
