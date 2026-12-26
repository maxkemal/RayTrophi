#version 450
#extension GL_GOOGLE_include_directive : require
#define FAUNA_LIGHT
#include "fauna_common.glsl"

// Creatures without a mesh (fauna_shape.glsl), their ground shadow and their footprints.
layout(location = 0) in vec4 inPlace; // xyz between the feet, scale
layout(location = 1) in vec4 inGait;  // yaw, stride phase, stride length (m), speed (m/s)
layout(location = 2) in vec4 inUp;    // ground normal, species
layout(location = 3) in vec4 inMood;  // neck -1 on the ground .. +1 watchful, lying 0..1, seed 0..1, 0

layout(push_constant) uniform Detail {
    uint rings;
    uint sides;
    uint unused0;
    uint unused1;
    uint shadow; // 1 = the soft shadow on the ground
} detail;

layout(location = 0) out vec3 vNormal;
layout(location = 1) out vec3 vAlbedo;
layout(location = 2) out vec3 vLocal;
layout(location = 3) out vec3 vSun;
layout(location = 4) flat out vec3 vSkyUp;
layout(location = 5) flat out vec3 vSkyDown;
layout(location = 6) flat out vec2 vKind; // 0 body, 1 shadow; shadow strength

void ground(BeastLook look) {
    float S = look.coat.w, L = look.belly.w, C = min(look.legs.w, 0.8 * S);
    vec3 up = normalize(inUp.xyz);
    vec3 ahead = vec3(sin(inGait.x), 0.0, cos(inGait.x));
    ahead = normalize(ahead - up * dot(ahead, up));
    mat3 rot = mat3(cross(up, ahead), up, ahead);

    float lie = clamp(inMood.y, 0.0, 1.0);
    vNormal = up;
    vAlbedo = vSun = vec3(0.0);
    if (inMood.w < -0.5) {
        vec2 q = kQuad[gl_VertexIndex] * 2.0 - 1.0;
        vec3 at = inPlace.xyz + up * 0.003 + rot * vec3(q.x * 0.056, 0, q.y * 0.092);
        vLocal = vec3(q, 0);
        vSkyDown = vec3(0);
        vKind = vec2(1, inPlace.w * (inMood.w < -2.5 ? 0.46 : inMood.w < -1.5 ? 0.82 : 0.64));
        gl_Position = frame.viewProj * vec4(at, 1);
        gl_Position.z -= 0.000002 * gl_Position.w;
        return;
    }
    // Animals are not in the scene's shadow maps: a soft ellipse away from the sun instead.
    vec2 corner = kQuad[gl_VertexIndex] * 2.0 - 1.0;
    vec3 sun = frame.sunDir.xyz;
    vec3 away = -(sun - up * dot(sun, up)) / max(dot(sun, up), 0.45);
    float seen = sunVisibility(inPlace.xyz + up * 0.5 * S * inPlace.w) * smoothstep(0.0, 0.12, sun.y);
    vec3 light = frame.sunRadiance.rgb * seen * max(sun.y, 0.0) / PI;
    float direct = dot(light, vec3(0.33)), sky = dot(vSkyUp, vec3(0.33));
    float tall = S * mix(1.0, 0.45, lie) * inPlace.w;
    vec3 p = inPlace.xyz + up * 0.03 + away * tall * 0.45 * seen + rot * vec3(corner.x * 0.42 * C + corner.x * 0.12 * L, 0.0, corner.y * 0.62 * L) * inPlace.w * 1.25;
    vLocal = vec3(corner, 0.0);
    vKind = vec2(1.0, (0.30 * sky + 0.85 * direct) / max(sky + direct, 1e-5));
    gl_Position = frame.viewProj * vec4(p, 1.0);
    gl_Position.z -= 0.00002 * gl_Position.w;
}

layout(location=4) in vec4 oldPlace;
layout(location=5) in vec4 oldPose;
layout(location=6) in vec4 oldUp;
layout(location=7) in vec4 oldMood;
layout(location=11) out vec4 motionNow;
layout(location=12) out vec4 motionOld;

void main() {
    motionNow = motionOld = vec4(0);
    BeastLook look = frame.beasts[min(uint(inUp.w + 0.5), uint(FAUNA_MAX_ANIMALS - 1))];
    vSkyUp = skyRadiance(vec3(0.0, 1.0, 0.0));
    vSkyDown = 0.22 * vSkyUp;
    if (detail.shadow != 0u) {
        ground(look);
        return;
    }
    if (detail.rings == 0u) {
        // Two camera-facing wing triangles below five pixels. Keep depth and lighting.
        mat3 axes = transpose(mat3(frame.viewProj));
        float side = gl_VertexIndex < 3 ? -1.0 : 1.0;
        int point = gl_VertexIndex % 3;
        vec2 q = point == 0 ? vec2(0,-0.18) : point == 1 ? vec2(side*0.5,0.16) : vec2(0,0.10);
        vec3 at = inPlace.xyz + inUp.w * (normalize(axes[0])*q.x + normalize(axes[1])*q.y);
        vNormal = vec3(0,1,0);
        vAlbedo = inMood.rgb;
        vLocal = vec3(q,0);
        vSun = frame.sunRadiance.rgb * smoothstep(0.0,0.12,frame.sunDir.y);
        vKind = vec2(0);
        gl_Position = frame.viewProj * vec4(at,1);
        return;
    }
    FaunaPoint p = faunaShape(gl_VertexIndex, int(detail.rings), int(detail.sides), inPlace, inGait, inUp, inMood, look);
    if (inMood.w < 0.5) vSkyDown += 0.06 * frame.sunRadiance.rgb * max(frame.sunDir.y, 0.0);
    vNormal = p.normal;
    vAlbedo = p.albedo;
    vLocal = p.local;
    vSun = frame.sunRadiance.rgb * smoothstep(-0.02, 0.02, frame.sunDir.y) * sunVisibility(p.world);
    vKind = vec2(0.0);
    gl_Position = frame.viewProj * vec4(p.world, 1.0);
    if (oldPlace.w > 0.0) {
        FaunaPoint old = faunaShape(gl_VertexIndex, int(detail.rings), int(detail.sides),
                                    oldPlace, oldPose, oldUp, oldMood, look);
        motionNow = frame.motionCurrent * vec4(p.world, 1);
        motionOld = frame.motionPrevious * vec4(old.world, 1);
    }
}
