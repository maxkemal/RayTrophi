#version 450
#extension GL_GOOGLE_include_directive : require
#define FAUNA_LIGHT
#include "fauna_common.glsl"

// Insects without any mesh: body, wings, legs and halo come from gl_VertexIndex.
layout(location = 0) in vec4 inPlace; // xyz, scale
layout(location = 1) in vec4 inPose;  // yaw, pitch, roll, wing angle
layout(location = 2) in vec4 inExtra; // glow, species, seed 0..1, 0

layout(push_constant) uniform Detail {
    uint rings;    // along the body
    uint sides;    // around the body
    uint segments; // along one wing
    uint limbs;    // 1 = legs and antennae
    uint halo;     // 1 = only the glow quads
} detail;

layout(location = 0) out vec3 vNormal;
layout(location = 1) out vec2 vUv;           // body: along, around; wing: along, across; halo: -1..1
layout(location = 2) flat out uvec2 vPart;   // 0 body, 1 wing, 2 limb, 3 halo; species
layout(location = 3) flat out vec3 vSun;     // radiance that reaches the insect
layout(location = 4) flat out vec3 vSkyUp;
layout(location = 5) flat out vec3 vSkyDown;
layout(location = 6) flat out vec2 vGlowSeed;

mat3 bodyRotation(vec3 a) { // yaw 0 faces +Z, positive pitch raises the head
    float cy = cos(a.x), sy = sin(a.x), cp = cos(a.y), sp = sin(a.y), cr = cos(a.z), sr = sin(a.z);
    mat3 yaw = mat3(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy);
    mat3 pitch = mat3(1.0, 0.0, 0.0, 0.0, cp, -sp, 0.0, sp, cp);
    mat3 roll = mat3(cr, sr, 0.0, -sr, cr, 0.0, 0.0, 0.0, 1.0);
    return yaw * pitch * roll;
}

// Abdomen, thorax, head: radius as a share of half the body width, t = 0 at the tail.
float bodyRadius(float t) {
    float abdomen = 0.85 * sqrt(max(1.0 - pow((t - 0.28) / 0.29, 2.0), 0.0));
    float thorax = 1.00 * sqrt(max(1.0 - pow((t - 0.66) / 0.17, 2.0), 0.0));
    float head = 0.70 * sqrt(max(1.0 - pow((t - 0.89) / 0.11, 2.0), 0.0));
    return max(max(abdomen, thorax), max(head, t > 0.02 && t < 0.98 ? 0.22 : 0.0));
}


layout(location=4) in vec4 oldPlace;
layout(location=5) in vec4 oldPose;
layout(location=11) out vec4 motionNow;
layout(location=12) out vec4 motionOld;

void main() {
    motionNow = motionOld = vec4(0);
    uint species = min(uint(inExtra.y + 0.5), uint(FAUNA_MAX_LOOKS - 1));
    InsectLook look = frame.looks[species];
    float bodyL = look.body.w, bodyW = look.wing.w, wingL = look.edge.w, wingW = look.glow.w;
    int index = gl_VertexIndex;
    vec3 centre = inPlace.xyz + vec3(0.0, 0.6 * bodyW * inPlace.w, 0.0);
    float distance_m = max(length(centre - frame.eye.xyz), 0.01);
    float pixel = distance_m / max(frame.eye.w, 1.0); // metres one pixel covers here

    vNormal = vec3(0.0, 1.0, 0.0);
    vUv = vec2(0.0);
    vPart = uvec2(0u, species);
    vSun = vSkyUp = vSkyDown = vec3(0.0);
    vGlowSeed = inExtra.xz;

    if (detail.halo != 0u) {
        vec2 corner = kQuad[index] * 2.0 - 1.0;
        float wanted = 1.5 * bodyL * inPlace.w;
        float radius = max(wanted, 2.0 * pixel);
        vec3 ahead = (centre - frame.eye.xyz) / distance_m;
        vec3 right = normalize(cross(ahead, abs(ahead.y) > 0.99 ? vec3(1, 0, 0) : vec3(0, 1, 0)));
        vec3 up = cross(right, ahead);
        vec3 p = centre + (right * corner.x + up * corner.y) * radius;
        vUv = corner;
        vPart.x = 3u;
        // The same light however few pixels carry it.
        vGlowSeed.x *= (wanted * wanted) / (radius * radius);
        gl_Position = frame.viewProj * vec4(p, 1.0);
        return;
    }

    vSun = frame.sunRadiance.rgb * smoothstep(-0.02, 0.02, frame.sunDir.y) * sunVisibility(centre);
    vSkyUp = skyRadiance(vec3(0.0, 1.0, 0.0));
    vSkyDown = 0.25 * vSkyUp + 0.06 * vSun; // light the ground sends back

    // Never thinner than a pixel can show, but at most twice the true size.
    float size = inPlace.w * clamp(0.8 * pixel / max(0.5 * max(bodyL, 2.0 * wingL) * inPlace.w, 1e-5), 1.0, 2.0);
    mat3 rot = bodyRotation(inPose.xyz);
    vec3 p = vec3(0.0), n = vec3(0.0, 1.0, 0.0);

    int bodyCount = int(detail.rings * detail.sides * 6u);
    int wings = int(look.shape.x + 0.5) * 2;
    int wingCount = 4 * int(detail.segments * 6u);
    if (index < bodyCount) {
        int cell = index / 6;
        vec2 c = kQuad[index % 6];
        float t = (float(cell / int(detail.sides)) + c.x) / float(detail.rings);
        float a = (float(cell % int(detail.sides)) + c.y) / float(detail.sides) * 2.0 * PI;
        float r = 0.5 * bodyW * bodyRadius(t);
        float dt = 0.04;
        float slope = 0.5 * bodyW * (bodyRadius(min(t + dt, 1.0)) - bodyRadius(max(t - dt, 0.0))) / (2.0 * dt * bodyL);
        vec3 ring = vec3(cos(a), sin(a), 0.0);
        p = ring * r + vec3(0.0, 0.0, (t - 0.5) * bodyL);
        n = normalize(vec3(ring.xy, -clamp(slope, -2.0, 2.0)));
        vUv = vec2(t, a / (2.0 * PI));
    } else if (index < bodyCount + wingCount) {
        int local = index - bodyCount;
        int perWing = int(detail.segments * 6u);
        int wing = local / perWing;
        if (wing >= wings) {
            gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
            return;
        }
        int cell = (local % perWing) / 6;
        vec2 c = kQuad[local % 6];
        float side = (wing & 1) == 0 ? 1.0 : -1.0;
        bool hind = wing >= 2;
        float s = (float(cell) + c.x) / float(detail.segments);
        float v = c.y * 2.0 - 1.0;
        // Broad scaled wings open toward the tip, membranes are narrow ovals.
        float broad = pow(max(s, 0.0), 0.55) * sqrt(max(1.0 - pow(s, 5.0), 0.0));
        float oval = sqrt(max(1.0 - pow(1.8 * s - 0.9, 2.0) * 1.15, 0.0)) + 0.12 * (1.0 - s);
        float chord = 0.5 * wingW * mix(broad, oval, look.shape.y);
        float length_m = wingL * (hind ? 0.85 : 1.0);
        float sweep = wings > 2 ? (hind ? -0.38 : 0.22) : -0.08;
        float beat = inPose.w * (hind ? 0.94 : 1.0);
        float along = s * length_m;
        vec3 hinge = vec3(side * 0.30 * bodyW, 0.32 * bodyW, (hind ? 0.06 : 0.17) * bodyL);
        // The tip lags behind the root while the wing beats.
        float bend = beat - 0.22 * s * s * sign(beat) * min(abs(beat), 0.6);
        p = hinge + vec3(side * along * cos(bend), along * sin(bend), sweep * along + v * chord);
        n = normalize(vec3(-side * sin(bend), cos(bend), 0.0));
        vUv = vec2(s, v);
        vPart.x = 1u;
    } else {
        // Six legs and two antennae, one thin triangle each.
        int local = index - bodyCount - wingCount;
        int limb = local / 3, corner = local % 3;
        float side = (limb & 1) == 0 ? 1.0 : -1.0;
        float thick = 0.05 * bodyW;
        vec3 root, tip;
        if (limb < 6) {
            float z = (float(limb / 2) - 1.0) * 0.10 * bodyL + 0.14 * bodyL;
            root = vec3(side * 0.30 * bodyW, -0.25 * bodyW, z);
            tip = vec3(side * 1.25 * bodyW, -0.60 * bodyW, z + (float(limb / 2) - 1.0) * 0.12 * bodyL);
        } else {
            root = vec3(side * 0.12 * bodyW, 0.20 * bodyW, 0.44 * bodyL);
            tip = vec3(side * 0.60 * bodyW, 0.75 * bodyW, 0.78 * bodyL);
        }
        p = corner == 2 ? tip : root + vec3(0.0, 0.0, corner == 0 ? -thick : thick);
        vPart.x = 2u;
    }

    vNormal = rot * n;
    vec4 world = vec4(centre + rot * (p * size), 1.0);
    gl_Position = frame.viewProj * world;
    if (oldPlace.w > 0.0 && vPart.x != 1u) {
        vec3 oldCentre = oldPlace.xyz + vec3(0.0, 0.6 * bodyW * oldPlace.w, 0.0);
        float oldPixel = max(length(oldCentre - frame.previousEye.xyz), 0.01)
                       / max(frame.previousEye.w, 1.0);
        float span = 0.5 * max(bodyL, 2.0 * wingL) * oldPlace.w;
        float oldSize = oldPlace.w * clamp(0.8 * oldPixel / max(span, 1e-5), 1.0, 2.0);
        vec3 oldWorld = oldCentre + bodyRotation(oldPose.xyz) * (p * oldSize);
        motionNow = frame.motionCurrent * world;
        motionOld = frame.motionPrevious * vec4(oldWorld, 1);
    }
}
