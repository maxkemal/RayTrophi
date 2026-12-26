#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
#define FAUNA_LIGHT
#include "fauna_common.glsl"
#include "fauna_model.glsl"

layout(location=0) in vec4 place;
layout(location=1) in vec4 rotation;
layout(location=2) in uvec4 ref;
layout(location=3) in vec4 blend;
layout(location=0) out vec3 vNormal;
layout(location=1) out vec3 vAlbedo;
layout(location=2) out vec3 vView;
layout(location=3) out vec3 vSun;
layout(location=4) flat out vec3 vSkyUp;
layout(location=5) flat out vec3 vSkyDown;
layout(location=6) out float vRoughness;

layout(location=7) out vec2 vUv;
layout(location=10) flat out vec3 vTint;
layout(location=8) flat out uvec3 vAtlas;

layout(location=9) out vec3 vShell;
layout(push_constant) uniform Shell {
    uint corners;
    uint layers;
    float lastOpacity;
    float rankFade;
    float legHeight;
} shell;

void main() {
    uint layer = uint(gl_VertexIndex) / shell.corners;
    uint corner = uint(gl_VertexIndex) % shell.corners;
    // Heights never move when the last layer fades across a distance boundary.
    bool plume = shell.legHeight < 0.0;
    float h = (float(layer) + 0.5) / (plume ? 2.0 : 16.0);
    float fade = layer + 1u == shell.layers ? shell.lastOpacity : 1.0;
    uint block;
    uint vertex = coatVertex(corner, ref, blend, block, vUv);
    vAtlas = uvec3(ref.xy, block);
    FaunaPoint p = faunaModel(corner, place, rotation, ref, blend);
    FaunaTable t = FaunaTable(ref.xy);
    float lengthM = uintBitsToFloat(t.data[t.colors + 6u*t.vertices + vertex]) * place.w;
    // Blender fur_shells.py in the model's +Z forward, +Y up frame.
    vec3 back = -vec3(sin(rotation.w), 0.0, cos(rotation.w));
    vec3 up = rotation.xyz;
    vec3 grain = dot(p.world - place.xyz,up) < shell.legHeight
        ? back*0.1 - up : back - up*0.45;
    grain -= p.normal * dot(grain,p.normal);
    grain *= inversesqrt(max(1e-10,dot(grain,grain)));
    p.world += lengthM * (p.normal*h*(1.0-0.45*h) + grain*h*h*0.8);
    // Short feather lengths have a different coverage ramp. Zero (eye) stays zero.
    vShell = vec3(h, fade * shell.rankFade, plume ? lengthM * 3.0 : lengthM);
    vTint = coatTint(blend.w);
    vNormal = p.normal;
    vAlbedo = p.albedo;
    vView = frame.eye.xyz - p.world;
    vSkyUp = skyRadiance(vec3(0,1,0));
    vSkyDown = vSkyUp * 0.22;
    vSun = frame.sunRadiance.rgb * smoothstep(-0.02, 0.02, frame.sunDir.y) * sunVisibility(p.world);
    vRoughness = faunaRoughness(corner, ref, blend);
    gl_Position = frame.viewProj * vec4(p.world, 1);
}
