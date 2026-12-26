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
layout(location=6) out vec2 vSurface;

layout(location=7) out vec2 vUv;
layout(location=10) flat out vec3 vTint;
layout(location=8) flat out uvec4 vAtlas;

layout(location=4) in vec4 oldPlace;
layout(location=5) in vec4 oldPose;
layout(location=6) in uvec4 oldUp;
layout(location=7) in vec4 oldMood;
layout(location=11) out vec4 motionNow;
layout(location=12) out vec4 motionOld;

void main() {
    motionNow = motionOld = vec4(0);
    uint block;
    coatVertex(uint(gl_VertexIndex), ref, blend, block, vUv);
    vAtlas = uvec4(ref.xy, block, uint(gl_InstanceIndex) * 65537u + uint(gl_VertexIndex) / 3u);
    FaunaPoint p = faunaModel(uint(gl_VertexIndex), place, rotation, ref, blend);
    vTint = coatTint(blend.w);
    vNormal = p.normal;
    vAlbedo = p.albedo;
    vView = frame.eye.xyz - p.world;
    vSkyUp = skyRadiance(vec3(0,1,0));
    vSkyDown = vSkyUp * 0.22;
    vSun = frame.sunRadiance.rgb * smoothstep(-0.02, 0.02, frame.sunDir.y) * sunVisibility(p.world);
    float packed = faunaRoughness(uint(gl_VertexIndex), ref, blend);
    float wing = step(2.0, packed);
    vSurface = vec2(packed - 2.0 * wing, wing);
    gl_Position = frame.viewProj * vec4(p.world, 1);
    if (oldPlace.w > 0.0 && all(equal(oldUp.xy, ref.xy))) {
        FaunaPoint old = faunaModel(uint(gl_VertexIndex), oldPlace, oldPose, oldUp, oldMood);
        motionNow = frame.motionCurrent * vec4(p.world, 1);
        motionOld = frame.motionPrevious * vec4(old.world, 1);
    }
}
