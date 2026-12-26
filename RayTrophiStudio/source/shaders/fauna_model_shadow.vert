#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
#include "fauna_shape.glsl"
#include "fauna_model.glsl"

layout(push_constant) uniform ShadowModel {
    mat4 vp;
    vec4 place;
    vec4 rotation;
    uvec4 ref;
    vec4 blend;
} pc;

layout(location=0) out vec2 uv;
layout(location=1) flat out uvec4 atlas;

void main() {
    uint block;
    coatVertex(uint(gl_VertexIndex), pc.ref, pc.blend, block, uv);
    atlas = uvec4(pc.ref.xy, block, uint(gl_VertexIndex) / 3u);
    FaunaPoint p = faunaModel(uint(gl_VertexIndex), pc.place, pc.rotation, pc.ref, pc.blend);
    gl_Position = pc.vp * vec4(p.world, 1);
}
