#version 450
// Id pass for meshes without a cutout: no discard, so hidden fragments die early.
// Cutouts use material_preview_shadow_frag.frag with RT_VISIBILITY_ID.
layout(early_fragment_tests) in;
layout(location = 2) flat in uint vVisInstance;
layout(location = 0) out uvec2 outVisId;
layout(push_constant) uniform MaterialPreviewPushConstants {
    mat4 viewProj;
    vec4 cameraPos;
    vec4 lightDir0;
    vec4 lightDir1;
    uvec4 materialMeta;   // z = draw + 1, w = first instance
} pc;
void main() {
    outVisId = uvec2((pc.materialMeta.z << 20u) | vVisInstance, uint(gl_PrimitiveID));
}
