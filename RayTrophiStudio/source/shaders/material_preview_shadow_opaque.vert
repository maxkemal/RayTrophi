#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 3) in vec4 inModelCol0;
layout(location = 4) in vec4 inModelCol1;
layout(location = 5) in vec4 inModelCol2;
layout(location = 6) in vec4 inModelCol3;

// Ayni gerekce icin ayni ifade: bkz. material_preview_shadow.vert.
invariant gl_Position;

layout(push_constant) uniform MaterialPreviewPushConstants {
    mat4 viewProj;

    vec4 cameraPos;
    vec4 lightDir0;
    vec4 lightDir1;

    uvec4 materialMeta;
} pc;

void main() {
    vec4 modelCol0 = inModelCol0;
    modelCol0.w = 0.0;
    // col1.w / col2.w carry per-instance ray-visibility flags
    // (Backend/ObjectRayVisibility.h packRasterFlags); zero them for the matrix.
    vec4 modelCol1 = inModelCol1;
    modelCol1.w = 0.0;
    vec4 modelCol2 = inModelCol2;
    modelCol2.w = 0.0;
    mat4 model = mat4(modelCol0, modelCol1, modelCol2, inModelCol3);
    vec4 worldPos = model * vec4(inPosition, 1.0);
    gl_Position = pc.viewProj * worldPos;
    if (inModelCol2.w > 0.5) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);  // outside the clip volume: dropped
    }
}
