#version 450

// Selection-outline mask pass: re-draws ONLY the selected instances into a
// small R8G8 target. Two pipelines share this shader; they differ in depth
// test + color write mask (G = full silhouette, R = depth-tested visible).
// Vertex stream 0 reuses the raster mesh position buffer verbatim; stream 1
// is the tiny per-selected-node instance matrix buffer.

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec4 inModelCol0;
layout(location = 2) in vec4 inModelCol1;
layout(location = 3) in vec4 inModelCol2;
layout(location = 4) in vec4 inModelCol3;

layout(location = 0) out float vMask;

layout(push_constant) uniform SelectionMaskPushConstants {
    mat4 viewProj;
    vec4 maskValue; // x: 1.0 = primary selection, 0.5 = secondary (rest unused)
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
    gl_Position = pc.viewProj * (model * vec4(inPosition, 1.0));
    if (inModelCol1.w > 0.5) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);  // outside the clip volume: dropped
    }
    vMask = pc.maskValue.x;
}
