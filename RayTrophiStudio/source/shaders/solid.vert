#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inModelCol0;
layout(location = 3) in vec4 inModelCol1;
layout(location = 4) in vec4 inModelCol2;
layout(location = 5) in vec4 inModelCol3;

layout(location = 0) out vec3 vNormal;
layout(location = 1) out vec3 vWorldPos;

layout(push_constant) uniform SolidPushConstants {
    mat4 viewProj;
    mat4 view;
    int useMatcap;         // -1 = flat color, 0 = solid, 1 = matcap texture, 2..9 = procedural
    float overrideR, overrideG, overrideB; // flat color (useMatcap == -1)
    float fadeCenterX, fadeCenterY, fadeCenterZ; // world-space fade origin (grid distance fade)
    float fadeStart, fadeEnd;                    // fade band; fadeEnd <= fadeStart disables
    float overrideA;                             // base opacity for flat-color draws (grid)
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
    vec4 worldPos4 = model * vec4(inPosition, 1.0);
    gl_Position = pc.viewProj * worldPos4;
    if (inModelCol1.w > 0.5) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);  // outside the clip volume: dropped
    }
    vWorldPos = worldPos4.xyz;
    mat4 modelOrModelView = (pc.useMatcap != 0) ? (pc.view * model) : model;
    mat3 normalMatrix = mat3(modelOrModelView);
    vNormal = normalize(normalMatrix * inNormal);
}
