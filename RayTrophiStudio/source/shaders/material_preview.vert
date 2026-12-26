#version 450
#extension GL_GOOGLE_include_directive : require
#define RT_FOLIAGE_WIND_VERTEX 1
#include "foliage_wind.glsl"
#include "plant_card.glsl"
#include "plant_vertex_tint.glsl"

// Per-vertex attributes
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in uint inMaterialID;

// Per-instance attributes (model matrix as 4 columns)
layout(location = 3) in vec4 inModelCol0;
layout(location = 4) in vec4 inModelCol1;
layout(location = 5) in vec4 inModelCol2;
layout(location = 6) in vec4 inModelCol3;

// UV coordinates (binding 4)
layout(location = 7) in vec2 inTexCoord;
layout(location = 8) in vec4 inPreviousModel0;
layout(location = 9) in vec4 inPreviousModel1;
layout(location = 10) in vec4 inPreviousModel2;
layout(location = 11) in vec4 inPreviousModel3;
#ifdef RT_SKINNED_MOTION
layout(location = 12) in vec3 inPreviousPosition;
#endif

// Derinlik on gecisi (material_preview_shadow.vert) AYNI ifadeyi kullanir ve o
// da invariant; ikisinin derinligi bit bazinda esit olmak ZORUNDA.
invariant gl_Position;

layout(location = 0) out vec3 vWorldNormal;
layout(location = 1) flat out uint vMaterialID;
layout(location = 2) out vec2 vTexCoord;
layout(location = 3) out vec3 vWorldPos;
layout(location = 4) out vec3 vObjectPos;
layout(location = 5) flat out vec3 vObjectOrigin;
layout(location = 6) flat out vec3 vWorldToObject0;
layout(location = 7) flat out vec3 vWorldToObject1;
layout(location = 8) flat out vec3 vWorldToObject2;
layout(location = 9) flat out float vObjectRandom;
// Where the vertex was last frame, relative to vWorldPos. The fragment stage projects
// both; two clip positions per vertex cost 12 ms over a forest.
layout(location = 10) out vec3 vPreviousOffset;
layout(location = 12) out vec3 vPlantTint;

layout(std140, set = 0, binding = 28) uniform RayFusionFrameUniform {
    mat4 view;
    vec4 lightDir2;
    mat4 curViewProj;
    mat4 prevViewProj;
    vec4 motionMeta;
} rayFusionFrame;

layout(push_constant) uniform MaterialPreviewPushConstants {
    mat4 viewProj;

    vec4 cameraPos;    // xyz = world position, w = unused
    vec4 lightDir0;    // xyz = direction, w = intensity
    vec4 lightDir1;    // xyz = direction (fill), w = intensity

    uvec4 materialMeta; // x = material count, y = quality, z = lighting preset
} pc;

void main() {
    vObjectRandom = inModelCol0.w;
    vec4 modelCol0 = inModelCol0;
    modelCol0.w = 0.0;
    // col1.w / col2.w carry per-instance ray-visibility flags
    // (Backend/ObjectRayVisibility.h packRasterFlags); zero them for the matrix.
    vec4 modelCol1 = inModelCol1;
    modelCol1.w = 0.0;
    vec4 modelCol2 = inModelCol2;
    modelCol2.w = 0.0;
    vec4 modelCol3 = inModelCol3;
    float packedWind = modelCol3.w;
    modelCol3.w = 1.0;
    mat4 model = mat4(modelCol0, modelCol1, modelCol2, modelCol3);
    // Grass (analytic) and hierarchical (baked pivots + plant spring) wind;
    // each returns its input unchanged unless the payload is its own kind.
    vec3 hierNormal = inNormal;
    // raster_cull.comp pairs hierarchical IDs. Analytic grass instead
    // carries a distinct phase and gust per frame in each model.
    WindRecord record;
    bool card = isPlantCard(inMaterialID);
    vec2 cardUV = vec2(0.0);
    uint blendBits = 0u;
    bool hierarchical = loadWindRecord(uint(gl_VertexIndex), packedWind,
                                       vec2(inModelCol1.w, inModelCol2.w), record);
    vec3 cardRest = inPosition;
    vec3 windPos = inPosition;
    if (card) {
        cardRest = facePlantCard(inPosition, inTexCoord, model, pc.viewProj, pc.cameraPos.xyz,
                                 cardUV, hierNormal, blendBits);
        windPos = hierarchical
            ? bendPlantCard(cardRest, inPosition.y, record, mat3(model), false) : cardRest;
    } else {
        windPos = applyFoliageWind(inPosition, packedWind);
        if (hierarchical)
            windPos = evalWindRecord(windPos, record, mat3(model), false, hierNormal);
    }
    vec4 worldPos = model * vec4(windPos, 1.0);
    gl_Position = pc.viewProj * worldPos;
    if (inModelCol1.w > 0.5) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);  // outside the clip volume: dropped
    }
    vPreviousOffset = vec3(0.0);
    if (pc.cameraPos.w > 0.5 && rayFusionFrame.motionMeta.x > 0.5) {
        vec4 previous0 = inPreviousModel0;
        previous0.w = 0.0;
        vec4 previous1 = inPreviousModel1;
        previous1.w = 0.0;
        vec4 previous2 = inPreviousModel2;
        previous2.w = 0.0;
        vec4 previous3 = inPreviousModel3;
        float prevPackedWind = previous3.w;
        previous3.w = 1.0;
        mat4 previousModel = mat4(previous0, previous1, previous2, previous3);
#ifdef RT_SKINNED_MOTION
        vec3 previousPosition = inPreviousPosition;
#else
        vec3 previousPosition = inPosition;
#endif
        vec3 prevWindPos = cardRest;
        if (card) {
            vec4 prevEye = inverse(rayFusionFrame.prevViewProj)[2];
            vec3 eye = abs(prevEye.w) > 1e-12 ? prevEye.xyz / prevEye.w : pc.cameraPos.xyz;
            vec2 unusedUV;
            vec3 unusedNormal;
            uint unusedBlend;
            prevWindPos = facePlantCard(inPosition, inTexCoord, previousModel,
                                        rayFusionFrame.prevViewProj, eye,
                                        unusedUV, unusedNormal, unusedBlend);
            if (hierarchical)
                prevWindPos = bendPlantCard(prevWindPos, inPosition.y, record,
                                            mat3(previousModel), true);
        } else {
            prevWindPos = applyFoliageWind(previousPosition, prevPackedWind);
        }
        // Past 60 m one frame of sway is below a pixel: reuse this frame's pose.
        if (hierarchical && !card && gl_Position.w > 60.0) {
            prevWindPos = windPos;
        } else if (hierarchical && !card) {
            vec3 unusedNormal = inNormal;
            prevWindPos = evalWindRecord(prevWindPos, record, mat3(previousModel), true, unusedNormal);
        }
        vPreviousOffset = (previousModel * vec4(prevWindPos, 1.0)).xyz - worldPos.xyz;
    }

    mat3 worldToObject = inverse(mat3(model));
    mat3 normalMatrix = transpose(worldToObject);
    vec3 worldNormal = normalMatrix * hierNormal;
    float nlen = length(worldNormal);
    if (nlen < 1e-5) {
        worldNormal = vec3(0.0, 1.0, 0.0);
    } else {
        worldNormal /= nlen;
    }
    vWorldNormal = worldNormal;
    vMaterialID = inMaterialID | blendBits;
    vPlantTint = plantVertexTint(inMaterialID);
    if (hasPlantTint(inMaterialID)) vMaterialID &= 0xffffu;
    // Flip V: Blender/OpenGL UV origin is bottom-left, Vulkan sampler origin is top-left
    vTexCoord = card ? cardUV : vec2(inTexCoord.x, 1.0 - inTexCoord.y);
    vWorldPos    = worldPos.xyz;
    vObjectPos = card ? windPos : inPosition;
    vObjectOrigin = model[3].xyz;
    // RT uses gl_WorldToObjectEXT for resin field anchoring. Carry the same
    // linear transform so the fragment stage converts both the march origin
    // and its refracted direction; converting only the origin makes the field
    // swim as a rotated/scaled object moves through it.
    vWorldToObject0 = worldToObject[0];
    vWorldToObject1 = worldToObject[1];
    vWorldToObject2 = worldToObject[2];
}
