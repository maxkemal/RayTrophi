#version 450
#extension GL_GOOGLE_include_directive : require
#define RT_FOLIAGE_WIND_VERTEX 1
#include "foliage_wind.glsl"
#ifndef RT_DEPTH_PREPASS
#define RT_PLANT_LIGHT_VIEW 1
#endif
#include "plant_card.glsl"
#include "plant_vertex_tint.glsl"

layout(location = 0) in vec3 inPosition;
layout(location = 2) in uint inMaterialID;
layout(location = 3) in vec4 inModelCol0;
layout(location = 4) in vec4 inModelCol1;
layout(location = 5) in vec4 inModelCol2;
layout(location = 6) in vec4 inModelCol3;
layout(location = 7) in vec2 inTexCoord;

// ★★★★★ INVARIANT, ve gl_Position asagida ANA vertex shader'la BIREBIR AYNI
//   ifadeyle hesaplanir. Bu shader derinlik ON GECISINI de suruyor; ana gecis
//   `pc.viewProj * (model * p)` yazarken burada `pc.viewProj * model * p`
//   yaziliydi -- GLSL'de soldan birlesme, yani once mat4*mat4. Matematiksel
//   olarak ayni, SAYISAL olarak degil: iki gecisin derinligi son bitlerde
//   ayrilir. Bunun iki bedeli var ve ikisi de olculmustu:
//     1) LEQUAL derinlik testi ana gecisin bazi fragmanlarini DUSURUR,
//     2) ekran uzayi ray golge maskesinin derinlik dogrulamasi (2e-7, yani
//        ~2 ULP) TUTMAZ; o fragman maskeyi reddeder ve isik cascade'i devrettigi
//        icin tamamen AYDINLIK kalir. Belirtisi: kamera her kimildadiginda
//        "anlamsiz golge bozulmasi".
invariant gl_Position;

layout(location = 0) flat out uint vMaterialID;
layout(location = 1) out vec2 vTexCoord;
#ifdef RT_VISIBILITY_ID
// Same position path, so the ids sit on exactly the depth other passes compare with.
layout(location = 2) flat out uint vVisInstance;
#endif

layout(push_constant) uniform MaterialPreviewPushConstants {
    mat4 viewProj;

    vec4 cameraPos;
    vec4 lightDir0;
    vec4 lightDir1;

    uvec4 materialMeta;
} pc;

// Shadow atlas: drop instances that cast no shadow. Depth prepass variant
// (material_preview_depth_prepass.spv, -DRT_DEPTH_PREPASS=1): drop instances hidden
// from the camera, exactly like material_preview.vert.
#ifdef RT_DEPTH_PREPASS
#define RT_HIDE_FLAG inModelCol1.w
#else
#define RT_HIDE_FLAG inModelCol2.w
#endif

void main() {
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
#ifndef RT_DEPTH_PREPASS
    // Direct shadow draws from the global instance buffer (sun cascade
    // Ranges): its matrices carry no wind payload, raster_cull.comp packs it
    // into the compacted copy only. materialMeta.z = LOD level + 1 then, and
    // the payload is rebuilt from the global slot, which is what the cull
    // packs too (src * 4 + level). Grass (no plant) is left unswayed.
    uint existingPayload;
    // 5 is the stable rest pose of a distant direct forest batch. Zero
    // clears both legacy and hierarchical wind, even on a tile redraw.
    if (pc.materialMeta.z == 5u) {
        packedWind = 0.0;
    } else if (pc.materialMeta.z != 0u && !unpackHierWind(packedWind, existingPayload)) {
        packedWind = packHierWind(uint(gl_InstanceIndex) * 4u + (pc.materialMeta.z - 1u));
    }
#endif
    mat4 model = mat4(modelCol0, modelCol1, modelCol2, modelCol3);
    vec3 hierNormal = vec3(0.0, 1.0, 0.0);  // unused: position path only
    bool card = isPlantCard(inMaterialID);
    vec2 cardUV = vec2(0.0);
    uint blendBits = 0u;
    vec3 windPos = inPosition;
    if (card) {
        vec3 rest = facePlantCard(inPosition, inTexCoord, model, pc.viewProj, pc.cameraPos.xyz,
                                  cardUV, hierNormal, blendBits);
        WindRecord record;
        bool hierarchical = loadWindRecord(uint(gl_VertexIndex), packedWind,
                                           vec2(inModelCol1.w, inModelCol2.w), record);
        windPos = hierarchical
            ? bendPlantCard(rest, inPosition.y, record, mat3(model), false) : rest;
    } else {
        windPos = applyFoliageHier(applyFoliageWind(inPosition, packedWind),
                                    uint(gl_VertexIndex), mat3(model), packedWind,
                                    vec2(inModelCol1.w, inModelCol2.w), false,
                                    hierNormal);
    }
    vec4 worldPos = model * vec4(windPos, 1.0);
    gl_Position = pc.viewProj * worldPos;
    if (RT_HIDE_FLAG > 0.5) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);  // outside the clip volume: dropped
    }
    vMaterialID = inMaterialID | blendBits;
    if (hasPlantTint(inMaterialID)) vMaterialID &= 0xffffu;
    vTexCoord = card ? cardUV : vec2(inTexCoord.x, 1.0 - inTexCoord.y);
#ifdef RT_VISIBILITY_ID
    vVisInstance = uint(gl_InstanceIndex) - pc.materialMeta.w;
#endif
}
