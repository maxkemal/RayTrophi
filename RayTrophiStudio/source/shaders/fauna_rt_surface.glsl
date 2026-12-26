#ifndef FAUNA_RT_SURFACE_GLSL
#define FAUNA_RT_SURFACE_GLSL

// Shading of the creatures in the ray traced scene (closesthit.rchit only). Their vertices are
// rewritten every frame by fauna_rt_shape.comp in world space, instance transform = identity.
// Colour and the position of one frame ago travel in the geometry record's waterAddr stream.
//
// Needs: bsdf_scatter.glsl, rt_dielectric_direct_lighting.glsl, rt_payload.glsl.

// TLAS customIndex flag, keep equal to kFaunaRtInstanceFlag (VulkanBackend_FaunaRt.cpp).
const uint FAUNA_RT_INSTANCE_FLAG = 1u << 22;
const uint FAUNA_RT_AOV_MATERIAL = 0xFFFEu; // 0xFFFF means "no surface"
const float FAUNA_RT_ROUGHNESS = 0.8; // hair, feather, scale
const float FAUNA_RT_IOR = 1.4;

bool faunaIsRtHit() {
    return (uint(gl_InstanceCustomIndexEXT) & FAUNA_RT_INSTANCE_FLAG) != 0u;
}

#include "fauna_atlas.glsl"
#include "fauna_wing.glsl"

void shadeFaunaSurface(vec3 albedo, vec3 previous, vec3 hitPos, vec3 rayDir, vec3 geomNormal,
                       vec3 shadingNormal, WaterVertexBuffer surface, vec3 bary,
                       vec3 edgeA, vec3 edgeB) {
    uint base = uint(gl_PrimitiveID) * 6u;
    vec3 attrs = vec3(surface.w[base].w, surface.w[base+2].w, surface.w[base+4].w);
    uint block = floatBitsToUint(surface.w[base+5].w);
    vec3 wings = step(vec3(3.0), attrs);
    float wing = dot(wings, bary);
    float packed = dot(attrs - 2.0 * wings, bary);
    if (block != 0u) {
        uint64_t address = uint64_t(floatBitsToUint(surface.w[base+1].w)) |
                           (uint64_t(floatBitsToUint(surface.w[base+3].w)) << 32);
        CoatTable t = CoatTable(address);
        vec2 uv[3];
        packed = 1.0;
        wing = 0.0;
        for (int i = 0; i < 3; ++i) {
            uint at = t.header[1] + 6u * floatBitsToUint(attrs[i]);
            uv[i] = uintBitsToFloat(uvec2(t.data[at+4],t.data[at+5]));
            float value = uintBitsToFloat(t.data[at+3]);
            float mask = step(2.0, value);
            packed += bary[i] * (value - 2.0 * mask);
            wing += bary[i] * mask;
        }
        vec2 a = uv[1] - uv[0], b = uv[2] - uv[0];
        float width = gl_HitTEXT / float(gl_LaunchSizeEXT.y);
        vec3 face = cross(edgeA,edgeB);
        float area = max(abs(dot(face, rayDir)), 1e-10);
        vec2 dx = (a * length(edgeB)) * width / area;
        vec2 dy = (b * length(edgeA)) * width / area;
        vec3 tint = t.data[t.header[0]+block] != 0u ? albedo : vec3(1);
        coatShade(t, block, uv[0]+a*bary.y+b*bary.z, dx,dy,edgeA,edgeB,a,b,albedo,shadingNormal);
        albedo *= tint;
    }
    float roughness = packed < 0.5 ? FAUNA_RT_ROUGHNESS : clamp(packed - 1.0, 0.04, 1.0);
    // Thin parts (wings, fins) are seen from both sides.
    vec3 carrier = dot(geomNormal, rayDir) < 0.0 ? geomNormal : -geomNormal;
    vec3 N = dot(shadingNormal, carrier) < 0.0 ? -shadingNormal : shadingNormal;
    N = safeNormalize(dot(N, rayDir) < -0.01 ? N : carrier, carrier);

    if ((payload.primaryMeta & PL_PRIMARY_DONE) == 0u) {
        payload.primaryARG = packHalf2x16(albedo.rg);
        payload.primaryABT = packHalf2x16(vec2(albedo.b, 0.0));
        payload.primaryNrm = plPackNormal(N);
        // The id only separates surfaces in this AOV; no material stands behind it.
        payload.primaryMeta = (payload.primaryMeta & PL_DISP_MASK) | PL_PRIMARY_DONE | FAUNA_RT_AOV_MATERIAL
                            | (payload.primaryMeta & PL_CAMERA_SEGMENT);
        payload.primaryInst = uint(gl_InstanceID);
        if ((payload.primaryMeta & PL_CAMERA_SEGMENT) != 0u) {
            payload.primaryMeta |= svgfPackGloss(roughness, 0.0, 0.5, 0.0, 0.0);
            payload.primaryPreviousSkinPosition = previous;
            payload.primaryMeta |= PL_PRIMARY_SKINNED | PL_PRIMARY_PREVIOUS_SKIN;
        }
    }

    addDielectricDirectLighting(hitPos, carrier, carrier, N, rayDir, FAUNA_RT_IOR,
                                roughness, albedo, 1.0, 0.0, payload.seed);
    if (wing > 0.0) {
        for (int i = 0; i < int(cam.lightCount); ++i) {
            if (!rtDirectionalLight(i) || rtSurfaceFill(i)) continue;
            vec3 L = safeNormalize(lights.l[i].direction.xyz, N);
            if (L.y <= 0.0 || dot(N, L) >= 0.0) continue;
            // Sample from the other side so the wing cannot shadow itself.
            addDielectricLightSample(i, 1.0, hitPos, -carrier, -carrier, -N, rayDir,
                max(dot(N, -rayDir), 1e-5), FAUNA_RT_IOR, roughness,
                wingTransmission(albedo, wing, L.y), 1.0, 0.0, payload.seed);
        }
    }
    scatterDiffuse(hitPos, carrier, albedo, payload.seed);
}

#endif
