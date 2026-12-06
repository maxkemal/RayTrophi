#ifndef RT_DIELECTRIC_DIRECT_LIGHTING_GLSL
#define RT_DIELECTRIC_DIRECT_LIGHTING_GLSL

void addDielectricLightSample(int lightIndex, float pdfSelect, vec3 hitPos,
                             vec3 carrierNormal, vec3 macroNormal, vec3 N, vec3 V,
                             float NdotV, float ior, float roughness, vec3 diffuseAlbedo,
                             float diffuseWeight, float originPush, inout uint seed) {
    vec3 L;
    float distanceToLight;
    float lightAttenuation;
    float ru = rnd(seed);
    float rv = rnd(seed);
    if (!sample_light_direction_gl(lights.l[lightIndex], hitPos, ru, rv,
                                   L, distanceToLight, lightAttenuation)) return;
    L = safeNormalize(L, macroNormal);
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 1e-5 || dot(macroNormal, L) <= 1e-5) return;

    // Offsetting with the interpolated normal can leave the origin below an
    // adjacent triangle. Always use the true oriented carrier face here.
    //
    // originPush > 0: a level-set caller (the fluid isosurface) owns ONE exit
    // distance for the whole band; L is outward here (NdotL > 0 above), which is
    // exactly the branch seatOutsideBand short-circuits, so pushing along L
    // reproduces it without a second epsilon living in this file.
    vec3 shadowOrigin = (originPush > 0.0) ? (hitPos + L * originPush)
                                           : offset_ray(hitPos, carrierNormal);
    float tMax = min(max(distanceToLight - 1e-3, SHADOW_TMIN * 2.0), 10000.0);
    bool castShadow = (lights.l[lightIndex].area_u.w < 0.5);
    vec3 visibility = vec3(1.0);
    if (castShadow) {
        shadowPayload = vec4(1.0, 1.0, 1.0, 0.0);
        uint shadowFlags = gl_RayFlagsTerminateOnFirstHitEXT
                         | gl_RayFlagsSkipClosestHitShaderEXT;
        traceRayEXT(topLevelAS, shadowFlags, RT_MASK_DIRECT_SHADOW, 0, 1, 1,
                    shadowOrigin, SHADOW_TMIN, L, tMax, 1);
        visibility = shadowPayload.w > 0.5 ? shadowPayload.rgb : vec3(0.0);
        if (!any(greaterThan(visibility, vec3(1e-4)))) return;
    }

    vec3 H = safeNormalize(V + L, N);
    float NdotH = max(dot(N, H), 1e-5);
    float VdotH = max(dot(V, H), 1e-5);
    float safeRoughness = clamp(roughness, 0.02, 1.0);
    float alpha = max(safeRoughness * safeRoughness, 1e-4);
    float alpha2 = alpha * alpha;
    float dDenom = NdotH * NdotH * (alpha2 - 1.0) + 1.0;
    float D = alpha2 / max(PI * dDenom * dDenom, 1e-8);
    float k = (safeRoughness + 1.0);
    k = (k * k) * 0.125;
    float Gv = NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
    float Gl = NdotL / max(NdotL * (1.0 - k) + k, 1e-5);
    float f0Scalar = pow((max(ior, 1.0001) - 1.0) / (max(ior, 1.0001) + 1.0), 2.0);
    vec3 F = vec3(f0Scalar) + (vec3(1.0) - vec3(f0Scalar)) * pow(1.0 - VdotH, 5.0);
    vec3 dielectricSpecular = F * D * (Gv * Gl) / max(4.0 * NdotV * NdotL, 1e-6);

    float subWeight = clamp(diffuseWeight, 0.0, 1.0);
    vec3 brdf = dielectricSpecular * (1.0 - subWeight)
              + clamp(diffuseAlbedo, vec3(0.0), vec3(1.0)) * INV_PI * subWeight;
    vec3 Li = lights.l[lightIndex].color.rgb * lights.l[lightIndex].color.a * lightAttenuation;

    int lightType = int(lights.l[lightIndex].position.w + 0.5);
    bool deltaLight = lightType == 0 || lightType == 1;
    float estimatorWeight;
    if (deltaLight) {
        estimatorWeight = 1.0 / max(pdfSelect, 1e-6);
    } else {
        float lightPdf = compute_light_pdf_gl(lights.l[lightIndex], distanceToLight, 1.0) * pdfSelect;
        float bsdfPdf = pdf_brdf_gl(N, V, L, safeRoughness);
        estimatorWeight = power_heuristic(lightPdf, bsdfPdf) / max(lightPdf, 1e-6);
    }

    float volumeTransmittance = castShadow
        ? computeVolumeShadowTransmittance(shadowOrigin, L, tMax, lightIndex)
        : 1.0;
    vec3 contribution = brdf * Li * NdotL * estimatorWeight
                      * visibility * volumeTransmittance;
    contribution = clamp(max(contribution, vec3(0.0)), vec3(0.0), vec3(1e4));
    payload.radiance += clamp(payload.attenuation, vec3(0.0), vec3(1e2)) * contribution;
}

void addDielectricDirectLighting(vec3 hitPos,
                                 vec3 carrierNormalIn,
                                 vec3 macroNormalIn,
                                 vec3 shadingNormalIn,
                                 vec3 rayDir,
                                 float ior,
                                 float roughness,
                                 vec3 diffuseAlbedo,
                                 float diffuseWeight,
                                 float originPush,
                                 inout uint seed) {
    if (cam.lightCount == 0u) return;

    vec3 carrierNormal = safeNormalize(carrierNormalIn, vec3(0.0, 1.0, 0.0));
    vec3 macroNormal = safeNormalize(macroNormalIn, carrierNormal);
    vec3 N = safeNormalize(shadingNormalIn, macroNormal);
    vec3 V = safeNormalize(-rayDir, macroNormal);
    float NdotV = max(dot(N, V), 0.0);
    if (NdotV <= 1e-5 || dot(macroNormal, V) <= 1e-5) return;

    RtSurfaceLights surfaceLights = beginRtSurfaceLights(hitPos, seed);
    int lightIndex;
    float pdfSelect;
    while (nextRtSurfaceLight(surfaceLights, lightIndex, pdfSelect)) {
        addDielectricLightSample(lightIndex, pdfSelect, hitPos, carrierNormal, macroNormal,
                                 N, V, NdotV, ior, roughness, diffuseAlbedo, diffuseWeight,
                                 originPush, seed);
    }
}

#endif
