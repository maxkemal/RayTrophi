#ifndef RAYTROPHI_WATER_V4_RT_SURFACE_GLSL
#define RAYTROPHI_WATER_V4_RT_SURFACE_GLSL

// Water V4 W3a: shading of the ray-traced V4 surface (closesthit.rchit only).
//
// The hit is on the RT grid (WaterRtSurface.h): a BLAS displaced by
// water_rt_displace.comp, tagged by its TLAS customIndex. The INTERFACE lives
// here (Fresnel reflect / refract, crest foam, direct light on the surface);
// the MEDIUM below it (Beer-Lambert + in-scatter along every underwater
// segment) lives in raygen, which tracks which body the path is inside
// through PL_WATER_V4_CROSSED. The old closest-hit extinction of the V3
// sampler is therefore disabled here (bodyTint = 1): applying both would
// absorb the same metres twice.
//
// Needs: water_rt_bridge.glsl, bsdf_scatter.glsl (scatterWaterV3Dielectric,
// scatterDiffuse, addDielectricDirectLighting), rt_payload.glsl.

// TLAS customIndex flag of an RT water instance (WaterRtSurface.h
// kWaterRtInstanceFlag); the low bits are the body slot.
const uint WATER_V4_RT_INSTANCE_FLAG = 1u << 23;
const uint WATER_V4_RT_SLOT_MASK = 0xFFFFu;
// The body SSBO carries no material roughness: the resolved FFT normal holds
// the visible waves, this only blurs the sub-texel remainder.
const float WATER_V4_RT_ROUGHNESS = 0.02;
const float WATER_V4_RT_IOR = 1.333;
const vec3 WATER_V4_FOAM_ALBEDO = vec3(0.88, 0.93, 0.97);

bool waterV4IsRtSurfaceHit() {
    return (uint(gl_InstanceCustomIndexEXT) & WATER_V4_RT_INSTANCE_FLAG) != 0u;
}

#include "water_river_flow.glsl"

// RT has no raster detail atlas or screen derivatives. Use the procedural
// detail source at a distance-filtered footprint in the same flow frame.
vec2 riverRtDetail(vec2 uv, float footprint) {
    vec2 p = uv * 3.0;
    return (vec2(waterValueNoise(p), waterValueNoise(p + vec2(31.7, 9.4))) - 0.5)
        * 3.46 * (1.0 - smoothstep(0.035, 0.28, footprint));
}

vec4 riverRtAttribute(WaterVertexBuffer stream, uvec3 ids, vec3 bary, uint offset) {
    // WaterRiverVertex is four vec4s. Keep the raster vertex order.
    uvec3 at = ids * 4u + offset;
    return stream.w[at.x] * bary.x + stream.w[at.y] * bary.y + stream.w[at.z] * bary.z;
}

vec3 riverRtNormal(uint64_t address, uvec3 ids, vec3 bary, float dist, float amount,
                   out float foam, out float roughness) {
    WaterVertexBuffer stream = WaterVertexBuffer(address);
    float along = riverRtAttribute(stream, ids, bary, 0u).w;
    vec4 flow = riverRtAttribute(stream, ids, bary, 1u);
    vec4 hydro = riverRtAttribute(stream, ids, bary, 2u);
    float width = max(riverRtAttribute(stream, ids, bary, 3u).x, 0.25);
    float speed = max(hydro.y, 0.1);
    float fall = clamp(hydro.w, 0.0, 1.0);
    RiverPhases ph = riverPhases(vec2(speed, 0.0), cam.waterTime);
    vec2 uv = vec2(along, (flow.w - 0.5) * width);
    vec2 a = uv - ph.offset0, b = uv - ph.offset1;
    float pixel = max(0.0001, dist * 0.0015);
    vec2 dx = vec2(pixel, 0), dy = vec2(0, pixel);
    vec2 slope = mix(riverRtDetail(a, pixel), riverRtDetail(b, pixel), ph.blend);
    vec2 tangent;
    float agitation, shoal, riffle, line;
    vec2 grad = riverFlowSlope(ph, slope, a, b, dx, dy, dx, dy, flow.xyz,
        speed, hydro.x, fall, 0.35, vec2(0), tangent, agitation, shoal, riffle, line);
    float bank = 2.0 * min(flow.w, 1.0 - flow.w);
    float energy = riverFoamEnergy(clamp(hydro.z, 0.0, 1.0), bank, speed, amount, false);
    float lace = mix(waterCellularFoamMask(a, 0.0, energy),
                     waterCellularFoamMask(b, 0.0, energy), ph.blend);
    foam = max(lace, shoal * line * clamp(2.0 * amount, 0.0, 1.0));
    roughness = riverSurfaceRoughness(agitation, fall);
    return normalize(vec3(-grad.x, 1.0, -grad.y));
}

// carrierNormalRaw: the displaced triangle's face normal (any orientation).
// restXZ: the hit's UNDISPLACED world XZ (interpolated from the geometry UV
// stream), where the FFT normal and foam texels of this point live.
void shadeWaterV4Surface(vec3 hitPos,
                         vec3 rayDir,
                         vec3 carrierNormalRaw,
                         vec2 restXZ,
                         uint matIndex, uint64_t riverAddr, uvec3 ids, vec3 bary) {
    uint slot = uint(gl_InstanceCustomIndexEXT) & WATER_V4_RT_SLOT_MASK;
    uint bodyCount = uint(waterV4Bodies.bodies.length());
    if (slot >= bodyCount || waterV4BodyClipsPoint(hitPos)) {
        // Clip volume (a boat hull, a dry dock): the surface does not exist
        // here. Continue the ray unchanged; raygen does not count it.
        payload.scatterOrigin = hitPos + rayDir * RAY_OFFSET * 4.0;
        payload.scatterDir = rayDir;
        payload.scattered = true;
        payload.bounceType = BOUNCE_TRANSPARENT;
        return;
    }
    GpuWaterBodyParams body = waterV4Bodies.bodies[slot];
    float layer = waterV4WaveLayerBase(body);

    vec3 up = carrierNormalRaw.y >= 0.0 ? carrierNormalRaw : -carrierNormalRaw;
    up = safeNormalize(up, vec3(0.0, 1.0, 0.0));
    bool fromAbove = dot(rayDir, up) < 0.0;
    float viewDist = length(hitPos - gl_WorldRayOriginEXT);
    bool river = body.identity.x == 2u && riverAddr != 0ul;
    float roughness = WATER_V4_RT_ROUGHNESS;
    float foam = 0.0;
    vec3 waveNormal;
    if (river) {
        waveNormal = riverRtNormal(riverAddr, ids, bary, viewDist, body.foamParams.x,
                                   foam, roughness);
        if (!fromAbove) foam = 0.0;
    } else {
        waveNormal = waterV4EvaluateNormal(restXZ, viewDist, cam.waterTime, up, layer);
    }
    if (dot(waveNormal, up) < 0.05) {
        waveNormal = up;
    }
    // Everything the samplers see faces the incoming ray.
    vec3 carrier = fromAbove ? up : -up;
    vec3 shading = fromAbove ? waveNormal : -waveNormal;

    // Crest foam (FFT) and shore foam (W4a baked field, the raster's formula:
    // breakers, swash, the ring around rocks and piers), both world-locked.
    if (fromAbove && !river) {
        WaterShoreSample shore = waterSampleShore(uWaterV4ShoreField, body.shoreRegion, restXZ);
        WaterSurf surf = waterSurfAt(shore, restXZ, body.shoreWave);
        float column = (hitPos.y - body.boundsMinElevation.w) - shore.ground;
        // No derivatives in a hit shader: footprint from the distance (~1.5 mrad pixel).
        float aa = viewDist * 0.0015;
        float waveDamping;
        float shoreEnergy = waterShoreFoamEnergy(shore, surf, body.shoreWave, restXZ, cam.waterTime,
                                                 column, aa,
                                                 body.foamParams.z, body.foamParams.w, waveDamping);
        float crest = waterV4SampleFoamEnergy(restXZ, cam.waterTime,
                                              body.foamParams.x * max(waveDamping, 0.25), layer);
        float shoreMask = waterCellularFoamMask(restXZ, cam.waterTime, shoreEnergy);
        foam = clamp(max(crest, shoreMask), 0.0, 1.0);
    }

    if ((payload.primaryMeta & PL_PRIMARY_DONE) == 0u) {
        vec3 aovAlbedo = mix(vec3(1.0), WATER_V4_FOAM_ALBEDO, foam);
        payload.primaryARG = packHalf2x16(aovAlbedo.rg);
        payload.primaryABT = packHalf2x16(vec2(aovAlbedo.b, 1.0 - foam));
        payload.primaryNrm = plPackNormal(shading);
        payload.primaryMeta = (payload.primaryMeta & PL_DISP_MASK)
                            | PL_PRIMARY_DONE | (matIndex & PL_MATID_MASK);
        payload.primaryInst = uint(gl_InstanceID);
        if ((payload.primaryMeta & PL_CAMERA_SEGMENT) != 0u) {
            payload.primaryMeta |= svgfPackGloss(roughness, 0.0, 1.0, 0.0, 0.0);
        }
    }

    // Sun and lamps on the surface from above: the specular glint plus the
    // foam's diffuse sub-layer (the same estimator the V3 water uses).
    // From below the surface is lit through the water column, which raygen's
    // in-scatter stands for; a reflection NEE there would light the ceiling
    // of the sea with a sun it cannot see.
    if (fromAbove) {
        addDielectricDirectLighting(hitPos, carrier, carrier, shading, rayDir,
                                    WATER_V4_RT_IOR, roughness,
                                    WATER_V4_FOAM_ALBEDO, foam, 0.0, payload.seed);
    }

    if (foam > 0.0 && rnd(payload.seed) < foam) {
        // Foam is an opaque white layer on the crest: a diffuse bounce.
        scatterDiffuse(hitPos, carrier, WATER_V4_FOAM_ALBEDO, payload.seed);
        payload.bounceType = BOUNCE_DIFFUSE;
        return;
    }

    scatterWaterV3Dielectric(hitPos, carrier, carrier, shading, fromAbove, rayDir,
                             /*bodyTint*/ vec3(1.0), /*waterDepth*/ 0.0,
                             /*absorptionDensity*/ 0.0, WATER_V4_RT_IOR,
                             roughness, payload.seed);
    if (payload.bounceType == BOUNCE_TRANSMISSION) {
        // Raygen toggles the path's medium (enters or leaves this body).
        // Water is never skinned. Convey its exact slot across a refraction
        // instead of looking up an ambiguous XZ box on a winding river.
        payload.primaryPreviousSkinPosition.x = float(slot);
        payload.primaryMeta |= PL_WATER_V4_CROSSED;
    }
}

#endif // RAYTROPHI_WATER_V4_RT_SURFACE_GLSL
