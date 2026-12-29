// One camera-local RT field, two toroidal windows. The tail holds one
// packet per work item between the trace and integration dispatches.
const ivec3 HB_COUNTS = ivec3(8, 4, 8);
const uint HB_SLOTS = 256u;
const uint HB_SCRATCH = 2u * HB_SLOTS * RF_PROBE_TEXELS;

RfCascade hbWindow(uint level) {
    float spacing = level == 0u ? 1.5 : 6.0;
    vec3 forward = cam.lowerLeft.xyz + (cam.horizontal.xyz + cam.vertical.xyz) * 0.5
                 - cam.origin.xyz;
    forward.y = 0.0;
    vec3 centre = cam.origin.xyz / spacing + forward * (2.0 / max(length(forward), 1e-5));
    return RfCascade(ivec4(HB_COUNTS, int(HB_SLOTS)),
                     ivec4(ivec3(floor(centre)) - HB_COUNTS / 2, 1),
                     vec4(spacing, level == 0u ? 96.0 : 12.0, 0.75, float(level * HB_SLOTS)));
}

vec3 hbDirection(uint lane) {
    vec2 xy = vec2(lane % 8u, lane / 8u);
    return rfOctDecode((xy + 0.5) * 0.25 - 1.0);
}

void hbTrace(vec3 origin, uint index, vec3 dir, uint tick) {
    payload.radiance = vec3(0);
    payload.attenuation = vec3(1);
    payload.scatterOrigin = origin;
    payload.scatterDir = vec3(0);
    payload.seed = initSeed(gl_LaunchIDEXT.xy, gl_LaunchSizeEXT.xy, tick + 1u);
    payload.scattered = false;
    payload.skipVolumeAABBs = false;
    payload.skipGasVolumes = false;
    payload.bounceType = BOUNCE_DIFFUSE;
    payload.primaryMeta = plMetaReset(0u);
    payload.primaryInst = 0xffffffffu;
    payload.primaryARG = GI_REQUEST;
    payload.primaryNrm = 0u;
    payload.primaryABT = 0u;
    payload.primaryPreviousSkinPosition = vec3(0);
    // Secondary surface lighting and sky use the camera pipeline's own TLAS,
    // materials, direct lighting and miss shaders. No exposure or post here.
    const uint mask = RT_MASK_CAMERA & RT_MASK_VOLUME_HANDOFF;
    payload.volumeTraversalMask = mask;
    traceRayEXT(topLevelAS, gl_RayFlagsNoneEXT, mask, 0, 0, 0, origin, T_MIN, dir, T_MAX, 0);
    float d = 96.0;
    if (payload.primaryInst == 0xfffffffeu) {
        d = uintBitsToFloat(payload.primaryABT);
    } else if ((payload.primaryMeta & PL_PRIMARY_DONE) != 0u) {
        d = distance(payload.scatterOrigin, origin);
    }
    d = clamp(d, 0.0, 96.0);
    rfProbeTexels[index] = RfProbeTexel(vec4(sanitizeRadiance(payload.radiance), 1.0),
                                       vec4(d, d * d, 0, 0));
}

void hbProduce() {
    uint tick = (cam.debugFlags >> 2) & 65535u;
    uint lane = gl_LaunchIDEXT.x;
    uint batch = gl_LaunchIDEXT.y;
    uint level = batch & 1u;
    RfCascade grid = hbWindow(level);
    // Odd stride visits every physical slot in 32 frames. Invert the
    // toroidal index relative to the moving window before tracing it.
    uint local = ((tick * 8u + batch / 2u) * 73u) % HB_SLOTS;
    ivec3 coord = ivec3(local % 8u, (local / 8u) % 4u, local / 32u);
    ivec3 delta = coord - grid.minimum.xyz;
    ivec3 cell = grid.minimum.xyz + ((delta % HB_COUNTS) + HB_COUNTS) % HB_COUNTS;
    uint start = HB_SCRATCH + batch * RF_PROBE_TEXELS;
    vec3 n = hbDirection(lane);
    if ((cam.debugFlags & (1u << 27)) != 0u) {
        hbTrace((vec3(cell) + 0.5) * grid.spacing.x, start + lane, n, tick);
        return;
    }
    if (lane == 0u && batch == 0u) {
        rfGridCounts = grid.counts;
        rfGridMinimum = grid.minimum;
        rfGridSpacing = grid.spacing;
        rfGridCascades = ivec4(2, 0, 0, 0);
        rfGridCoarse[0] = hbWindow(1u);
    }
    vec3 sum = vec3(0);
    float mass = 0.0;
    for (uint i = 0u; i < RF_PROBE_TEXELS; ++i) {
        vec3 d = hbDirection(i);
        // Octahedral solid angle is proportional to 1 / |unprojected|^3.
        float area = dot(abs(d), vec3(1));
        float w = max(0.0, dot(n, d)) * area * area * area;
        sum += rfProbeTexels[start + i].irradiance.rgb * w;
        mass += w;
    }
    // Constant incoming L integrates to PI * L. The diffuse receiver
    // applies throughput * E / PI once, before the regular camera exposure.
    vec3 irradiance = sum * (GI_PI / max(mass, 1e-6));
    vec2 moments = rfProbeTexels[start + lane].distance.xy;
    uint dst = (level * HB_SLOTS + local) * RF_PROBE_TEXELS + lane;
    rfProbeTexels[dst] = RfProbeTexel(vec4(irradiance, 1.0), vec4(moments, hbCellTag(cell)));
}

vec3 hbIndirect(vec3 pos, vec3 normal, vec3 throughput) {
    RfProbeCombined sampleValue = rfSampleProbeCombined(pos, normal, normal,
        vec3(0), true, false, false, 1.0);
    if (!sampleValue.probeLit) return vec3(0);
    return sanitizeRadiance(throughput * sampleValue.irradiance / GI_PI);
}
