#ifndef RT_RESTIR_GI_COMMON
#define RT_RESTIR_GI_COMMON
// Working values. Only GiPacked crosses a dispatch boundary.
struct GiSample {
    vec3 endpoint;
    uint normal;
    uint light;
    float weight;
    uint meta;
    uint material;
};
const uint GI_SKY = 0x80000000u;
const float GI_PI = 3.14159265359;

GiSample giEmpty() {
    return GiSample(vec3(0), 0u, 0u, 0.0, 0u, 0u);
}
uint giCount(GiSample s) { return s.meta & 65535u; }
uint giAge(GiSample s) { return (s.meta >> 16) & 255u; }
bool giSky(GiSample s) { return (s.meta & GI_SKY) != 0u; }
float giLuma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

uint giPackLight(vec3 c) {
    c = clamp(c, vec3(0), vec3(65408));
    float peak = max(max(c.x, c.y), c.z);
    int e = max(0, int(floor(log2(max(peak, exp2(-16.0))))) + 16);
    if (peak * exp2(float(24 - e)) >= 511.5) ++e;
    uvec3 v = uvec3(floor(c * exp2(float(24 - e)) + 0.5));
    return v.x | (v.y << 9) | (v.z << 18) | (uint(e) << 27);
}
vec3 giUnpackLight(uint v) {
    return vec3(uvec3(v, v >> 9, v >> 18) & 511u) * exp2(float(v >> 27) - 24.0);
}

// The initial albedo words are unused after the camera vertex. Limit this
// alternate return convention to expressly requested triangle endpoints.
const uint GI_REQUEST = 0x7fc00123u;
const uint GI_FRESH = 0x40000000u;

// std430 stride 24. Keep endpoint xyz in full precision for distant geometry.
// The material id already comes from PL_MATID_MASK (16 bits).
struct GiPacked {
    uvec2 xy;
    uvec2 zLight;
    uvec2 normalWeightMeta;
};
GiPacked giPack(GiSample s) {
    vec2 oct = unpackSnorm2x16(s.normal);
    uint nw = (packSnorm4x8(vec4(oct, 0, 0)) & 65535u) |
              (packHalf2x16(vec2(0, min(s.weight, 65504.0))) & 0xffff0000u);
    uint tag = (s.material & 65535u) | (giCount(s) << 16) | (giAge(s) << 21) |
               (s.meta & (GI_SKY | GI_FRESH));
    return GiPacked(floatBitsToUint(s.endpoint.xy), uvec2(floatBitsToUint(s.endpoint.z), s.light),
                    uvec2(nw, tag));
}
GiSample giRead(GiPacked s) {
    uint nw = s.normalWeightMeta.x, tag = s.normalWeightMeta.y;
    uint meta = ((tag >> 16) & 31u) | (((tag >> 21) & 7u) << 16) |
                (tag & (GI_SKY | GI_FRESH));
    return GiSample(uintBitsToFloat(uvec3(s.xy, s.zLight.x)),
                    packSnorm2x16(unpackSnorm4x8(nw).xy), s.zLight.y,
                    unpackHalf2x16(nw).y, meta, tag & 65535u);
}
#ifdef GI_HIT
void giReturnEndpoint(inout RayPayload hit, bool requested, float distanceToHit) {
    if (!requested || (hit.primaryMeta & PL_PRIMARY_DONE) == 0u ||
        (hit.primaryMeta & (PL_PRIMARY_VOLUME | PL_WATER_V4_CROSSED)) != 0u) return;
    hit.primaryARG = hit.primaryNrm;
    hit.primaryABT = floatBitsToUint(distanceToHit);
    hit.primaryInst = 0xfffffffeu;
}
#endif

#ifdef GI_COMPUTE
layout(local_size_x=8, local_size_y=8) in;
layout(std430, binding=0) buffer GiCurrent { GiPacked currentGi[]; };
layout(std430, binding=1) buffer GiHistory { GiPacked historyGi[]; };
layout(binding=2, rgba32f) uniform image2D giColor;
layout(binding=3, rgba32f) uniform readonly image2D giAlbedo;
layout(binding=4, rgba32f) uniform readonly image2D giNormal;
layout(binding=5, rgba32f) uniform readonly image2D giPosition;
layout(binding=6, rgba16f) uniform readonly image2D giMotion;
layout(std430, binding=8) buffer GiStats {
    uint candidates;
    uint temporalAccepted;
    uint spatialAccepted;
    uint discarded;
} giStats;
layout(push_constant) uniform GiPush {
    uint width, height, frame, historyValid;
    uint temporalMMax, spatialSamples, visibilityRay, pad;
} gi;
uint giIndex(ivec2 p) { return uint(p.y) * gi.width + uint(p.x); }
bool giInside(ivec2 p) { return all(lessThan(uvec2(p), uvec2(gi.width, gi.height))); }

float giRandom(inout uint state) {
    state = 747796405u * state + 2891336453u;
    uint v = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return float(((v >> 22u) ^ v) >> 8u) * (1.0 / 16777216.0);
}
struct GiSurface {
    vec3 x;
    vec3 n;
    vec3 rho;
};
GiSurface giSurface(ivec2 p) {
    return GiSurface(imageLoad(giPosition, p).xyz,
                     normalize(2.0 * imageLoad(giNormal, p).xyz - 1.0),
                     imageLoad(giAlbedo, p).rgb);
}
vec3 giFactor(GiSurface a, GiSample s) {
    vec3 d = giSky(s) ? s.endpoint : s.endpoint - a.x;
    float cosine = max(0.0, dot(a.n, d) * inversesqrt(max(dot(d,d), 1e-12)));
    return a.rho * (cosine / GI_PI) * giUnpackLight(s.light);
}
float giJacobian(GiSample s, vec3 from, vec3 to) {
    if (giSky(s)) return 1.0;
    vec3 a = from - s.endpoint, b = to - s.endpoint;
    float aa = dot(a,a), bb = dot(b,b);
    if (min(aa, bb) < 1e-8) return 0.0;
    vec2 uv = unpackSnorm2x16(s.normal);
    vec3 n = vec3(uv, 1.0 - abs(uv.x) - abs(uv.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(uv.yx)) * mix(vec2(-1), vec2(1), greaterThanEqual(uv, vec2(0)));
    // The oct normal's length cancels. Reject flips across the tangent plane.
    float oldDot = dot(n,a);
    if (abs(oldDot) < 1e-6) return 0.0;
    float ratio = aa / bb;
    return dot(n,b) / oldDot * ratio * sqrt(ratio);
}

// Reconstruct the sum from normalized W and M at each merge. Cap M only
// after normalization, otherwise capping a long history amplifies the result.
bool giMerge(inout GiSample dst, GiSample src, GiSurface a, float jac, inout uint seed) {
    if (!(jac >= 0.1 && jac <= 10.0) || giCount(src) == 0u ||
        src.material != dst.material || giAge(src) > 7u) return false;
    float p = giLuma(giFactor(a, dst)), q = giLuma(giFactor(a, src));
    float w = q * src.weight * float(giCount(src)) * jac;
    float total = p * dst.weight * float(giCount(dst)) + w;
    if (isinf(total) || isnan(total) || total < 0.0) return false;
    uint count = giCount(dst) + giCount(src);
    bool take = giRandom(seed) * total < w;
    float target = take ? q : p;
    float weight = target > 0.0 ? total / (float(count) * target) : 0.0;
    if (isinf(weight) || isnan(weight)) return false;
    if (take) {
        dst = src;
        dst.meta &= ~GI_FRESH;
    }
    dst.weight = weight;
    dst.meta = (dst.meta & 0xffff0000u) | count;
    return true;
}
void giCap(inout GiSample s) {
    s.meta = (s.meta & 0xffff0000u) | min(giCount(s), clamp(gi.temporalMMax, 1u, 20u));
}
#endif
#endif
