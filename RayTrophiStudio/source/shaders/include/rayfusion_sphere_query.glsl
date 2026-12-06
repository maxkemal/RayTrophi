#ifndef RAYFUSION_SPHERE_QUERY_GLSL
#define RAYFUSION_SPHERE_QUERY_GLSL

// Shared analytic sphere intersection contract for RayFusion rayQueryEXT passes.
// CustomIndex sentinel written into TLAS sphere instances on the CPU side.
const uint RF_SPHERE_CUSTOM_INDEX = 0x00FF0000u;

// 32-byte std430 sphere record indexed by gl_PrimitiveIndex / rayQuery primitive index.
struct RfSphereRecord {
    vec4 centerRadius;
    uint materialId;
    float objectRandom;
    uint pad0;
    uint pad1;
};

// Analytic ray-sphere intersection against world-space sphere (centerRadius.xyz, r = centerRadius.w).
// Returns true and writes nearest hit distance in [tMin, tMax) to tHit.
bool rfIntersectSphereRay(vec3 rayOrigin, vec3 rayDir, float tMin, float tMax,
                          vec4 centerRadius, out float tHit) {
    tHit = 0.0;
    float r = centerRadius.w;
    if (r <= 0.0) return false;
    float dirLen = length(rayDir);
    if (dirLen <= 1e-12) return false;
    vec3 d = rayDir / dirLen;
    vec3 oc = rayOrigin - centerRadius.xyz;
    float b = dot(oc, d);
    float c = dot(oc, oc) - r * r;
    float disc = b * b - c;
    if (disc < 0.0) return false;
    float s = sqrt(disc);
    float t0 = (-b - s) / dirLen;
    if (t0 >= tMin && t0 < tMax) {
        tHit = t0;
        return true;
    }
    float t1 = (-b + s) / dirLen;
    if (t1 >= tMin && t1 < tMax) {
        tHit = t1;
        return true;
    }
    return false;
}

#endif
