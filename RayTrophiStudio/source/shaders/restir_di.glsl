// Experimental DI variant only. The camera AOV words are inputs until
// shadeSceneHit writes them. Skin and water always own their return values.
const uint DI_REQUEST = 1u << 29;
#ifdef DI_RAYGEN
layout(set=0, binding=46, std430) readonly buffer DiHistory { GiPacked diHistory[]; };
void diRequest(uint i, vec3 origin) {
    payload.primaryPreviousSkinPosition = vec3(0);
    payload.primaryABT = DI_REQUEST;
    if ((cam.debugFlags & 0x40000000u) == 0u) return;
    GiPacked p = diHistory[i];
    GiSample s = giRead(p);
    if (giCount(s) == 0u || giAge(s) >= 7u || s.light >= min(cam.lightCount, 65536u)) return;
    float depth = length(s.endpoint - origin);
    if (!(depth < 65504.0)) return;
    payload.primaryARG = s.light | packHalf2x16(vec2(0, depth));
    payload.primaryABT |= p.normalWeightMeta.y;
    payload.primaryNrm = p.normalWeightMeta.x;
}
GiSample diResult(vec3 pos) {
    vec3 v = payload.primaryPreviousSkinPosition;
    if (!(v.x < 0.0 && v.y > 0.0 && v.z >= 1.0)) return giEmpty();
    uint bits = uint(v.z);
    return GiSample(pos, payload.primaryNrm, uint(-v.x - 1.0), v.y,
                    (bits & 31u) | (((bits >> 5) & 7u) << 16) |
                    ((bits & 256u) != 0u ? GI_FRESH : 0u),
                    payload.primaryMeta & PL_MATID_MASK);
}
#else
float diTarget(int i, vec3 x, vec3 n, float thin) {
    vec3 d = lights.l[i].position.xyz - x;
    float cosine = dot(n, d) * inversesqrt(max(dot(d,d), 1e-12));
    // Keep support for finite emitters whose centre lies below the horizon.
    return smart_light_weight_gl(i, x) * max(0.03, max(cosine, -thin * cosine));
}
void diSelect(inout RtSurfaceLights pick, uvec3 prior, vec3 x, vec3 n, float thin) {
    if ((prior.y & DI_REQUEST) == 0u || pick.sampledLocal < 0 ||
        (payload.primaryMeta & (PL_PRIMARY_SKINNED | PL_PRIMARY_PREVIOUS_SKIN |
                                PL_WATER_V4_CROSSED)) != 0u) return;
    int id = pick.sampledLocal;
    float invPdf = 1.0 / pick.samplePdfLocal;
    uint age = 0u, m = 1u;
    uint oldM = min((prior.y >> 16) & 31u, 7u);
    uint oldId = prior.x & 65535u;
    float depth = unpackHalf2x16(prior.x).y;
    uint flags = 0u;
    if (oldM > 0u && oldId < cam.lightCount &&
        (prior.y & 65535u) == (payload.primaryMeta & PL_MATID_MASK) &&
        abs(gl_HitTEXT - depth) < max(0.03, 0.04 * depth) &&
        dot(plUnpackNormal(packSnorm2x16(unpackSnorm4x8(prior.z).xy)),
            plUnpackNormal(payload.primaryNrm)) > 0.9) {
        float target = diTarget(id, x, n, thin);
        float prev = diTarget(int(oldId), x, n, thin);
        float history = prev * unpackHalf2x16(prior.z).y * float(oldM);
        float sum = target * invPdf + history;
        if (target > 0.0 && history > 0.0 && !isinf(sum)) {
            m += oldM;
            flags = (prior.y & GI_FRESH) != 0u ? 256u : 0u;
            if (rnd(payload.seed) * sum < history) {
                id = int(oldId);
                target = prev;
                age = ((prior.y >> 21) & 7u) + 1u;
            }
            invPdf = sum / (float(m) * target);
            pick.sampledLocal = id;
            pick.samplePdfLocal = 1.0 / invPdf;
        }
    }
    if (invPdf > 0.0 && invPdf <= 65504.0)
        payload.primaryPreviousSkinPosition = vec3(-1.0 - float(id), invPdf,
                                                   float(m | (age << 5) | flags));
}
#endif
