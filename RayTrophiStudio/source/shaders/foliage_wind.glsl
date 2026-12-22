#ifndef FOLIAGE_WIND_GLSL
#define FOLIAGE_WIND_GLSL

// ===========================================================================
// GPU foliage wind. Two kinds of payload ride in the instance's column-3 w
// (current stream) and previous column-3 w (previous stream), written by
// raster_cull.comp:
//
//  1) GRASS (analytic, stateless). Exponent tag 0x80:
//       bits 31      : 1   bits 30..23 : 0x80   (finite, in [-4, -2))
//       [0..10]  phase01 (11 bits)
//       [11..16] sqrt(strength01) (6 bits)
//       [17..22] wind angle01 (6 bits, 5.6 degree steps)
//
//  2) HIERARCHICAL (bushes, trees). Exponent 0x81..0xFE, sign 1: the
//     exponent carries the payload's high bits, so the payload is up to
//     126 * 2^23 values -- no practical instance ceiling.
//       payload = src * 4 + level   (src = raster instance slot, level 0..3
//                                    = full, lod1, lod2, proxy card)
//     The vertex shader looks the rest up: plant state (GPU spring,
//     binding 30) and the baked pivot record of the drawn mesh (binding 31,
//     Viewport/FoliageWindBake.h).
//
// Non-wind instances carry +1.0 (or 0 for hidden), never negative.
// ===========================================================================

const uint RT_WIND_EXP_TAG = 0xC0000000u; // sign=1, exp=0x80
const uint RT_HWIND_NONE = 0xFFFFFFFFu;

// --- static buffer layout (uint words), mirrored in RasterGpuCull.h ---------
//   [0] plantCount [1] plantDescBase [2] srcBase [3] srcCount
//   [4] meshRecBase [5] meshCount [6] reserved [7] version
//   plantDesc (8 words): posX posZ H group omega0 compliance pad randomPhase
//   src entry (2 words): plant, cullMeshIndex
//   mesh rec  (4 words): record word offset per level (NONE = no record)
const uint RT_HWIND_PLANT_DESC_WORDS = 8u;
const uint RT_HWIND_HEADER_WORDS = 16u;  // FoliageWindBake::kHeaderWords
const uint RT_HWIND_BRANCH_WORDS = 8u;   // FoliageWindBake::kBranchWords
// Plant state: 6 vec4 per plant (RasterGpuCull::kPlantStateVec4).
//   a: theta.xy (world tilt, rad)  omega.xy (rad/s)
//   b: same, previous frame
//   c: load, loadPrev, phase, phasePrev
//   d: forceDir.xy, forceDirPrev.xy
//   e: lastTime, initialized, branchScale, leafScale
//   f: gust, crossGust, -, -
const uint RT_HWIND_STATE_VEC4 = 6u;
// Plant sway phase wraps here (20 x 2pi): see raster_cull.comp integratePlant.
const float RT_HWIND_PHASE_PERIOD = 125.663706144;

float packFoliageWind(float phase01, float strength01, float angle01) {
    uint qPhase = uint(floor(fract(phase01) * 2048.0)) & 2047u;
    uint qStr   = uint(clamp(round(sqrt(clamp(strength01, 0.0, 1.0)) * 63.0), 0.0, 63.0));
    uint qAng   = uint(floor(fract(angle01) * 64.0 + 0.5)) & 63u;
    uint bits   = RT_WIND_EXP_TAG | qPhase | (qStr << 11u) | (qAng << 17u);
    return uintBitsToFloat(bits);
}

float packHierWind(uint payload) {
    uint hi = payload >> 23u;
    uint lo = payload & 0x7FFFFFu;
    return uintBitsToFloat(0x80000000u | ((0x81u + hi) << 23u) | lo);
}

bool unpackHierWind(float f, out uint payload) {
    uint b = floatBitsToUint(f);
    payload = 0u;
    if ((b & 0x80000000u) == 0u) return false;
    uint e = (b >> 23u) & 0xFFu;
    if (e < 0x81u || e > 0xFEu) return false;
    payload = ((e - 0x81u) << 23u) | (b & 0x7FFFFFu);
    return true;
}

// Smooth deterministic value noise -- same hash as FoliageWindSystem.cpp's
// gustNoise, so the CPU (frozen OptiX) and GPU gust fields agree.
float rtGustSample(uint a, uint b) {
    uint h = a * 0x8da6b343u + b * 0xd8163841u + 0x9e3779b9u;
    h ^= h >> 16u; h *= 0x7feb352du;
    h ^= h >> 15u; h *= 0x846ca68bu;
    h ^= h >> 16u;
    return float(h >> 8u) * (2.0 / 16777215.0) - 1.0;
}
float rtGustNoise(float x, float z) {
    float ix = floor(x), iz = floor(z);
    uint a = uint(int(ix)), b = uint(int(iz));
    float u = x - ix, v = z - iz;
    float sx = u * u * (3.0 - 2.0 * u);
    float sz = v * v * (3.0 - 2.0 * v);
    float left = rtGustSample(a, b);
    float right = rtGustSample(a, b + 1u);
    float lo = left + sx * (rtGustSample(a + 1u, b) - left);
    float hi = right + sx * (rtGustSample(a + 1u, b + 1u) - right);
    return lo + sz * (hi - lo);
}

// Grass & low ground foliage: root-locked quadratic bend + downwind gust +
// tip flutter. All harmonics are integer multiples of `phase`, so wrapping
// 0 <-> 2*pi is seamless.
vec3 applyFoliageWind(vec3 localPos, float packedWind) {
    if (packedWind >= 0.0) return localPos;
    uint bits = floatBitsToUint(packedWind);
    if ((bits & 0xFF800000u) != RT_WIND_EXP_TAG) return localPos;
    float phase = (float(bits & 2047u) * (1.0 / 2048.0)) * 6.28318530718;
    float sSqrt = float((bits >> 11u) & 63u) * (1.0 / 63.0);
    float w = sSqrt * sSqrt;
    if (w <= 1e-5) return localPos;
    float ang = (float((bits >> 17u) & 63u) * (1.0 / 64.0)) * 6.28318530718;
    vec2 windDir = vec2(cos(ang), sin(ang));
    vec2 perpDir = vec2(-windDir.y, windDir.x);

    float h = max(localPos.y, 0.0);
    vec3 disp = vec3(0.0);
    float bendH = (h * h) / (h + 0.55);
    float gustW = smoothstep(0.0005, 0.55, w);
    float gust  = 0.30 + 0.70 * (0.65 * sin(phase) + 0.35 * sin(phase * 2.0 + 1.1));
    float crossW = 0.22 * sin(phase * 2.0 + dot(localPos.xz, vec2(5.1, 4.3)));
    float flutter = sin(phase * 3.0 + dot(localPos, vec3(7.5, 5.2, 6.8)));
    float mainAmp = (0.28 * gustW) * bendH;
    float flutAmp = (0.026 * gustW) * smoothstep(0.08, 0.65, h);
    disp.xz += windDir * (gust * mainAmp) + perpDir * (crossW * mainAmp + flutter * flutAmp);
    disp.y  -= 0.25 * dot(disp.xz, disp.xz) / max(h, 0.25);
    return localPos + disp;
}

#ifdef RT_FOLIAGE_WIND_VERTEX
layout(set = 0, binding = 30, std430) readonly buffer FoliagePlantState { vec4 hwState[]; };
layout(set = 0, binding = 31, std430) readonly buffer FoliageWindStatic { uint hwStatic[]; };

vec3 rtRotate(vec3 v, vec3 axis, float ang) {
    float c = cos(ang), s = sin(ang);
    return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0 - c));
}
vec3 rtLoadVec3(uint w) {
    return vec3(uintBitsToFloat(hwStatic[w]), uintBitsToFloat(hwStatic[w + 1u]),
                uintBitsToFloat(hwStatic[w + 2u]));
}

// The cull pass writes the same hierarchical source and LOD to both
// streams. Share the dependent table reads, never the spring samples.
struct WindRecord {
    vec3 base, up, pivot, axis;
    float height;
    uint weights, branch;
    vec4 current, previous, loads, directions;
    vec2 scales;
};
bool loadWindRecord(uint vertexIndex, float packedWind, vec2 lookup, out WindRecord r) {
    uint payload;
    if (!unpackHierWind(packedWind, payload)) return false;
    uint plant, rec;
    if (lookup.x < 0.0 && lookup.y < 0.0) {
        // raster_cull already resolved this exact source and LOD.
        plant = uint(-lookup.x) - 1u;
        rec = uint(-lookup.y) - 1u;
    } else {
        // Direct atlas draws, hidden flags and large tables use the original lookup.
        uint src = payload >> 2u;
        if (src >= hwStatic[3]) return false;
        uint se = hwStatic[2] + src * 2u;
        plant = hwStatic[se];
        uint mesh = hwStatic[se + 1u];
        if (plant >= hwStatic[0] || mesh >= hwStatic[5]) return false;
        rec = hwStatic[hwStatic[4] + mesh * 4u + (payload & 3u)];
        if (rec == RT_HWIND_NONE) return false;
    }

    uint vcount = hwStatic[rec];
    uint bcount = hwStatic[rec + 1u];
    r.base = rtLoadVec3(rec + 2u);
    r.up = rtLoadVec3(rec + 5u);
    r.height = max(uintBitsToFloat(hwStatic[rec + 8u]), 1e-4);

    uint ps = plant * RT_HWIND_STATE_VEC4;
    r.current = hwState[ps];
    r.previous = hwState[ps + 1u];
    r.loads = hwState[ps + 2u];
    r.directions = hwState[ps + 3u];
    r.scales = hwState[ps + 4u].zw;
    r.weights = 0u;
    // Packed phase, order and flex occupy only the low 18 bits.
    r.branch = RT_HWIND_NONE;
    r.pivot = r.axis = vec3(0.0);
    if (vertexIndex < vcount) {
        uint w = hwStatic[rec + RT_HWIND_HEADER_WORDS + bcount * RT_HWIND_BRANCH_WORDS + vertexIndex];
        uint bi = (w >> 2u) & 4095u;
        r.weights = w;
        if (bi < bcount) {
            uint bw = rec + RT_HWIND_HEADER_WORDS + bi * RT_HWIND_BRANCH_WORDS;
            r.pivot = rtLoadVec3(bw);
            r.axis = rtLoadVec3(bw + 4u);
            r.branch = hwStatic[bw + 7u];
        }
    }
    return true;
}

// Hierarchical deformation in the DRAWN mesh's vertex space.
//   M   : the instance's linear part (vertex-local -> world), current or previous
//   prev: evaluate the previous frame's state (motion vectors)
// Order: leaf flutter -> branch rotation about its pivot -> curved trunk bend
// about the base, all driven from the REST position so the chain is stable.
// ★ The position path must stay identical in every caller (main pass, depth
//   prepass, shadow): gl_Position is invariant and the prepass depth must match
//   bit for bit. The normal is a separate output a caller may ignore.
vec3 evalWindRecord(vec3 pos, WindRecord r, mat3 M, bool prev,
                      inout vec3 nrm) {
    // A pinned surface root must skip trunk bending as well as leaf flutter.
    if ((r.weights & 3u) == 3u) return pos;
    vec3 base = r.base;
    vec3 up = r.up;
    float H = r.height;
    vec4 state = prev ? r.previous : r.current;
    vec2 theta = state.xy;
    vec2 omega = state.zw;
    float load = prev ? r.loads.y : r.loads.x;
    float phase = prev ? r.loads.w : r.loads.z;
    vec2 fdir = prev ? r.directions.zw : r.directions.xy;
    float branchScale = r.scales.x;
    float leafScale = r.scales.y;

    // World (horizontal) vectors -> vertex space. For a similarity transform
    // M^-1 = M^T / s^2: the transpose gives the direction, angles are kept.
    mat3 Mt = transpose(M);
    vec3 wl = Mt * vec3(fdir.x, 0.0, fdir.y);
    wl -= up * dot(wl, up);
    float wlLen = length(wl);
    vec3 W = wlLen > 1e-8 ? wl / wlLen : vec3(0.0);
    vec3 tl = Mt * vec3(theta.x, 0.0, theta.y);
    tl -= up * dot(tl, up);
    float tlLen = length(tl);
    float thetaMag = length(theta);
    vec3 ol = Mt * vec3(omega.x, 0.0, omega.y);
    ol -= up * dot(ol, up);
    float olLen = length(ol);
    vec3 O = olLen > 1e-10 ? ol * (length(omega) / olLen) : vec3(0.0);

    vec3 perp0 = normalize(abs(up.y) < 0.9 ? cross(up, vec3(0.0, 1.0, 0.0))
                                           : cross(up, vec3(1.0, 0.0, 0.0)));
    vec3 side = wlLen > 1e-8 ? normalize(cross(up, W)) : perp0;

    vec3 p = pos;
    float hRest = dot(pos - base, up);

    if (r.branch != RT_HWIND_NONE) {
        uint w = r.weights;
        uint lvl = w & 3u;
        float t = float((w >> 14u) & 63u) * (1.0 / 63.0);
        float leafW = float((w >> 20u) & 63u) * (1.0 / 63.0);
        float lph = float((w >> 26u) & 63u) * (6.28318530718 / 64.0);
        vec3 pivot = r.pivot;
        vec3 axis = r.axis;
        uint pk = r.branch;
        float bph = float(pk & 255u) * (6.28318530718 / 256.0);
        // k 1 = trunk-scale branch, 2 = small branch: a bit quicker, never
        // a full octave (that read as flicker).
        // ★ Every multiple of `phase` here must be a multiple of 0.05 --
        //   the phase wraps at RT_HWIND_PHASE_PERIOD = 20 x 2pi.
        float k = ((pk >> 8u) & 3u) >= 2u ? 1.45 : 1.0;
        float flex = float((pk >> 10u) & 255u) * (2.0 / 255.0);

        // Leaf flutter about the stem: per-leaf direction and phase.
        if (lvl == 2u && leafW > 0.0) {
            float f = 0.6 * sin(phase * 2.5 + lph) + 0.4 * sin(phase * 4.1 + lph * 2.0);
            vec3 flr = W * 0.4 + side * cos(lph * 3.0) + up * (0.6 * sin(lph * 5.0));
            float fll = length(flr);
            vec3 fl = fll > 1e-5 ? flr / fll : side;
            // Leaf-sized amplitude (a few cm), not plant-height sized.
            float leafAmp = clamp(0.004 * H, 0.004, 0.04);
            p += fl * (f * leafAmp * sqrt(max(load, 0.0)) * leafW * leafScale);
        }

        // Branch: bend toward the wind's component across the branch,
        // trail the trunk's angular velocity (inertia), bob vertically.
        float osc = 0.55 + 0.45 * sin(phase * k + bph);
        vec3 bend = (W - axis * dot(W, axis)) * (load * 0.10 * flex * osc);
        vec3 Ob = O - axis * dot(O, axis);
        float obLen = length(Ob);
        if (obLen > 0.5) Ob *= 0.5 / obLen;
        bend -= Ob * 0.06;
        bend += (up - axis * dot(up, axis)) *
                (0.04 * load * flex * sin(phase * (k + 0.5) + bph * 1.7));
        bend *= branchScale;
        float bl = length(bend);
        if (bl > 1e-6) {
            vec3 rax = cross(axis, bend / bl);
            float raxLen = length(rax);
            if (raxLen > 1e-6) {
                rax /= raxLen;
                float ang = min(bl, 0.30) * (0.3 + 0.7 * t);
                p = pivot + rtRotate(p - pivot, rax, ang);
                nrm = rtRotate(nrm, rax, ang);
            }
        }
    }

    // Trunk: rotation about the base, angle along a cantilever profile so the
    // trunk curves (root still, crown leads) and its length is kept.
    if (thetaMag > 1e-7 && tlLen > 1e-10) {
        vec3 T = tl / tlLen;
        vec3 rax = cross(up, T);
        float s = clamp(hRest / H, 0.0, 1.0);
        float ang = thetaMag * (s * (6.0 - 4.0 * s + s * s) * (1.0 / 3.0));
        p = base + rtRotate(p - base, rax, ang);
        nrm = rtRotate(nrm, rax, ang);
    }
    return p;
}

vec3 applyFoliageHier(vec3 pos, uint vertexIndex, mat3 M, float packedWind, vec2 lookup, bool prev,
                      inout vec3 nrm) {
    WindRecord r;
    if (!loadWindRecord(vertexIndex, packedWind, lookup, r)) return pos;
    return evalWindRecord(pos, r, M, prev, nrm);
}
#endif // RT_FOLIAGE_WIND_VERTEX

#endif
