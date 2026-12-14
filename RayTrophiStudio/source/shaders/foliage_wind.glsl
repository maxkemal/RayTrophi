#ifndef FOLIAGE_WIND_GLSL
#define FOLIAGE_WIND_GLSL

// 3-tier hierarchical GPU foliage wind (Leaf flutter -> Branch sway -> Trunk bend).
// Packed into inModelCol3.w (current) and inPreviousModel3.w (previous) by
// raster_cull.comp so main pass, depth prepass (invariant gl_Position) and
// TAA motion vectors (vPreviousClip) share bit-exact per-vertex displacement
// with zero extra vertex attributes or descriptors.
//
// IEEE-754 float32 safe bit-packing:
//   bit 31      : 1 (negative -> never equals +1.0 of non-wind matrices)
//   bits 30..23 : 0x80 (exponent 128 -> finite normal float in [-4.0, -2.0))
//   bits 22..0  : 23-bit lossless payload:
//     [0..10]  11 bits: phase01 in [0, 1)  (2048 steps over 2*pi = 0.00307 rad)
//     [11..16]  6 bits: sqrt(strength01)   (high precision at light breeze)
//     [17..20]  4 bits: windAngle01        (16 directions, 22.5 deg steps)
//     [21..22]  2 bits: heightClass        (0=grass, 1=bush, 2=med tree, 3=tall tree)

const uint RT_WIND_EXP_TAG = 0xC0000000u; // sign=1, exp=0x80

float packFoliageWind(float phase01, float strength01, float angle01, uint heightClass) {
    uint qPhase = uint(floor(fract(phase01) * 2048.0)) & 2047u;
    uint qStr   = uint(clamp(round(sqrt(clamp(strength01, 0.0, 1.0)) * 63.0), 0.0, 63.0));
    uint qAng   = uint(floor(fract(angle01) * 16.0)) & 15u;
    uint qCls   = heightClass & 3u;
    uint bits   = RT_WIND_EXP_TAG | qPhase | (qStr << 11u) | (qAng << 17u) | (qCls << 21u);
    return uintBitsToFloat(bits);
}

// All wave harmonics use exact integer multiples of `phase` (1, 2, 3, 5) so
// wrapping across 0 <-> 2*pi is C-infinity continuous with zero frame jumps.
vec3 applyFoliageWind(vec3 localPos, vec3 worldOrigin, float packedWind) {
    if (packedWind >= 0.0) {
        return localPos;
    }
    uint bits = floatBitsToUint(packedWind);
    if ((bits & 0xFF800000u) != RT_WIND_EXP_TAG) {
        return localPos;
    }
    float phase   = (float(bits & 2047u) * (1.0 / 2048.0)) * 6.28318530718;
    float sSqrt   = float((bits >> 11u) & 63u) * (1.0 / 63.0);
    float w       = sSqrt * sSqrt; // [0, 1] effective wind strength
    if (w <= 1e-5) {
        return localPos;
    }
    float ang     = (float((bits >> 17u) & 15u) * (1.0 / 16.0)) * 6.28318530718;
    uint  cls     = (bits >> 21u) & 3u;

    vec2 windDir  = vec2(cos(ang), sin(ang));
    vec2 perpDir  = vec2(-windDir.y, windDir.x);

    float h = max(localPos.y, 0.0);
    vec3 disp = vec3(0.0);

    if (cls == 0u) {
        // Grass & low ground foliage: root-locked quadratic bend + downwind gust + tip flutter.
        // Scale smoothly from 0 (no constant floor) so 0.8 m/s light air is a gentle shimmer.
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

    float r = length(localPos.xz);

    if (cls == 1u) {
        // Bush / shrub: nimble leaf flutter at light wind, twig/branch sway at medium wind.
        float leafW   = smoothstep(0.0005, 0.16, w);
        float branchW = smoothstep(0.06, 0.45, w);
        float baseW   = smoothstep(0.35, 1.00, w);

        float leafMask = smoothstep(0.15, 0.70, r + h * 0.55) * smoothstep(0.10, 0.45, h);
        float leafOsc  = 0.65 * sin(phase * 5.0 + dot(localPos, vec3(5.3, 4.9, 4.7)))
                       + 0.35 * sin(phase * 3.0 + dot(localPos, vec3(-4.1, 3.7, 5.1)));
        float leafAmp  = (0.028 * leafW) * leafMask;
        disp.xz += (windDir * 0.6 + perpDir * 0.8) * (leafOsc * leafAmp);
        disp.y  += leafOsc * leafAmp * 0.35;

        if (branchW > 0.001) {
            float brOsc = 0.7 * sin(phase * 2.0 + dot(localPos.xz, vec2(1.4, 1.1)) + h * 0.5)
                        + 0.3 * sin(phase + h * 0.3);
            float brAmp = 0.10 * branchW * smoothstep(0.15, 1.0, r) * smoothstep(0.15, 0.8, h);
            disp.xz += windDir * (brOsc * brAmp) + perpDir * (brOsc * brAmp * 0.25);
        }
        if (baseW > 0.001) {
            float bendH = (h * h) / (h + 1.8);
            float bOsc  = 0.30 + 0.70 * sin(phase);
            disp.xz += windDir * (bOsc * 0.14 * baseW * bendH);
        }
        return localPos + disp;
    }

    // Trees (cls == 2 medium, cls == 3 tall):
    //   Tier 1 (light breeze)  : outer leaves/needles flutter; trunk is 100% still.
    //   Tier 2 (moderate wind) : branches sway proportionally to radial lever arm.
    //   Tier 3 (strong/storm)  : elastic curved trunk bend (never rigid pole tilt).
    float leafW   = smoothstep(0.0005, 0.14, w);
    float branchW = smoothstep(0.07, 0.44, w);
    float trunkW  = smoothstep(0.35, 1.00, w);

    // Tier 1: Leaf / needle flutter (canopy + treetop only, trunk core stays 0)
    float canopyMask = clamp(
        smoothstep(0.28, 1.15, r) * smoothstep(0.55, 1.60, h) +
        smoothstep(2.6, 5.5, h) * 0.65,
        0.0, 1.0);
    if (canopyMask > 0.001 && leafW > 0.001) {
        float leafOsc = 0.65 * sin(phase * 5.0 + dot(localPos, vec3(4.1, 4.7, 3.8)))
                      + 0.35 * sin(phase * 3.0 + dot(localPos, vec3(-3.3, 2.9, 4.5)));
        float leafAmp = (0.036 * leafW) * canopyMask;
        disp.xz += (windDir * 0.55 + perpDir * 0.85) * (leafOsc * leafAmp);
        disp.y  += leafOsc * leafAmp * 0.35;
    }

    // Tier 2: Branch sway (radial lever arm from trunk axis, zero at trunk core)
    if (branchW > 0.001) {
        float branchMask = smoothstep(0.38, 1.90, r) * smoothstep(0.75, 2.40, h);
        if (branchMask > 0.001) {
            float lever = min(r, 4.0) * 0.35;
            float brOsc = 0.70 * sin(phase * 2.0 + dot(localPos.xz, vec2(0.85, 0.71)) + h * 0.35)
                        + 0.30 * sin(phase + dot(localPos.xz, vec2(-0.55, 0.65)));
            float brAmp = 0.14 * branchW * branchMask * lever;
            disp.xz += windDir * (brOsc * brAmp) + perpDir * (brOsc * brAmp * 0.30);
            disp.y  -= abs(brOsc) * brAmp * 0.18;
        }
    }

    // Tier 3: Curved elastic trunk bend (ONLY in strong wind / storm)
    if (trunkW > 0.001) {
        float stiffness = (cls == 3u) ? 9.5 : 6.0;
        float trunkCurve = (h * h) / (h + stiffness);
        float trOsc = 0.30 + 0.70 * (0.75 * sin(phase) + 0.25 * sin(phase * 2.0 + 0.9));
        float trAmp = (cls == 3u ? 0.10 : 0.13) * trunkW * trunkCurve;
        disp.xz += windDir * (trOsc * trAmp) + perpDir * (sin(phase * 2.0) * trAmp * 0.15);
    }

    return localPos + disp;
}

#endif
