#ifndef RT_SURFACE_FINISH_DETAIL
#define RT_SURFACE_FINISH_DETAIL

// Match ImpactPaintProfile. Bits 25 and 26 are the independent cutout flags.
uint finishProfile(uint flags) {
    return (flags >> 27u) & 7u;
}

float finishRoughness(uint profile) {
    const float values[6] = float[6](0.30, 0.44, 0.84, 0.92, 0.72, 0.88);
    return values[min(profile, 5u)];
}

bool finishSteel(uint profile) {
    return profile == 1u || profile == 5u;
}

// Analytic derivative of a smooth 3D height field. One lattice lookup gives
// all three slopes without finite differences or a second UV unwrap.
vec3 finishSlope(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 t = f * f * (3.0 - 2.0 * f);
    vec4 a = vec4(pd_hash3(i), pd_hash3(i + vec3(1,0,0)),
                  pd_hash3(i + vec3(0,1,0)), pd_hash3(i + vec3(1,1,0)));
    vec4 b = vec4(pd_hash3(i + vec3(0,0,1)), pd_hash3(i + vec3(1,0,1)),
                  pd_hash3(i + vec3(0,1,1)), pd_hash3(i + vec3(1,1,1)));
    vec4 xy = mix(a, b, t.z);
    vec4 dz = b - a;
    return 6.0 * f * (1.0 - f) * vec3(
        mix(xy.y - xy.x, xy.w - xy.z, t.y),
        mix(xy.z - xy.x, xy.w - xy.y, t.x),
        mix(mix(dz.x, dz.y, t.x), mix(dz.z, dz.w, t.x), t.y));
}

// World-anchored finish for stationary profiled surfaces. Projecting the slope
// onto the mapped normal's tangent plane preserves the authored panel relief.
void applyFinishDetail(vec3 p, vec3 support, vec3 view, float footprint,
                       float scale, float strength, float coverage, bool steel,
                       inout vec3 n, inout vec3 color, inout float rough, inout float metal) {
    float amount = clamp(strength, 0.0, 1.0) * (1.0 - coverage);
    vec3 q = p * max(scale, 0.1);
    float floorWeight = smoothstep(0.42, 0.94, support.y);
    float regionNoise = pd_vnoise3(q * 0.49 + vec3(8.4, 31.9, 4.3));
    float streak = pd_vnoise3(q * mix(vec3(6.3, 0.62, 6.3), vec3(2.3), floorWeight));
    float grit = pd_vnoise3(q * 13.6 + vec3(17.4, 2.1, 6.2));
    float grime = smoothstep(0.38, 0.79, regionNoise * 0.55 + streak * 0.30 + grit * 0.15);
    float damp = smoothstep(0.52, 0.76, 0.55 * (1.0 - regionNoise) + 0.45 * streak)
               * mix(0.46, 1.0, floorWeight);
    float rust = steel ? smoothstep(0.61, 0.79, 0.42 * streak + 0.33 * grit + 0.25 * regionNoise)
                       * (0.38 + 0.62 * metal) : 0.0;
    color *= 1.0 - amount * (0.42 * grime + 0.29 * damp);
    color = mix(color, vec3(0.155, 0.045, 0.014) * (0.6 + grit), amount * rust);
    metal *= 1.0 - amount * rust;
    rough = clamp(rough + amount * (0.14 * grime + 0.32 * rust - 0.40 * damp), 0.07, 1.0);

    float frequency = 96.0 * sqrt(max(scale, 0.1));
    float fade = 1.0 - smoothstep(0.22, 0.63, footprint * frequency);
    if (fade > 0.0) {
        vec3 slope = finishSlope(p * frequency);
        vec3 tangent = slope - n * dot(n, slope);
        float gain = amount * fade * (0.24 + 0.12 * grit - 0.14 * damp);
        vec3 mapped = normalize(n - gain * tangent);
        if (dot(mapped, view) > 0.0 && dot(mapped, support) > 0.0) {
            n = mapped;
        }
    }
}
#endif
