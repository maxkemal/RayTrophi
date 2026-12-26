#ifndef WATER_TURBIDITY_GLSL
#define WATER_TURBIDITY_GLSL
#include "water_shore_field.glsl"

#define RAYTROPHI_WATER_TURBIDITY_GLSL
// Wind-driven drift for open water, flow velocity for rivers.
// Periodic lattice wraps at the water clock boundary without a phase jump.
float waterSedimentField(vec3 p, float bed, float breaker, vec2 drift, float seconds) {
    vec2 q = p.xz * 0.34 - round(drift * 0.34 * 3600.0 / 16.0)
                          * (16.0 * seconds / 3600.0) + p.y * vec2(0.12, -0.09);
    vec2 cell = floor(q);
    vec2 f = smoothstep(vec2(0), vec2(1), fract(q));
    float plume = mix(mix(waterHash12(mod(cell, 16.0)),
                          waterHash12(mod(cell + vec2(1,0), 16.0)), f.x),
                      mix(waterHash12(mod(cell + vec2(0,1), 16.0)),
                          waterHash12(mod(cell + 1.0, 16.0)), f.x), f.y);
    return clamp((0.18 + 0.56*bed + 0.8*breaker) * (0.6 + plume), 0.0, 1.0);
}

// What a share `s` of sediment does to the water; one place for all bodies.
void waterSedimentOptics(float s, inout vec3 absorption, inout vec3 scatter) {
    absorption += s * vec3(0.6, 1.05, 1.45);
    scatter = mix(scatter, vec3(0.36, 0.28, 0.15), s);
}

void waterSediment(vec3 p, sampler2D field, vec4 region, vec4 wave,
                   float amount, float bedDepth, float level, vec2 wind, float seconds,
                   inout vec3 absorption, inout vec3 scatter) {
    if (amount <= 0.0) return;
    WaterShoreSample shore = waterSampleShore(field, region, p.xz);
    float depth = shore.valid > 0.5 ? shore.depth : bedDepth;
    float bed = exp(-max(p.y - level + depth, 0.0) * 0.85);
    float breaker = shore.valid * (1.0 - smoothstep(0.0, 5.0, abs(shore.sdf)))
                    * clamp(wave.x * 1.4, 0.0, 1.0);
    vec2 drift = wind.x * 0.01 * vec2(cos(wind.y), sin(wind.y));
    float s = amount * waterSedimentField(p, bed, breaker, drift, seconds);
    waterSedimentOptics(s, absorption, scatter);
}
#endif
