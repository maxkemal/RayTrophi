#ifndef RAYTROPHI_WATER_V4_SHORE_FLOW_GLSL
#define RAYTROPHI_WATER_V4_SHORE_FLOW_GLSL

// Dual-phase flow map sampling (Vlachos 2010): avoids UV stretching over time.
vec4 waterSampleDualPhaseFlow(sampler2D tex,
                              vec2 uv,
                              vec2 flowDirSpeed,
                              float timeSeconds,
                              float cycleSeconds,
                              float uvScale) {
    float cycle = max(cycleSeconds, 0.1);
    float phase0 = fract(timeSeconds / cycle);
    float phase1 = fract(timeSeconds / cycle + 0.5);
    float blend = abs(0.5 - phase0) * 2.0;

    vec2 offset = flowDirSpeed * uvScale;
    vec4 s0 = texture(tex, uv - offset * phase0);
    vec4 s1 = texture(tex, uv - offset * phase1);
    return mix(s0, s1, blend);
}

// Shallow-water shoaling and swash breaking wave profile near shorelines.
float waterShoalingWaveFactor(float depthMeters, float shoreDistance, float swashPhase) {
    float safeDist = max(shoreDistance, 0.1);
    float shoreNorm = clamp(depthMeters / safeDist, 0.0, 1.0);
    float shoalEnvelope = (1.0 - shoreNorm) * smoothstep(0.0, 0.12, shoreNorm);
    float breakingWave = pow(0.5 + 0.5 * sin((1.0 - shoreNorm) * 10.0 - swashPhase), 3.0);
    return clamp(shoalEnvelope * 1.35 + breakingWave * (1.0 - shoreNorm) * 0.85, 0.0, 1.0);
}

// Automatic shoreline wetness factor for terrain/rock shading above waterline.
float waterShorelineWetnessFactor(float waterElevation,
                                  float waveRunup,
                                  float worldY,
                                  float wetBandHeight) {
    float band = max(wetBandHeight, 0.01);
    float topY = waterElevation + max(waveRunup, 0.0) + band;
    if (worldY >= topY) {
        return 0.0;
    }
    if (worldY <= waterElevation + max(waveRunup, 0.0)) {
        return 1.0;
    }
    float u = (worldY - (waterElevation + max(waveRunup, 0.0))) / band;
    return 1.0 - smoothstep(0.0, 1.0, u);
}

#endif // RAYTROPHI_WATER_V4_SHORE_FLOW_GLSL
