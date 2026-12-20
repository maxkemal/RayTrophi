#ifndef RAYTROPHI_WATER_V4_SHORE_BREAK_GLSL
#define RAYTROPHI_WATER_V4_SHORE_BREAK_GLSL

// Directional shoreline wave breaking (shoaling -> crest curl -> swash runup)
// driven by baked ShoreFieldData (r=depth, g=signedDistance, b=normalX, a=normalZ).
struct WaterShoreBreakSample {
    float heightOffset;  // meters (adds shoaling swell + swash runup)
    vec2  slopeOffset;   // wave face slope leaning shoreward
    float breakingFoam;  // 0..1 plunging crest + advancing bore foam
    float recedingFoam;  // 0..1 thin lacy backwash foam
    float waveDamping;   // 0..1 attenuates deep-ocean FFT near very shallow shore
};

WaterShoreBreakSample waterEvaluateShoreBreak(float depthMeters,
                                              float shoreSdfMeters,
                                              float timeSeconds,
                                              float breakerZoneMeters,
                                              float waveSpeed,
                                              float waveHeight,
                                              float shoalingStrength) {
    WaterShoreBreakSample s;
    s.heightOffset = 0.0;
    s.slopeOffset = vec2(0.0);
    s.breakingFoam = 0.0;
    s.recedingFoam = 0.0;
    s.waveDamping = 1.0;

    float zone = max(breakerZoneMeters, 1.0);
    // Negative SDF = inside water; shoreNorm = 0 at waterline, 1 at outer breaker zone.
    float distFromShore = max(-shoreSdfMeters, 0.0);
    float shoreNorm = clamp(distFromShore / zone, 0.0, 1.0);

    // Smoothly attenuate deep-ocean choppy FFT right at the beach edge.
    s.waveDamping = smoothstep(0.0, 0.35, shoreNorm) * smoothstep(0.0, 1.2, max(depthMeters, 0.0));

    if (distFromShore > zone * 1.15) {
        return s;
    }

    // Slow phase velocity in shallow water (c ~ sqrt(g * h)) compresses wavelength.
    float shallowCompress = mix(1.85, 1.0, shoreNorm);
    float phase = shoreNorm * 12.56637 * shallowCompress + timeSeconds * max(waveSpeed, 0.25) * 2.2;
    float baseSin = sin(phase);
    float baseCos = cos(phase);

    // Skewed sawtooth shoaling profile: crests lean steeply toward the beach.
    float skewWave = baseSin + 0.38 * sin(2.0 * phase - 0.55);
    float shoalEnvelope = smoothstep(0.0, 0.14, shoreNorm) * (1.0 - smoothstep(0.55, 1.0, shoreNorm));
    float amp = max(waveHeight, 0.0) * max(shoalingStrength, 0.0) * shoalEnvelope;

    s.heightOffset = skewWave * amp;
    float slopeMag = (baseCos + 0.76 * cos(2.0 * phase - 0.55)) * amp * 1.35;
    s.slopeOffset = vec2(slopeMag, 0.0);

    // Plunging crest foam where wave peaks steepen in the breaker zone.
    float crestPeak = smoothstep(0.55, 0.98, baseSin);
    float breakZoneMask = smoothstep(0.04, 0.22, shoreNorm) * (1.0 - smoothstep(0.45, 0.85, shoreNorm));
    s.breakingFoam = clamp(crestPeak * breakZoneMask * 1.25, 0.0, 1.0);

    // Thin advancing/receding swash sheet right along the waterline.
    float swashMask = 1.0 - smoothstep(0.0, 0.24, shoreNorm);
    float swashS = 0.5 + 0.5 * sin(timeSeconds * max(waveSpeed, 0.25) * 1.6 - shoreNorm * 6.0);
    float swashPulse = swashS * swashS;
    s.recedingFoam = clamp(swashMask * mix(0.28, 0.95, swashPulse), 0.0, 1.0);
    return s;
}

#endif // RAYTROPHI_WATER_V4_SHORE_BREAK_GLSL
