#ifndef RAYTROPHI_WATER_FALL_GLSL
#define RAYTROPHI_WATER_FALL_GLSL

// W6b: falling water. The pattern lives in (metres across, seconds since the
// lip): a strand keeps its time of flight, so it is stretched exactly as the
// water speeds up and never shears however long the clock runs.

// Integer hash: the time coordinate reaches 10^4 cells before the clock wraps,
// where fract-of-product hashes band.
float waterFallHash(ivec2 c) {
    uint h = uint(c.x) * 374761393u + uint(c.y) * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return float((h ^ (h >> 16)) & 0xffffffu) * (1.0 / 16777215.0);
}

float waterFallNoise(vec2 p) {
    vec2 f = floor(p);
    ivec2 i = ivec2(f);
    f = p - f;
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(waterFallHash(i), waterFallHash(i + ivec2(1, 0)), f.x),
               mix(waterFallHash(i + ivec2(0, 1)), waterFallHash(i + ivec2(1, 1)), f.x), f.y);
}

struct WaterFallSheet {
    float density;  // 0..1, strands of water
    vec2 slope;     // surface slope across, down
    float torn;     // 0 = closed glassy sheet, 1 = broken into strands
    float white;    // 0..1 foam cover
    float froth;    // 0..1 brightness inside the white
};

// Distance (m) a sheet falls before it breaks up: thicker ones hold longer
// (breakup length ~ discharge^0.32).
float waterFallBreakup(float unitDischarge) {
    return 5.0 * pow(max(unitDischarge, 1e-3), 0.32);
}

// How far (m) the falling sheet bulges off its line, -1..1 times `reach`. In
// (across, flight) like everything else here: a bulge falls with its water.
float waterFallBulge(float across, float flight, float timeSec) {
    float t = flight - timeSec;
    return (waterFallNoise(vec2(across * 0.9, t * 1.3)) * 0.70 +
            waterFallNoise(vec2(across * 2.1 + 31.0, t * 2.4)) * 0.30) * 2.0 - 1.0;
}

#ifdef WATER_FALL_SHADING
WaterFallSheet waterFallSheet(float across, float flight, float fallen, float unitDischarge,
                              float timeSec, float viewDist, vec2 gAcross, vec2 gFlight) {
    WaterFallSheet o;
    float t = flight - timeSec;
    float sway = 0.10 * waterFallNoise(vec2(across * 0.6, t * 0.9)); // more, and the strands turn to noodles
    vec2 p = vec2(across + sway, t);
    float broad = waterFallNoise(p * vec2(1.7, 2.6));
    vec2 q = p * vec2(5.3, 4.3) + 19.0;
    float strand = waterFallNoise(q);
    // Fine threads shrink under a pixel with distance; their mean takes over.
    float detail = 1.0 - smoothstep(10.0, 45.0, viewDist);
    float fine = 0.5;
#ifndef WATER_MOBILE_TIER
    if (detail > 0.0) {
        fine = mix(0.5, waterFallNoise(p * vec2(17.0, 7.9) + 53.0), detail);
    }
#endif
    // Froth inside the strands, drawn out along the fall.
    vec4 froth = textureGrad(uWaterDetail, vec2(p.x * 0.55, p.y * 0.42),
                             vec2(gAcross.x * 0.55, gFlight.x * 0.42),
                             vec2(gAcross.y * 0.55, gFlight.y * 0.42));
    o.density = broad * 0.36 + strand * 0.28 + fine * 0.14 + froth.r * 0.22;
    o.froth = froth.g * 0.45 + froth.r * 0.55;
    float side = waterFallNoise(q + vec2(0.35, 0.0));
    float along = waterFallNoise(q + vec2(0.0, 0.35));
    float L = waterFallBreakup(unitDischarge);
    o.torn = smoothstep(0.10, 0.9, fallen / L);
    o.slope = vec2(side - strand, along - strand) * mix(0.5, 1.6, o.torn) / (1.0 + viewDist * 0.03);
    float air = clamp(fallen / (0.55 * L), 0.0, 1.0);
    // Even at the lip the sheet has taken some air: never clear glass.
    o.white = clamp(air * (0.55 + 0.75 * o.density) + (1.0 - air) * smoothstep(0.55, 0.80, o.density) * 0.5, 0.0, 0.97);
    return o;
}
#endif // WATER_FALL_SHADING

#endif // RAYTROPHI_WATER_FALL_GLSL
