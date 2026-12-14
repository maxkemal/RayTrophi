#ifndef WEATHER_SURFACE_IMPACT_GLSL
#define WEATHER_SURFACE_IMPACT_GLSL
vec3 rainCell(vec2 cell) {
    vec3 h = fract(vec3(cell.xyx) * vec3(0.1031, 0.1030, 0.0973));
    h += dot(h, h.yxz + 33.33);
    return fract((h.xxy + h.yzz) * h.zyx);
}

// One deterministic event per world cell, shared by material and airborne passes.
bool rainEvent(vec2 xz, float time, float rate, out vec2 site, out float age, out float phase) {
    vec2 cell = floor(xz * 2.5);
    float frequency = 0.85 + 1.25 * clamp(rate / 32.0, 0.0, 1.0);
    float cycle = time * frequency + rainCell(cell).z;
    vec3 impact = rainCell(cell + vec2(17.0, 31.0) * floor(cycle));
    age = fract(cycle) / frequency;
    // Leave room for the front and its trailing crest within the same cell.
    site = (cell + mix(vec2(0.43), vec2(0.57), impact.xy)) * 0.40;
    phase = impact.z * 6.2831853;
    return age < 0.46 && impact.z < min(rate * 0.20, 1.0);
}
#endif
