#ifndef WEATHER_SURFACE_FLOW_GLSL
#define WEATHER_SURFACE_FLOW_GLSL
// Shared by wet-paint texel advection and the analytic water film on steep meshes.
float surfaceFlowScale(float runoff, float slope, float metric, float wet, float dt) {
    return min(6.0, runoff * max(0.18, slope) * metric * max(wet, 0.05) * dt * 60.0 * 1.65);
}

float surfaceFlowAlpha(float scale, float metric) {
    return clamp(scale * (0.26 + (metric - 1.0) * 0.12), 0.0, 1.0);
}
#endif
