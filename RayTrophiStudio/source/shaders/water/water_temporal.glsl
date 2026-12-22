#ifndef RAYTROPHI_WATER_TEMPORAL_GLSL
#define RAYTROPHI_WATER_TEMPORAL_GLSL

// What the temporal passes (raster_taa.comp, raster_fsr_inputs.comp) need to
// know about a water pixel (W2b). Without it they moved the water with the
// motion and depth of the BED seen through it: foam dragged a ghost behind it.

// Unjittered previous minus current UV: the contract of material_preview_frag's
// motion attachment. 65504 = "reproject with the camera from the depth buffer".
layout(location = 1) out vec2 outMotion;
// 0 = no water. Water shades from waves and reflections that no single motion
// vector follows, so the history is trusted less: foam least of all.
layout(location = 2) out float outReactive;

const float WATER_REACTIVE_BASE = 0.12;

// `prev` = where this piece of surface was at the previous frame.
void waterWriteTemporal(vec3 cur, vec3 prev, float alpha, float reactive) {
    outMotion = vec2(65504.0, 0.0);
    outReactive = clamp(reactive, 0.0, 0.9) * smoothstep(0.0, 0.3, alpha);
    if (pc.temporal.x < 0.5 || alpha < 0.35) {
        return; // a film of water: the ground under it is what you see
    }
    vec4 c = pc.motionViewProj * vec4(cur, 1.0);
    vec4 p = pc.prevViewProj * vec4(prev, 1.0);
    if (c.w > 1e-4 && p.w > 1e-4) {
        outMotion = clamp((p.xy / p.w - c.xy / c.w) * 0.5, vec2(-100.0), vec2(100.0));
    }
}

#endif // RAYTROPHI_WATER_TEMPORAL_GLSL
