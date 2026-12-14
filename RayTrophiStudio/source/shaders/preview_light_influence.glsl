// Realtime light influence window (C++ twin: include/LightInfluence.h).
//
// sphere = (center.xyz, range)  range <= 0 -> unbounded
// boxMin = (min.xyz, enabled)   enabled > 0.5 -> light confined to the box
// boxMax = (max.xyz, 0)
//
// Returns the multiplier for the light's attenuation at P: 0 outside the
// influence, else Karis' (1 - (d/r)^4)^2 window, which reaches zero exactly at
// the range so a range cut never shows as a hard edge.
//
// The box carries a 2 cm margin: an author fitting the box to a room's inner
// walls must not unlight the walls themselves through float noise.

#ifndef PREVIEW_LIGHT_INFLUENCE_GLSL
#define PREVIEW_LIGHT_INFLUENCE_GLSL

const float PREVIEW_LIGHT_BOX_MARGIN = 0.02;

float previewLightInfluenceWindow(vec4 sphere, vec4 boxMin, vec4 boxMax, vec3 P) {
    if (boxMin.w > 0.5) {
        if (any(lessThan(P, boxMin.xyz - vec3(PREVIEW_LIGHT_BOX_MARGIN))) ||
            any(greaterThan(P, boxMax.xyz + vec3(PREVIEW_LIGHT_BOX_MARGIN)))) {
            return 0.0;
        }
    }
    if (sphere.w > 0.0) {
        vec3 d = P - sphere.xyz;
        float t = dot(d, d) / (sphere.w * sphere.w); // (d/r)^2
        if (t >= 1.0) return 0.0;
        float w = 1.0 - t * t;                        // 1 - (d/r)^4
        return w * w;
    }
    return 1.0;
}

#endif
