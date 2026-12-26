#version 450
#extension GL_GOOGLE_include_directive : require
#include "fauna_common.glsl"

layout(location = 0) in vec3 vNormal;
layout(location = 1) in vec2 vUv;
layout(location = 2) flat in uvec2 vPart;
layout(location = 3) flat in vec3 vSun;
layout(location = 4) flat in vec3 vSkyUp;
layout(location = 5) flat in vec3 vSkyDown;
layout(location = 6) flat in vec2 vGlowSeed;
layout(location = 0) out vec4 outColor;

layout(location=11) in vec4 motionNow;
layout(location=12) in vec4 motionOld;
layout(location=1) out vec2 outMotion;

void main() {
    outMotion = faunaDelta(motionNow, motionOld);
    InsectLook look = frame.looks[vPart.y];
    if (vPart.x == 3u) {
        float r2 = dot(vUv, vUv);
        if (r2 >= 1.0) discard;
        float halo = exp(-5.0 * r2) - exp(-5.0);
        outColor = vec4(encode(look.glow.rgb * vGlowSeed.x * 2.5 * halo), 0.0);
        return;
    }

    vec3 albedo = look.body.rgb;
    vec3 n = normalize(vNormal);
    vec3 emitted = vec3(0.0);
    float through = 0.0;
    if (vPart.x == 0u) {
        albedo *= vUv.x < 0.5 ? 0.80 + 0.20 * cos(vUv.x * 62.0) : 1.0; // abdomen rings
        albedo = mix(albedo, albedo * 0.35, smoothstep(0.92, 0.97, vUv.x) * step(0.1, abs(n.y))); // eyes
        emitted = look.glow.rgb * vGlowSeed.x * 6.0 * (1.0 - smoothstep(0.22, 0.34, vUv.x));
    } else if (vPart.x == 1u) {
        float vein = 1.0 - smoothstep(0.03, 0.09, abs(fract((vUv.y * 0.5 + 0.5) * 5.0 + vUv.x * 0.8) - 0.5));
        float rim = smoothstep(0.70, 0.93, max(vUv.x, abs(vUv.y) * (0.55 + 0.45 * vUv.x)));
        if (look.shape.y > 0.5) {
            // Clear membrane: dithered, so that depth stays right and TAA smooths it.
            float cover = 0.24 + 0.55 * max(vein, rim * 0.7);
            float noise = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715))));
            if (cover < noise) discard;
            albedo = mix(look.wing.rgb, look.edge.rgb, max(vein * 0.8, rim));
        } else {
            float spot = 1.0 - smoothstep(0.03, 0.05, length(vec2((vUv.x - 0.84) * 1.2, fract(vUv.y * 2.5) * 0.4 - 0.2)));
            albedo = mix(look.wing.rgb, look.edge.rgb, clamp(rim + 0.35 * vein * vUv.x, 0.0, 1.0));
            albedo = mix(albedo, vec3(0.85), 0.7 * spot * rim);
        }
        through = 0.45;
    }
    albedo *= 0.90 + 0.20 * vGlowSeed.y; // individuals differ a little

    float ndl = dot(n, frame.sunDir.xyz);
    float direct = through > 0.0 ? mix(abs(ndl), 1.0, 0.15) * (ndl > 0.0 ? 1.0 : 0.75) : max(ndl, 0.0);
    vec3 sky = through > 0.0 ? 0.5 * (vSkyUp + vSkyDown) + 0.25 * abs(n.y) * (vSkyUp - vSkyDown)
                             : mix(vSkyDown, vSkyUp, 0.5 + 0.5 * n.y);
    vec3 color = albedo * (sky + vSun * direct / PI) + emitted;
    outColor = vec4(encode(min(color, vec3(200.0))), 1.0);
}
