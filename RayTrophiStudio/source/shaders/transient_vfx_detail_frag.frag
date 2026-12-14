#version 450
#extension GL_GOOGLE_include_directive : require
#include "include/transient_vfx.glsl"
layout(location=0) in vec2 uv;
layout(location=1) flat in vec2 detail;
layout(location=0) out vec4 outColor;
layout(set=0,binding=2) uniform sampler2D sceneDepth;

void main() {
    float z = texelFetch(sceneDepth,ivec2(gl_FragCoord.xy),0).r;
    if (detail.x >= 0.0) {
        if (gl_FragCoord.z >= z) discard;
        bool chip = fx.control.x == DUST;
        float d = chip ? abs(uv.x)+.64*abs(uv.y) : length(uv);
        float a = detail.x*(1.0-smoothstep(chip ? .72 : .12,1.0,d));
        vec3 color = chip ? vec3(.20,.14,.085)*(.6+detail.y) :
                     mix(vec3(2.6,.18,.018),vec3(5.2,2.1,.38),detail.y*(1.0-.5*d));
        outColor = vec4(color*a,chip ? a : 0.0);
        return;
    }
    // Reconstruct the visible receiver in the active render region, including FSR.
    vec4 h = fx.inverseViewProjection*vec4(uv*2.0-1.0,z,1);
    vec3 world = h.xyz/(abs(h.w)<1e-7 ? 1e-7 : h.w);
    vec3 n = cross(dFdx(world),dFdy(world));
    if (z >= 1.0 || dot(n,n)<1e-16) discard;
    n = normalize(n);
    if (dot(n,fx.eyeAge.xyz-world)<0.0) n = -n;
    float t = phase();
    float sec = fx.eyeAge.w;
    bool burst = fx.control.x == BURST;
    float flicker = .85+.09*sin(17.0*sec+float(fx.control.y%97u))+.06*sin(31.0*sec);
    float gain = float(fx.control.w)/1024.0;
    float pulse = burst ? 3.4*exp(-8.5*t) : flicker*smoothstep(0.0,.08,t);
    pulse *= 1.0-smoothstep(burst ? .38 : .68,1.0,t);
    vec3 delta = (fx.centerRadius.xyz-world)/fx.centerRadius.w;
    delta.y -= burst ? .12 : .43;
    float d2 = dot(delta,delta);
    float fade = max(0.0,1.0-d2/5.76);
    float lambert = max(0.0,dot(n,delta)*inversesqrt(d2+.012));
    vec3 tint = mix(vec3(1.0,.24,.04),vec3(1,.69,.33),burst ? exp(-14.0*t) : .08);
    outColor = vec4(tint*gain*pulse*lambert*fade*fade/(.62+d2),0);
}
