#version 450
#extension GL_GOOGLE_include_directive : require
#include "include/transient_vfx.glsl"
#include "include/vfx_tint.glsl"
layout(location=0) in vec2 uv;
layout(location=1) flat in vec2 detail;
layout(location=2) flat in vec4 keyLight;
layout(location=3) flat in vec4 fillLight;
layout(location=0) out vec4 outColor;
layout(set=0,binding=2) uniform sampler2D sceneDepth;

float portalIrradiance(vec3 toLight, vec3 normal, float range) {
    float d2 = dot(toLight, toLight);
    float attenuation = max(0.0, 1.0 - d2 / (range * range));
    float facing = max(0.0, dot(normal, toLight)) * inversesqrt(d2 + .015);
    return facing * attenuation * attenuation / (.48 + d2);
}

void main() {
    float z = texelFetch(sceneDepth,ivec2(gl_FragCoord.xy),0).r;
    bool localContact = fx.control.x == 13u || fx.control.x == 14u;
    if (localContact || (fx.control.x == 9u && (fx.control.w == 4u || fx.control.w == 5u))) {
        if (z >= 1.0 || detail.y <= 0.0) discard;
        vec2 extent = vec2(fx.windLife.w, float(fx.control.z & 65535u));
        vec2 ndc = gl_FragCoord.xy * (2.0 / extent) - 1.0;
        vec4 h = fx.inverseViewProjection * vec4(ndc, z, 1);
        if (abs(h.w) < 1e-7) discard;
        // Distance in grain radii from the receiver to the sampled caster.
        vec3 d = (vec3(uv, detail.x) - h.xyz / h.w) / detail.y;
        float t = dot(d, keyLight.xyz);
        if (t <= 0.0 || t >= 8.0) discard;
        vec3 offset = d - t * keyLight.xyz;
        float width = min(3.5, 1.0 + sqrt(float(fx.control.z >> 16)));
        float soft = float(fx.control.y >> 16) / 255.0;
        width += 2.0 * soft;
        float coverage = max(0.0, 1.0 - dot(offset, offset) / (width * width));
        float fade = smoothstep(0.0, .65, t) * (1.0 - smoothstep(2.0, 8.0, t));
        float gain = localContact ? fx.windLife.z * keyLight.w / (1.0 + soft) : 1.0;
        outColor = vec4(0, 0, 0, .21 * coverage * coverage * fade * gain);
        return;
    }
    if (detail.x >= 0.0) {
        if (gl_FragCoord.z >= z) discard;
        if (fx.control.x == 11u || fx.control.x == 12u) {
            float r2 = dot(uv, uv);
            if (r2 > 1.0) discard;
            vec3 n = vec3(uv, sqrt(max(0.0, 1.0 - r2)));
            vec3 direct = unpackUnorm4x8(fx.control.z).rgb * keyLight.w *
                          max(0.0, dot(n, keyLight.xyz));
            direct += unpackUnorm4x8(fx.control.w).rgb * fillLight.w *
                      max(0.0, dot(n, fillLight.xyz));
            vec3 color = vec3(.42, .235, .095) * (.32 + .82 * direct);
            float alpha = 1.0 - smoothstep(.89, 1.0, r2);
            outColor = vec4(color * alpha, alpha);
            return;
        }
        if (fx.control.x == 8u || fx.control.x == 9u) {
            bool liquid = fx.control.x == 8u;
            float r2 = dot(uv, uv);
            if (r2 > 1.0) discard;
            vec3 n = vec3(uv.x, -uv.y, sqrt(max(0.0, 1.0-r2)));
            float sun = max(0.0, dot(n, normalize(vec3(-.45,.7,.55))));
            float rim = pow(1.0 - n.z, 2.0);
            vec3 color = liquid ? mix(vec3(.032,.19,.29), vec3(.55,.87,.98), rim)
                                : vec3(.42,.235,.095);
            color *= .32 + .82 * sun;
            if (liquid) color += vec3(1.35) * pow(sun, 28.0) + .2 * detail.y;
            float alpha = (liquid ? .55 + .35 * rim : 1.0) * (1.0-smoothstep(.89,1.0,r2));
            outColor = vec4(color * alpha, alpha);
            return;
        }
        if ((fx.control.z & 2048u) != 0u) {
            if (fx.control.x == BURST) {
                float spin = fx.eyeAge.w*24.0 + detail.y*57.0;
                float trail = clamp(.43-uv.y,0.0,1.43);
                float x = uv.x + .16*trail*sin(spin+trail*8.0);
                float edge = abs(x)*(.94+trail)+.68*trail;
                float wake = (1.0-smoothstep(.21,1.0,edge))*smoothstep(-.98,-.37,uv.y)
                           * (1.0-smoothstep(.36,.66,uv.y));
                float chip = abs(x+.22*sin(spin)) + abs(uv.y-.38)*3.2;
                float crust = 1.0-smoothstep(.34,.58,chip);
                vec3 glow = vec3(3.3,.48,.017)*wake + vec3(3.8,1.65,.24)
                          * (1.0-smoothstep(.29,.84,chip));
                outColor = vec4(mix(glow,vec3(.23,.042,.007),crust),crust)*detail.x;
                return;
            }
            float r2 = dot(uv,uv);
            float core = exp(-15.0*r2);
            float halo = exp(-4.5*r2);
            vec3 glow = vec3(1.45,.095,.007)*halo + vec3(4.5,1.4,.13)*core;
            outColor = vec4(glow*detail.x*(.45+.55*detail.y),0);
            return;
        }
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
    if (fx.control.x == 16u) {
        vec3 delta = (fx.centerRadius.xyz-world)/fx.centerRadius.w;
        float emission = float(fx.control.z >> 16u)/4096.0;
        float power = gain * emission * portalIrradiance(delta, n, 3.4);
        outColor = vec4(energyColor(vec3(.07,.36,1.0))*power,0);
        return;
    }
    if (fx.control.x == 15u) {
        // Distances are in portal radii. Lift the rim above the floor for grazing light.
        vec3 p = (world - fx.centerRadius.xyz) / fx.centerRadius.w;
        if (dot(p,p) > 2.9*2.9) discard;
        vec2 rim = p.xz * (.56 * inversesqrt(max(dot(p.xz,p.xz), .0001)));
        float ring = portalIrradiance(vec3(rim.x, -.57, rim.y) - p, n, 1.12);
        float core = portalIrradiance(vec3(0, -.39, 0) - p, n, 2.3);
        float vortex = portalIrradiance(vec3(0, .58, 0) - p, n, 1.65);
        float envelope = smoothstep(0.0, .08, t) * (1.0 - smoothstep(.81, 1.0, t));
        float shimmer = .94 + .06 * sin(5.0 * sec + float(fx.control.y & 255u) * .27);
        float power = .28 * ring + .52 * core * smoothstep(.07, .26, t)
                    + .24 * vortex * smoothstep(.16, .36, t);
        vec3 blue = vec3(.064, .19, 1.0);
        outColor = vec4(energyColor(blue) * (power * gain * fx.windLife.x * envelope * shimmer), 0);
        return;
    }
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
