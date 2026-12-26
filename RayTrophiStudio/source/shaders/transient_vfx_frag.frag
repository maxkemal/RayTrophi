#version 450
#extension GL_GOOGLE_include_directive : require
#include "include/transient_vfx.glsl"
#include "include/vfx_tint.glsl"
layout(location=0) in vec2 screenUV;
layout(location=0) out vec4 outColor;

// Both paths use the same soot albedo. Cool sky fill is strongest on
// illuminated wisps, leaving the occluded core dark even at high soot.
vec3 sootScattering(float soot, float light) {
    vec3 albedo = mix(vec3(.205,.212,.23), vec3(.052,.049,.048), soot);
    return albedo * light + vec3(.046,.058,.074) * soot * light * light;
}

vec3 flameEmission(float heat, bool fire, float height) {
    float h2 = heat * heat;
    vec3 radiance = vec3(4.6*h2 + 1.12*heat, 3.8*h2*heat + .09*heat,
                         1.95*h2*h2*h2 + .018*h2);
    if (fire) {
        float tip = smoothstep(.19,.79,height);
        radiance *= mix(vec3(.98,.74,.31), vec3(.84,.39,.085), tip);
        radiance += vec3(.70,.095,.003)*heat*(1.0-heat);
    }
    return radiance;
}
#ifdef VFX_ATLAS
layout(set=0,binding=3) uniform sampler2DArray frames;
#else
layout(set=0,binding=1) uniform sampler3D volume;
#endif
#ifndef VFX_NO_DEPTH
layout(set=0,binding=2) uniform sampler2D sceneDepth;
#endif
#ifdef VFX_CACHE
#include "include/vfx_cache.glsl"
#include "include/vfx_volume_cache.glsl"
#include "include/vfx_water.glsl"
#endif

vec3 unproject(float depth) {
    vec4 h = fx.inverseViewProjection * vec4(screenUV * 2.0 - 1.0, depth, 1.0);
    return h.xyz / (abs(h.w) < 1e-7 ? 1e-7 : h.w);
}

// Integrate a short, lobed plume in socket space. No extra atlas layers or
// history samples: the constrained and desktop renderers share the shape.
vec4 flashVolume(vec3 offset, vec3 ray, float radius, float sceneT) {
    vec3 axis = fx.windLife.xyz;
    float closest = -dot(offset, ray);
    vec3 base = (offset + closest * ray) / radius;
    float span2 = 1.0 - dot(base, base);
    if (span2 <= 0.0) discard;
    float span = sqrt(span2);
    float nearT = max(-span, -closest / radius);
    float farT = min(span, (sceneT - closest) / radius);
    if (nearT >= farT) discard;

    vec3 ref = abs(axis.y) < .97 ? vec3(0,1,0) : vec3(1,0,0);
    vec3 side = normalize(cross(ref, axis));
    mat3 local = transpose(mat3(side, cross(axis, side), axis));
    float age = clamp(phase(), 0.0, 1.0);
    float seed = float(fx.control.y & 1023u) * .173;
    float extent = (.72 + .19 * sin(seed)) * (1.0 - .46 * age * age);
    float fade = (1.0 - smoothstep(.13, 1.0, age));
    int n = int(clamp(fx.control.z & 255u, 10u, 24u));
    float stepT = (farT - nearT) / float(n);
    vec3 dp = local * ray * stepT;
    vec3 p = local * (base + ray * (nearT + .5 * stepT));
    vec4 sum = vec4(0);
    for (int j = 0; j < n; ++j, p += dp) {
        float z = p.z / extent;
        if (z < -.08 || z > 1.0) continue;
        float wave = 17.0 * z - 8.0 * age + seed;
        vec2 bend = vec2(sin(wave), cos(1.37 * wave));
        vec2 q = p.xy + z * (.033 + .065 * z) * bend;
        q.y -= .065 * z * (z + age);
        float r = length(q * vec2(1.10, .93));
        float ripple = .91 + .09 * sin(wave + 13.0 * q.x - 7.0 * q.y);
        float width = (.12 + .22 * sin(3.14 * z)) * (1.0 - .55 * z) * ripple;
        float edge = smoothstep(-.08, .04, z) * (1.0 - smoothstep(.42, 1.0, z));
        float shell = (1.0 - smoothstep(.22 * width, width, r)) * edge;
        float core = exp2(-94.0 * r*r - 9.0 * z*z) * smoothstep(-.08, .01, z);
        float hot = clamp(core + .38 * shell, 0.0, 1.0);
        vec3 emission = mix(vec3(3.8,.42,.025), vec3(8.2,6.6,3.9), hot * hot);
        float alpha = 1.0 - exp(-stepT * fade * (shell * 3.8 + core * 11.0));
        sum += (1.0 - sum.a) * vec4(emission, 1.0) * alpha;
    }
    return sum;
}

// Five soft, overlapping parcels in world space. Integrate approximate optical
// thickness along the view ray, with a depth fade across each parcel.
vec4 breathVolume(vec3 offset, vec3 ray, float radius, float sceneT) {
    float age = phase();
    float fade = smoothstep(.035, .23, age) * (1.0 - smoothstep(.29, 1.0, age));
    float eye = length(fx.eyeAge.xyz - fx.centerRadius.xyz);
    fade *= smoothstep(.055, .16, eye);
    float closest = max(0.0, -dot(ray, offset));
    vec3 miss = offset + closest * ray;
    if (fade <= 0.0 || dot(miss, miss) > 1.3 * radius * radius) discard;
    vec3 axis = fx.windLife.xyz;
    axis *= inversesqrt(max(dot(axis, axis), .0001));
    float seed = float(fx.control.y & 255u) * .137;
    float sum = 0.0;
    for (int i = 0; i < 5; ++i) {
        float n = float(i);
        float angle = seed + n * 2.4 + age * (1.4 + .27 * n);
        vec3 curl = vec3(cos(angle), sin(angle * 1.3), sin(angle));
        vec3 c = axis * (.15 * (n - 2.0)) + curl * (.06 + .105 * age);
        vec3 rel = offset - c * radius;
        float t = -dot(ray, rel);
        float width = radius * (.35 + .045 * n);
        vec3 d = (rel + t * ray) / width;
        float edge = max(0.0, 1.0 - dot(d, d));
        sum += edge * edge * smoothstep(0.0, width, t)
             * smoothstep(-width, width, sceneT - t);
    }
    float alpha = min(.17, sum * .064) * fade;
    return vec4(vec3(.72, .79, .86) * alpha, alpha);
}

#include "include/vfx_portal.glsl"
#include "include/vfx_plasma.glsl"
void main() {
    if (!alive()) discard;
    vec3 origin = unproject(0.0);
    vec3 ray = normalize(unproject(.5) - origin);
    float radius = fx.centerRadius.w;
    vec3 offset = origin - fx.centerRadius.xyz;
    float sceneT = 1e8;
#ifndef VFX_NO_DEPTH
    // The active FSR render region can be smaller than the backing image.
    float z = texelFetch(sceneDepth,ivec2(gl_FragCoord.xy),0).r;
    if (z < 1.0) sceneT = dot(unproject(z)-origin,ray);
    // First-person props are drawn at reduced depth. Undo that compression
    // only in the near-camera band for breath, leaving scene depth intact.
    uint packedScale = fx.control.z >> 16u;
    if ((fx.control.x == 6u || fx.control.x == 7u) && packedScale != 0u && z < 1.0) {
        float scale = float(packedScale) / 65535.0;
        float nearT = dot(origin - fx.eyeAge.xyz, ray);
        float d = nearT + sceneT;
        float limit = min(.10, 1.4 * scale);
        if (d > 0.0 && d < limit) {
            sceneT = mix(d / scale, d, smoothstep(.8 * limit, limit, d)) - nearT;
        }
    }
#endif
    if (fx.control.x == 16u) {
        outColor = plasmaMaterial(offset/radius, ray, sceneT/radius);
        outColor.rgb = energyColor(outColor.rgb);
        return;
    }
    if (fx.control.x == 15u) {
        outColor = portalMaterial(offset/radius,ray,sceneT/radius);
        outColor.rgb = energyColor(outColor.rgb);
        return;
    }
    if (fx.control.x == 6u) {
        outColor = breathVolume(offset, ray, radius, sceneT);
        return;
    }
    if (fx.control.x == 5u) {
        outColor = flashVolume(offset, ray, radius, sceneT);
        return;
    }
#ifdef VFX_ATLAS
    vec3 toEye = fx.eyeAge.xyz - fx.centerRadius.xyz;
    if (dot(toEye,toEye)<1e-8) discard;
    vec3 normal = normalize(toEye);
    vec3 up = abs(normal.y)>.999 ? vec3(0,0,1) : vec3(0,1,0);
    vec3 right = normalize(cross(up,normal));
    float denom = dot(ray,normal);
    if (abs(denom)<1e-5) discard;
    float t = -dot(offset,normal)/denom;
    if (t <= 0.0 || t >= sceneT) discard;
    vec3 p = offset + ray*t;
    p -= clamp(fx.windLife.xyz*min(fx.eyeAge.w,1.4),vec3(-radius*.45),vec3(radius*.45));
    vec2 uv = .5 + .5*vec2(dot(p,right),-dot(p,cross(normal,right)))/radius;
    if ((fx.control.y&1u)!=0u) uv.x=1.0-uv.x;
    if (any(lessThan(uv,vec2(0))) || any(greaterThan(uv,vec2(1)))) discard;
    float last = max(1.0,min(float(textureSize(frames,0).z),float(fx.control.w)))-1.0;
    float frame = float(fx.control.x*fx.control.w)+phase()*last;
    vec4 a = textureLod(frames,vec3(uv,floor(frame)),0.0);
    vec4 b = textureLod(frames,vec3(uv,ceil(frame)),0.0);
    // Texture array is premultiplied. Interpolate in linear space.
    outColor = mix(a,b,fract(frame))*smoothstep(0.0,.16*radius,sceneT-t)
               * (1.0-smoothstep(.85,1.0,phase()));
    if (fx.control.x == SMOKE) {
        outColor.rgb *= 1.0-.76*float((fx.control.z >> 16u)&255u)/255.0;
    }
#else
#ifdef VFX_CACHE
    if (fx.control.x == 10u) {
        outColor = cachedWater(offset, ray, radius, sceneT);
        return;
    }
    if (fx.control.x == 8u) {
        outColor = heatRefraction(offset,ray,radius,sceneT);
        return;
    }
    bool library = (fx.control.z & 8192u) != 0u;
    float cacheWeight = (library || fx.control.x == BURST) ? float(fx.control.w >> 24u)/255.0 : 0.0;
    vec4 baked = vec4(0);
    if (cacheWeight > 0.0) {
        baked = library ? cachedVolume(offset,ray,radius,sceneT)
                        : cachedBurst(offset,ray,radius,sceneT);
        if (cacheWeight >= 1.0) {
            outColor = baked;
            return;
        }
    }
#endif
    vec3 inv = 1.0 / mix(ray, vec3(1e-7), lessThan(abs(ray),vec3(1e-7)));
    vec3 a = (-radius-offset)*inv, b = (radius-offset)*inv;
    vec3 lo = min(a,b), hi = max(a,b);
    float start = max(0.0,max(lo.x,max(lo.y,lo.z)));
    float end = min(sceneT,min(hi.x,min(hi.y,hi.z)));
    if (end <= start) discard;
    uint steps = clamp(fx.control.z & 255u,6u,48u);
    // Bound sample spacing on short grazing chords. Keep the full budget
    // through the core, and leave low quality and non-plume effects alone.
    if ((fx.control.x == FIRE || fx.control.x == SMOKE) && steps >= 24u) {
        float chord = (end-start) / (2.0*radius);
        steps = uint(ceil(float(steps)*clamp(chord, .5, 1.0)));
    }
    float stride = (end-start)/float(steps);
    float jitter = fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
    // Upper bits are zero for non-temporal rendering and legacy callers.
    jitter = fract(jitter + float((fx.control.z >> 8u) & 7u)*.618033989);
    vec3 uvw = .5+.5*(offset+ray*(start+stride*jitter))/radius;
    vec3 du = .5*ray*stride/radius;
    uint kind = fx.control.x;
    float soot = kind == SMOKE ? float((fx.control.z>>16u)&255u)/255.0 : 0.0;
    vec3 tint = kind==STEAM ? vec3(.78,.87,.93) :
                kind==DUST ? vec3(.59,.47,.34) : vec3(.205,.212,.23);
    float extinction = (kind==STEAM ? 2.8 : 6.5)*stride/radius;
    extinction *= 1.0+.65*soot;
    if (kind == 7u) {
        float eye = length(fx.eyeAge.xyz - fx.centerRadius.xyz);
        float fade = smoothstep(.035, .21, phase()) * (1.0-smoothstep(.31,.98,phase()));
        fade *= smoothstep(.065, .17, eye);
        if (fade <= 0.0) discard;
        tint = vec3(.75,.82,.88);
        extinction = .57 * fade * stride / radius;
    }
    vec3 keyDir = vec3(0,.8,.6);
#ifdef VFX_CACHE
    if (cacheWeight > 0.0) {
        vec3 rawKey = unpackUnorm4x8(fx.control.w).xyz*2.0-1.0;
        float rawLen = length(rawKey);
        if (rawLen > 0.05) {
            keyDir = mix(keyDir, rawKey / rawLen, smoothstep(0.0,.22,cacheWeight));
        }
    }
#endif
    vec4 sum = vec4(0);
    for (uint i=0u;i<steps;++i,uvw+=du) {
        vec4 sampleData = textureLod(volume,uvw,0.0);
        float density = sampleData.r;
        if (density < .004) continue;
        float heat = sampleData.g;
        float scatter = 0.0;
        if (kind==FIRE || kind==BURST) {
            // Mirror the advected noise channel for sub-voxel breakup without a new texture.
            vec3 detailUV = uvw*vec3(3.7,2.1,3.7) - vec3(0,fx.eyeAge.w*.73,0);
            detailUV = .5 + .38*(1.0-2.0*abs(fract(detailUV)*2.0-1.0));
            float eddy = textureLod(volume,detailUV,0.0).a - .5;
            float ridge = (sampleData.a-.5)*.58 + eddy*.95;
            float ash = kind==BURST ? smoothstep(.08,.32,phase()) : 0.0;
            heat = clamp(heat + ridge*min(1.0,heat*4.0) - ash*.17,0.0,1.0);
            density *= smoothstep(.015,.32,density+.42*ridge);
            // Sample inward and down toward the hotter part of this same field.
            // The green channel holds local heat, red bounds it to occupied cells.
            vec3 core = kind==FIRE ? vec3(.5,.14,.5) : vec3(.5,.47,.5);
            vec2 nearHeat = textureLod(volume, mix(uvw,core,.28), 0.0).rg;
            vec2 farHeat = textureLod(volume, mix(uvw,core,.56), 0.0).rg;
            scatter = dot(vec2(nearHeat.r*nearHeat.g, farHeat.r*farHeat.g),
                          vec2(.74,.46)) * (1.0-heat) * (1.0-.45*density);
            if (kind==FIRE) {
                density *= .19 + .81*smoothstep(.045,.35,heat+scatter*.64);
                scatter *= .69;
            }
        } else if (kind==SMOKE) {
            vec3 detailUV = uvw*vec3(2.9,2.3,2.9) - vec3(0,fx.eyeAge.w*.51,0);
            detailUV = .5 + .37*(1.0-2.0*abs(fract(detailUV)*2.0-1.0));
            float strand = textureLod(volume,detailUV,0.0).a;
            density *= .36 + .85*smoothstep(.19,.76,strand*.65+sampleData.a*.35);
            if (soot > 0.0) {
                vec3 micro = .5+.39*(1.0-2.0*abs(fract(detailUV.zxy*2.4+strand*.29)*2.0-1.0));
                float curl = textureLod(volume,micro,0.0).a;
                density *= mix(1.0,.25+1.45*smoothstep(.29,.67,curl*.67+strand*.33),soot);
            }
        }
        float alpha = 1.0-exp(-density*extinction);
        vec3 smoke = tint*sampleData.b*(1.0-.38*density)*(1.0-heat);
        if (kind == SMOKE || kind == BURST) {
            vec3 towards = uvw + .09375 * keyDir;
            float shadow = textureLod(volume, clamp(towards, 0.0, 1.0), 0.0).r;
            float escape = exp(-4.2 * shadow);
            float light = .19 + .32*sampleData.b + .66*escape*(.72 + .28*dot(keyDir,uvw*2.0-1.0));
            smoke = kind == SMOKE ? sootScattering(soot, light) : tint * light * (1.0 - heat);
        }
        vec3 flame = flameEmission(heat, kind == FIRE, uvw.y);
        if (kind==BURST) flame *= .84+1.32*exp(-phase()*22.0);
        flame += vec3(1.78,.46,.068)*scatter;
        sum += (1.0-sum.a)*alpha*vec4(smoke+flame,1.0);
        if (sum.a>.985) break;
    }
    outColor = sum;
#ifdef VFX_CACHE
    // Preserve premultiplied coverage between two volumes. Only the legacy
    // camera-facing projection needs extra fringe suppression.
    float fringe = abs(sum.a - baked.a);
    float coverage = cacheWeight * (1.0 - cacheWeight) * fringe;
    outColor = mix(sum, baked, cacheWeight) * (library ? 1.0 : 1.0 - 1.6 * coverage);
#endif
#endif
}
