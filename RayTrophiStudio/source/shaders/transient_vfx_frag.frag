#version 450
#extension GL_GOOGLE_include_directive : require
#include "include/transient_vfx.glsl"
layout(location=0) in vec2 screenUV;
layout(location=0) out vec4 outColor;
#ifdef VFX_ATLAS
layout(set=0,binding=3) uniform sampler2DArray frames;
#else
layout(set=0,binding=1) uniform sampler3D volume;
#endif
#ifndef VFX_NO_DEPTH
layout(set=0,binding=2) uniform sampler2D sceneDepth;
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
        vec2 q = p.xy + .036 * z * vec2(sin(wave), cos(1.37 * wave));
        float r = length(q);
        float angle = atan(q.y, q.x + 1e-6) + seed;
        float petals = pow(max(0.0, cos(5.0 * angle + .7 * wave)), 3.0);
        float ripple = .82 + .18 * sin(3.0 * angle - wave);
        float width = (.11 + .16 * sin(3.14 * z) + .22 * petals) * ripple;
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
#endif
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
#else
    vec3 inv = 1.0 / mix(ray, vec3(1e-7), lessThan(abs(ray),vec3(1e-7)));
    vec3 a = (-radius-offset)*inv, b = (radius-offset)*inv;
    vec3 lo = min(a,b), hi = max(a,b);
    float start = max(0.0,max(lo.x,max(lo.y,lo.z)));
    float end = min(sceneT,min(hi.x,min(hi.y,hi.z)));
    if (end <= start) discard;
    uint steps = clamp(fx.control.z & 255u,6u,48u);
    float stride = (end-start)/float(steps);
    float jitter = fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
    // Upper bits are zero for non-temporal rendering and legacy callers.
    jitter = fract(jitter + float((fx.control.z >> 8u) & 7u)*.618033989);
    vec3 uvw = .5+.5*(offset+ray*(start+stride*jitter))/radius;
    vec3 du = .5*ray*stride/radius;
    uint kind = fx.control.x;
    vec3 tint = kind==STEAM ? vec3(.78,.87,.93) :
                kind==DUST ? vec3(.59,.47,.34) : vec3(.205,.212,.23);
    float extinction = (kind==STEAM ? 2.8 : 6.5)*stride/radius;
    vec4 sum = vec4(0);
    for (uint i=0u;i<steps;++i,uvw+=du) {
        vec4 sampleData = textureLod(volume,uvw,0.0);
        float density = sampleData.r;
        if (density < .004) continue;
        float heat = sampleData.g;
        if (kind==FIRE || kind==BURST) {
            // Mirror the advected noise channel for sub-voxel breakup without a new texture.
            vec3 detailUV = uvw*vec3(3.7,2.1,3.7) - vec3(0,fx.eyeAge.w*.73,0);
            detailUV = .5 + .38*(1.0-2.0*abs(fract(detailUV)*2.0-1.0));
            float eddy = textureLod(volume,detailUV,0.0).a - .5;
            float ridge = (sampleData.a-.5)*.58 + eddy*.95;
            float ash = kind==BURST ? smoothstep(.08,.32,phase()) : 0.0;
            heat = clamp(heat + ridge*min(1.0,heat*4.0) - ash*.17,0.0,1.0);
            density *= smoothstep(.015,.32,density+.42*ridge);
            if (kind==FIRE) density *= smoothstep(.015,.23,heat);
        }
        float alpha = 1.0-exp(-density*extinction);
        vec3 smoke = tint*sampleData.b*(1.0-.38*density)*(1.0-heat);
        float h2 = heat*heat;
        vec3 flame = vec3(4.6*h2+1.12*heat, 3.8*h2*heat+.09*heat,
                          1.95*h2*h2*h2+.018*h2);
        if (kind==BURST) flame *= 1.0+1.7*exp(-phase()*22.0);
        sum += (1.0-sum.a)*alpha*vec4(smoke+flame,1.0);
        if (sum.a>.985) break;
    }
    outColor = sum;
#endif
}
