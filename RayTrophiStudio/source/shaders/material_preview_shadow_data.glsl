#ifndef RT_PREVIEW_SHADOW_DATA
#define RT_PREVIEW_SHADOW_DATA
struct PreviewShadowRecord {
    mat4 viewProj[6];
    vec4 atlasRect[6];
    uvec4 meta;
    vec4 params;
};
layout(set=0,binding=7,std430) readonly buffer PreviewShadowBuffer {
    PreviewShadowRecord shadowRecords[33];
    uvec4 deepMeta; // atlas side, depth layers, enabled, reserved
    float deepData[];
};
layout(set=0,binding=8) uniform sampler2DShadow previewShadowAtlas;

float rtDeepTexel(ivec2 p,float depth){
    uint base=(uint(p.y)*deepMeta.x+uint(p.x))*(deepMeta.y+2u);
    float first=deepData[base],last=deepData[base+1u];
    if(last<=first || depth<=first)return 1.0;
    float u=clamp((depth-first)/(last-first),0.0,1.0)*float(deepMeta.y);
    uint hi=min(uint(floor(u)),deepMeta.y-1u);
    float a=hi==0u?0.0:deepData[base+1u+hi];
    float b=deepData[base+2u+hi];
    return exp(-mix(a,b,clamp(u-float(hi),0.0,1.0)));
}
float rtDeepShadow(vec4 rect,vec2 uv,float depth){
#ifdef RT_PREVIEW_HAS_RAYFUSION_GI_SPEC
    if(!RT_SPEC_RAYFUSION_GI)return 1.0;
#endif
    if(deepMeta.z==0u)return 1.0;
    vec2 p=(rect.xy+uv*rect.zw)*float(deepMeta.x)-0.5;
    ivec2 lo=ivec2(rect.xy*float(deepMeta.x)+0.5);
    ivec2 hi=lo+ivec2(rect.zw*float(deepMeta.x)+0.5)-1;
    ivec2 a=ivec2(floor(p));vec2 f=fract(p);
    return mix(mix(rtDeepTexel(clamp(a,lo,hi),depth),rtDeepTexel(clamp(a+ivec2(1,0),lo,hi),depth),f.x),
               mix(rtDeepTexel(clamp(a+ivec2(0,1),lo,hi),depth),rtDeepTexel(clamp(a+ivec2(1),lo,hi),depth),f.x),f.y);
}

// Ortho X spans 2 radii and the original Z span is 4 radii.
// Recover the ratio from the matrix so older, local-only atlases still work.
float sunDepthScale(mat4 m) {
    vec3 x = vec3(m[0].x, m[1].x, m[2].x);
    vec3 z = vec3(m[0].z, m[1].z, m[2].z);
    return min(1.0, 4.0 * length(z) / max(length(x), 1e-10));
}

#ifdef RT_PREVIEW_SCREEN_SHADOW
// Pair adjacent comparison weights into one linear hardware lookup. Fractional
// offsets keep the kernel centred as the receiver crosses atlas texel centres.
void sunFilterAxis(float f, bool wide, out vec3 offsets, out vec3 weights) {
    if (wide) {
        // Separable [1 3 4 3 1], interpolated between neighbouring texels.
        weights = vec3(4.0 - 3.0*f, 7.0, 1.0 + 3.0*f);
        offsets = vec3(-2.0, 0.0, 2.0) + vec3(3.0 - 2.0*f, 3.0 + f, f) / weights;
        weights *= 1.0 / 12.0;
    } else {
        // Separable [1 2 1] with four comparisons per receiver.
        weights = vec3(3.0 - 2.0*f, 1.0 + 2.0*f, 0.0);
        offsets = vec3(-1.0 + (2.0 - f) / weights.x, 1.0 + f / weights.y, 0.0);
        weights *= 0.25;
    }
}

float sunCascadePcf(vec4 rect, vec2 uv, float refDepth, float texel, bool wide) {
    vec2 p = (rect.xy + uv * rect.zw) / texel - 0.5;
    vec2 base = floor(p) + 0.5;
    vec2 lo = rect.xy + 0.5 * texel;
    vec2 hi = rect.xy + rect.zw - 0.5 * texel;
    vec3 x, y, wx, wy;
    sunFilterAxis(fract(p.x), wide, x, wx);
    sunFilterAxis(fract(p.y), wide, y, wy);
    int taps = wide ? 3 : 2;
    float lit = 0.0;
    for (int j = 0; j < taps; ++j) {
        for (int i = 0; i < taps; ++i) {
            vec2 q = clamp((base + vec2(x[i], y[j])) * texel, lo, hi);
            lit += wx[i] * wy[j] * textureLod(previewShadowAtlas, vec3(q, refDepth), 0.0);
        }
    }
    return lit;
}

float sunCascadeVisibility(uint index, uint count, vec3 biased, vec3 n, float ndl,
                           float bias, float texel, bool wide) {
    // Receiver slope (2026-12-15). A low sun (~11 deg, RoadValley evening)
    // made flat ground shadow itself in regular bands: across one cascade
    // texel the ground's light-space depth changes by texel / tan(elevation)
    // (10-25 cm), far above the fixed ~6 cm depth bias. Both the normal
    // offset and the extra depth bias below are in units of the cascade's
    // own world texel, so the near cascade keeps its contact shadows.
    float sinT = sqrt(max(1.0 - ndl * ndl, 0.0));
    float tanT = min(sinT / max(ndl, 0.05), 4.0);
    float kernel = wide ? 1.5 : 1.0;
    float remaining = 1.0;
    float lit = 0.0;
    if (count == 0u) return 1.0;
    uint outer = count - 1u;
    mat4 farView = shadowRecords[index].viewProj[outer];
    float scale = sunDepthScale(farView);
    // Every tile extruded toward the sun (2026-12-15) carries its own distant
    // casters; the far-tile query below is only for a nearer tile that was
    // NOT extruded (older host builds).
    bool nearExtruded = outer == 0u ||
        sunDepthScale(shadowRecords[index].viewProj[0]) < 0.999;
    float distant = 1.0;
    if (!nearExtruded && scale < 0.999 && outer > 0u) {
        // Near tiles retain their original precision. Query the far tile
        // only up to its old light-side plane, excluding local blockers.
        vec3 farNdc = (farView * vec4(biased, 1.0)).xyz;
        vec2 farUv = farNdc.xy * 0.5 + 0.5;
        float cutoff = 1.0 - scale;
        vec2 border = min(farUv, 1.0 - farUv);
        float margin = min(border.x, border.y);
        if (margin > 0.0 && farNdc.z > cutoff) {
            vec4 tile = shadowRecords[index].atlasRect[outer];
            distant = mix(1.0, sunCascadePcf(tile, farUv, cutoff, texel, false),
                          smoothstep(0.0, 0.06, margin));
        }
    }
    for (uint k = 0u; k < count; ++k) {
        // Directional shadow projections are orthographic (w = 1).
        mat4 m = shadowRecords[index].viewProj[k];
        vec4 rect = shadowRecords[index].atlasRect[k];
        float perMetreX = length(vec3(m[0].x, m[1].x, m[2].x));
        float perMetreZ = length(vec3(m[0].z, m[1].z, m[2].z));
        // World size of one texel of this tile: the tile spans 2 / perMetreX
        // metres over rect.z / texel texels.
        float texelWorld = 2.0 * texel / max(perMetreX * rect.z, 1e-10);
        vec3 receiver = biased + n * (texelWorld * kernel * sinT);
        vec3 ndc = (m * vec4(receiver, 1.0)).xyz;
        float slopeBias = texelWorld * kernel * 0.5 * tanT * perMetreZ;
        vec2 uv = ndc.xy * 0.5 + 0.5;
        vec2 margin = min(uv, 1.0 - uv);
        // Depth bias and the depth fade are per tile: an extruded tile keeps
        // the same world-space bias as an unextruded one.
        float zScale = sunDepthScale(m);
        float edge = min(min(margin.x, margin.y), min(ndc.z, 1.0 - ndc.z) / zScale);
        if (edge <= 0.0) continue;
        // Hand off across the outer 6% of the tile, including depth limits.
        // Outside the last cascade fade to the existing unshadowed fallback.
        float weight = smoothstep(0.0, 0.06, edge);
        float visibility = sunCascadePcf(rect, uv, ndc.z - bias * zScale - slopeBias, texel, wide);
        if (k != outer) visibility = min(visibility, distant);
        lit += remaining * weight * visibility * rtDeepShadow(rect, uv, ndc.z);
        if (weight >= 1.0) return lit;
        remaining *= 1.0 - weight;
    }
    return lit + remaining;
}
#endif

float rtPreviewShadow(uint index,vec3 p,vec3 n,vec3 l,vec3 lightPosition,uint quality){
    if((sceneFlags&1u)==0u || index>32u)return 1.0;
    float screenVisibility=1.0;
    bool screenShadow=false;
#ifdef RT_PREVIEW_SCREEN_SHADOW
#ifdef RT_PREVIEW_HAS_RAYFUSION_GI_SPEC
    if(RT_SPEC_RAYFUSION_GI){
        screenShadow=rtScreenShadow(index,screenVisibility);
        if(screenShadow && deepMeta.z==0u)return screenVisibility;
    }
#else
    screenShadow=rtScreenShadow(index,screenVisibility);
    if(screenShadow && deepMeta.z==0u)return screenVisibility;
#endif
#endif
    uvec4 meta=shadowRecords[index].meta;
    if(meta.x==0u)return screenShadow?screenVisibility:1.0;
    uint face=0u,count=min(meta.z,6u),type=meta.y;
    if(type==0u){
        vec3 d=p-lightPosition,a=abs(d);
        face=a.x>=a.y&&a.x>=a.z?(d.x>=0?0u:1u):(a.y>=a.z?(d.y>=0?2u:3u):(d.z>=0?4u:5u));
    }
    vec3 biased=p+n*shadowRecords[index].params.y;
#ifdef RT_PREVIEW_SCREEN_SHADOW
    if (type == 1u && !screenShadow) {
        vec4 sunParams = shadowRecords[index].params;
        float sunBias = sunParams.x * max(0.25, 1.0 - max(dot(n, l), 0.0));
        return sunCascadeVisibility(index, count, biased, n, max(dot(n, l), 0.0), sunBias,
                                    sunParams.z, quality >= 3u);
    }
#endif
    float clipW=0.0;float ndcZ=0.0;vec2 uv=vec2(0);bool found=false;
    for(uint k=0u;k<6u;++k){
        uint f=type==1u?k:face;
        if(f>=count)break;
        vec4 clip=shadowRecords[index].viewProj[f]*vec4(biased,1);
        if(clip.w>0){
            vec3 ndc=clip.xyz/clip.w;vec2 candUv=ndc.xy*.5+.5;
            if(ndc.z>0&&ndc.z<1&&all(greaterThanEqual(candUv,vec2(0)))&&all(lessThanEqual(candUv,vec2(1)))){
                face=f;uv=candUv;ndcZ=ndc.z;clipW=clip.w;found=true;break;
            }
        }
        if(type!=1u)break;
    }
    if(!found)return screenShadow?screenVisibility:1.0;
    vec4 rect=shadowRecords[index].atlasRect[face];vec2 atlasUV=rect.xy+uv*rect.zw;
    if(screenShadow){
        float depth=type==1u?ndcZ:clipW;
        return screenVisibility*rtDeepShadow(rect,uv,depth);
    }
    vec4 params=shadowRecords[index].params;
    float bias=params.x*max(.25,1.0-max(dot(n,l),0.0));
    if (type == 1u) bias *= sunDepthScale(shadowRecords[index].viewProj[face]);
    float refDepth=ndcZ-bias;
    float texel=params.z;
    float spread=max(params.w,1.0);
    vec2 lo=rect.xy+texel*.5,hi=rect.xy+rect.zw-texel*.5;
    float lit=0.0;
    if(quality<=1u && spread<=1.05){
        lit=textureLod(previewShadowAtlas,vec3(clamp(atlasUV,lo,hi),refDepth),0.0);
    }else if(quality<=2u){
        vec2 o=vec2(texel*spread*0.75);
        lit=0.25*(
            textureLod(previewShadowAtlas,vec3(clamp(atlasUV+vec2(-o.x,-o.y),lo,hi),refDepth),0.0)+
            textureLod(previewShadowAtlas,vec3(clamp(atlasUV+vec2( o.x,-o.y),lo,hi),refDepth),0.0)+
            textureLod(previewShadowAtlas,vec3(clamp(atlasUV+vec2(-o.x, o.y),lo,hi),refDepth),0.0)+
            textureLod(previewShadowAtlas,vec3(clamp(atlasUV+vec2( o.x, o.y),lo,hi),refDepth),0.0));
    }else{
        for(int y=-1;y<=1;++y)for(int x=-1;x<=1;++x){
            vec2 q=clamp(atlasUV+vec2(x,y)*texel*spread,lo,hi);
            lit+=textureLod(previewShadowAtlas,vec3(q,refDepth),0.0);
        }
        lit*=1.0/9.0;
    }
    // Apply transmittance to this light's radiance, never to ambient/emission.
    float depth=type==1u?ndcZ:clipW;
    return lit*rtDeepShadow(rect,uv,depth);
}
#endif
