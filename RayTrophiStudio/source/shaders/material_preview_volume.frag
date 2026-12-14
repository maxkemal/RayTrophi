#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// Realtime participating-media pass. It deliberately consumes the same raw
// 688-byte VkVolumeInstance table as Vulkan RT (binding 20): simulation, VDB,
// scripting and both renderers therefore have one volume-data authority.

layout(location = 0) in vec2 vNdc;
layout(location = 0) out vec4 outColor;

#include "post_chain.glsl"
#include "material_preview_ray.glsl"
#include "volume_material_response.glsl"

layout(set = 0, binding = 2) uniform sampler2D envMaps[2];
layout(set = 0, binding = 9) uniform sampler2D worldEnvironment;
layout(set = 0, binding = 13) uniform sampler2D worldIrradiance;
layout(set = 0, binding = 18) uniform sampler2D previewOpaqueDepth;

struct LightData {
    vec4 position;
    vec4 color;
    vec4 params;
    vec4 direction;
    vec4 area_u;
    vec4 area_v;
};
layout(set = 0, binding = 5, std430) readonly buffer PreviewLightBuffer {
    LightData sceneLights[];
};
layout(set = 0, binding = 6, std430) readonly buffer PreviewSceneGlobalsBuffer {
    uint sceneLightCount;
    uint sceneFlags;
    uint shadowedLightCount;
    uint worldMode;
    vec4 worldColor;
    vec4 worldParams;
    vec4 worldSun;
    vec4 atmosphereA;
    vec4 atmosphereB;
    vec4 postA;
    vec4 postB;
    vec4 postC;
    // Tail (BodyCapsuleShadows.h): capsule block, then the light influence
    // block. Read the influence ONLY when sceneFlags bit9 (512) is set: an older
    // exe sizes the buffer without it.
    uvec4 bodyCapsuleMetaTail;
    vec4 bodyCapsulesTail[128];
    uvec4 lightRelevanceWords;
    vec4 lightInfluence[96];   // 3 per light: sphere, boxMin, boxMax
};

#include "material_preview_shadow_data.glsl"

layout(set = 0, binding = 20, std430) readonly buffer PreviewVolumeRawBuffer {
    uint volumeWords[];
};

layout(push_constant) uniform MaterialPreviewPushConstants {
    mat4 viewProj;

    // cameraPos.w: lightweight Solid/Matcap workbench shading
    vec4 cameraPos;
    // lightDir0.w: opaque depth snapshot is valid
    vec4 lightDir0;
    vec4 lightDir1;

    // x=material count, y=quality, z=lighting preset, w=volume count
    uvec4 materialMeta;
} pc;

const float PI = 3.14159265358979323846;
const float INV_4PI = 0.07957747154594767;
const uint MAX_VOLUMES = 16u;
#include "material_preview_volume_fields.glsl"

float phaseHG(float c,float g){
    float g2=g*g, den=1.0+g2-2.0*g*c;
    return INV_4PI*(1.0-g2)/(den*sqrt(max(den,1e-6)));
}
float phaseDual(float c,uint vi){
    return mix(phaseHG(c,volFloat(vi,108u)),phaseHG(c,volFloat(vi,104u)),
               clamp(volFloat(vi,112u),0.0,1.0));
}

vec3 blackbody(float kelvin){
    float t=clamp(kelvin,1000.0,40000.0)/100.0;
    float r=t<=66.0?1.0:clamp(329.698727446*pow(t-60.0,-0.1332047592)/255.0,0.0,1.0);
    float g=t<=66.0?clamp((99.4708025861*log(t)-161.1195681661)/255.0,0.0,1.0):
                         clamp(288.1221695283*pow(t-60.0,-0.0755148492)/255.0,0.0,1.0);
    float b=t>=66.0?1.0:(t<=19.0?0.0:clamp((138.5177312231*log(t-10.0)-305.0447927307)/255.0,0.0,1.0));
    return vec3(r,g,b);
}
vec3 rampColor(uint vi,float t){
    int count=clamp(volInt(vi,276u),0,8);
    if(count<=0)return vec3(1);
    vec3 prev=vec3(volFloat(vi,320u),volFloat(vi,352u),volFloat(vi,384u));
    float prevP=volFloat(vi,288u);
    if(t<=prevP)return prev;
    for(int i=1;i<8;++i){
        if(i>=count)break;
        uint o=uint(i)*4u;
        float p=volFloat(vi,288u+o);
        vec3 c=vec3(volFloat(vi,320u+o),volFloat(vi,352u+o),volFloat(vi,384u+o));
        if(t<=p)return mix(prev,c,clamp((t-prevP)/max(p-prevP,1e-6),0.0,1.0));
        prevP=p;prev=c;
    }
    return prev;
}

float thermalGammaAt(uint vi){
    float gamma=volFloat(vi,572u);
    return volInt(vi,428u)==4 || gamma<=0.0 ? 1.0 : gamma;
}

// Soot burnout, mirroring volumeSootScale in volume_internal_rt.glsl. The extra
// temperature read exists only on materials that enable it.
float sootScaleAt(uint vi,vec3 p,float density){
    float strength=volFloat(vi,560u);
    if(strength<=0.0 || volInt(vi,256u)<2 || volInt(vi,428u)==4)return 1.0;
    float flags=volFloat(vi,444u);
    uint64_t tempAddress=volAddress(vi,240u);
    bool hasTemp=tempAddress!=0ul;
    float inputDensity=volumeEmissionInputDensity(density,volFloat(vi,72u),flags);
    float temp=hasTemp?sampleRawField(vi,tempAddress,p):inputDensity;
    bool denseHeat=hasTemp && volInt(vi,168u)==4 && volInt(vi,428u)==5;
    if(denseHeat)temp*=3000.0;
    float lo=max(volFloat(vi,488u),0.0);
    float hi=volFloat(vi,268u)>lo+1.0?volFloat(vi,268u):lo+1500.0;
    int units=volumeResolveTemperatureUnits(int(volFloat(vi,664u)),denseHeat);
    VolumeTemperatureSample thermal=volumeMapTemperature(temp,inputDensity,lo,hi,units,hasTemp);
    if(!thermal.valid)return 1.0;
    float heat=volumeSootExtinctionScale(
        clamp(pow(thermal.normalized,thermalGammaAt(vi))*max(volFloat(vi,260u),0.001),0.0,1.0),
        strength,volFloat(vi,564u),volFloat(vi,568u),flags);
    uint64_t flameAddress=volAddress(vi,536u);
    if(flameAddress==0ul || !volumeEmissionIndependent(flags))return heat;
    return min(heat,1.0-strength*clamp(sampleRawField(vi,flameAddress,p),0.0,1.0));
}

vec3 emissionAt(uint vi,vec3 p,float density){
    int mode=volInt(vi,256u);
    if(mode<=0)return vec3(0);
    float maskParameters[4];
    for (int k = 0; k < 4; ++k) {
        maskParameters[k] = volFloat(vi, 672u + uint(k) * 4u);
    }
    float mask = volumeEmissionMaskFactor(density, volumeEmissionSamplingMultiplier(
        volFloat(vi,72u), volFloat(vi,444u)), maskParameters);
    if (mask <= 0.0) {
        return vec3(0.0);
    }
    float response[5];
    for (int k = 0; k < 5; ++k) response[k] = volFloat(vi, 444u + uint(k) * 4u);
    if(mode==1)return volumeEmissionSource(volVec3(vi,136u),1.0,density,1.0,
        volFloat(vi,148u),response,false,volFloat(vi,72u)) * mask;
    uint64_t tempAddress=volAddress(vi,240u);
    uint64_t flameAddress=volAddress(vi,536u);
    bool hasTemp=tempAddress!=0ul;
    float temp=hasTemp?sampleRawField(vi,tempAddress,p):
        volumeEmissionInputDensity(density,volFloat(vi,72u),response[0]);
    bool denseHeat = hasTemp && volInt(vi,168u) == 4 && volInt(vi,428u) == 5;
    if (denseHeat) {
        temp *= 3000.0;
    }
    // An authored temperature/flame field is authoritative: empty/cold cells
    // must not glow through the legacy density fallback.
    float flame=flameAddress!=0ul?clamp(sampleRawField(vi,flameAddress,p),0.0,1.0):0.0;
    if(hasTemp && temp<=0.0 && flame<=0.0)return vec3(0);
    float lo=max(volFloat(vi,488u),0.0);
    float hi=volFloat(vi,268u)>lo+1.0?volFloat(vi,268u):lo+1500.0;
    // ***** A PER-SAMPLE MAGNITUDE TEST CANNOT GUESS UNITS.
    //
    // `temp > 20` is asking "is this Kelvin, or an authored 0..1 field?" - and
    // it gets the answer wrong for exactly the cells that are nearly empty. A
    // live gas cell with solver heat 0.005 becomes 15 after the x3000 scale,
    // fails the test, and falls into the normalised branch, where
    // clamp(15,0,1) saturates to 1.0 and hands back rangeMAX. The faintest gas
    // in the domain was being reported as the hottest.
    //
    // It was survivable while emission carried no radiance: those cells got a
    // blue-white hue at the same magnitude as everything else and the low
    // density kept them dim. Under the T^4 term it inverts the image - they sit
    // at radiance 1.0 while genuinely hot gas at 10000 K gets 0.0625, i.e. the
    // coldest gas renders SIXTEEN TIMES brighter than the fireball. Raising the
    // density cutoff hides it because it skips those cells entirely, which is
    // how it was first noticed.
    //
    // The units are not a property of the sample, they are a property of the
    // VOLUME - and the same flag that applied the x3000 already knows. Ask that
    // instead of guessing per sample.
    int units = volumeResolveTemperatureUnits(int(volFloat(vi, 664u)), denseHeat);
    VolumeTemperatureSample thermal = volumeMapTemperature(temp,
        volumeEmissionInputDensity(density,volFloat(vi,72u),response[0]),
        lo, hi, units, hasTemp);
    if (!thermal.valid) {
        return vec3(0.0);
    }
    float kelvin = thermal.kelvin;
    float u = pow(thermal.normalized, thermalGammaAt(vi));
    float scale=max(volFloat(vi,260u),0.001);
    bool useRamp=volInt(vi,272u)!=0;
    vec3 c=useRamp?rampColor(vi,clamp(u*scale,0.0,1.0)):blackbody(kelvin*scale);
    // ***** BLACKBODY COLOUR IS A CHROMATICITY, NOT A RADIANCE.
    // blackbodyToRGB returns the Tanner Helland approximation,
    // where one channel is pinned at 1.0 at EVERY temperature
    // (red below 6600 K, blue above). Multiplied only by density
    // it made a 1600 K ember emit exactly as much energy as a
    // 5000 K fireball - just redder. Cooling could change the
    // hue and nothing else, so a cloud that had lost 90% of its
    // heat still rendered as a white slab: with the red channel
    // already clipped, every extra step of depth dragged green
    // and blue up to clip too.
    //
    // Planck-integrated radiance goes as T^4 (Stefan-Boltzmann).
    // Normalised against the AUTHORED max so the hottest gas
    // keeps exactly the brightness it has today and only the
    // cooler gas darkens - at rangeMin/rangeMax = 1340/5000 the
    // coldest visible cell is ~190x dimmer than the core.
    //
    // Applied to the blackbody branch only. An authored colour
    // ramp is a statement about the FINAL colour, so scaling it
    // by T^4 would fight the author instead of helping them.
    float radiance=useRamp?1.0:pow(clamp(kelvin/hi,0.0,1.0),4.0);
    vec3 e=volumeEmissionSource(c,radiance,density,u,volFloat(vi,264u),response,true,volFloat(vi,72u))*mask;
    float flameGain=volFloat(vi,668u);
    if(flameGain>0.0 && flame>0.0){
        float flameHot=max(clamp(u*scale,0.0,1.0),flame);
        e+=(useRamp?rampColor(vi,flameHot):blackbody(hi*flameHot))*mask*
            volumeFlameRadiance(flame,flameGain,volFloat(vi,264u),response);
    }
    return e*volumeEmissionLimitScale(dot(e,vec3(0.2126,0.7152,0.0722)),response[0]);
}

#include "preview_light_influence.glsl"
float previewSceneLightInfluence(uint idx, vec3 P) {
    if ((sceneFlags & 512u) == 0u || idx >= 32u) return 1.0;
    return previewLightInfluenceWindow(lightInfluence[3u * idx],
                                       lightInfluence[3u * idx + 1u],
                                       lightInfluence[3u * idx + 2u], P);
}

bool evalLight(uint index,vec3 p,out vec3 l,out vec3 radiance){
    LightData light=sceneLights[index];
    int type=int(light.position.w+0.5);
    radiance=light.color.rgb*light.color.w;
    if(type==1){l=normalize(light.direction.xyz);return true;}
    float influence=previewSceneLightInfluence(index,p);
    if(influence<=0.0)return false;
    radiance*=influence;
    vec3 to=light.position.xyz-p; float d2=dot(to,to);
    if(d2<1e-6)return false;
    l=to*inversesqrt(d2);
    float falloffSoft = light.area_v.w;
    float atten;
    if (falloffSoft <= 1e-4) {
        atten = 1.0 / d2;
    } else {
        float falloffExp = max(2.0 - falloffSoft, 0.0);
        atten = (falloffExp <= 1e-4) ? 1.0 : pow(d2, -0.5 * falloffExp);
    }
    if(type==2){vec3 n=normalize(cross(light.area_u.xyz,light.area_v.xyz));atten*=max(dot(-l,n),0.0)*max(light.params.y*light.params.z,0.0);}
    else if(type==3){float c=dot(-l,normalize(light.direction.xyz));atten*=smoothstep(light.direction.w,light.params.z,c);}
    radiance*=atten; return atten>0.0;
}

vec2 directionUv(vec3 d){d=normalize(d);return vec2(atan(d.z,d.x)/(2.0*PI)+0.5,acos(clamp(d.y,-1.0,1.0))/PI);}
vec3 ambientLight(vec3 d){
    uint preset=pc.materialMeta.z;
    if(preset==3u){
        if(worldMode==0u)return worldColor.rgb*max(worldColor.w,0.0);
        // Match the surface preview: Physical Sky's bake already includes its
        // intensity. worldParams.y is an HDRI/overlay dial, not sky strength.
        float intensity=worldMode==1u?max(worldParams.y,0.0):1.0;
        return textureLod(worldIrradiance,directionUv(d),0.0).rgb*intensity;
    }
    return textureLod(envMaps[preset==2u?1:0],directionUv(d),5.0).rgb*0.35;
}

float selfShadow(uint vi,vec3 p,vec3 l,float maxDistance){
    float nearT,farT;
    if(!rayVolumeInterval(vi,p+l*1e-4,l,nearT,farT))return 1.0;
    float endT=min(farT,maxDistance);
    if(endT<=0.0)return 1.0;
    int requested=clamp(volInt(vi,160u),1,64);
    int cap=(pc.materialMeta.y&0xffu)<=1u?4:((pc.materialMeta.y&0xffu)==2u?8:12);
    int steps=min(requested,cap); float dt=endT/float(steps), tau=0.0;
    float sigma=max(volFloat(vi,100u)+volFloat(vi,132u),0.0);
    for(int i=0;i<12;++i){if(i>=steps)break;tau+=sampleField(vi,volAddress(vi,232u),p+l*(float(i)+0.5)*dt)*sigma*dt;}
    return exp(-tau*clamp(volFloat(vi,164u),0.0,1.0));
}

#include "volume_internal_preview.glsl"

RtPostParams volumePostParams(){
    RtPostParams p; p.exposure=postA.x;p.gamma=postA.y;p.saturation=postA.z;
    p.colorTemperature=postA.w;p.vignetteStrength=postB.x;
    p.toneMapping=uint(postB.y+0.5);p.vignetteEnabled=uint(postB.z+0.5);
    p.cameraExposure=postB.w;return p;
}

void main(){
    // NDC comes from the fullscreen triangle, including when no depth
    // snapshot exists. A fallback 1x1 depth texture must not define the ray.
    vec2 uv=vNdc*0.5+0.5;
    mat4 invVP=inverse(pc.viewProj);
    vec3 ro,rd;
    rtPreviewWorldRay(invVP,vNdc,ro,rd);
    float visibleT=1e30;
    if(pc.lightDir0.w>0.5){
        float z=texture(previewOpaqueDepth,uv).r;
        if(z<0.999999){vec4 h=invVP*vec4(uv*2.0-1.0,z,1.0);visibleT=max(dot(h.xyz/h.w-ro,rd),0.0);}
    }

    uint ids[16]; float starts[16]; float ends[16]; int count=0;
    uint total=min(pc.materialMeta.w,MAX_VOLUMES);
    for(uint vi=0u;vi<MAX_VOLUMES;++vi){
        if(vi>=total)break;
        if(volInt(vi,172u)==0 || volInt(vi,428u)==4)continue;
        float a,b;if(!rayVolumeInterval(vi,ro,rd,a,b))continue;
        a=max(a,0.0);b=min(b,visibleT);if(b<=a)continue;
        int at=count;
        while(at>0 && starts[at-1]>a){ids[at]=ids[at-1];starts[at]=starts[at-1];ends[at]=ends[at-1];--at;}
        ids[at]=vi;starts[at]=a;ends[at]=b;++count;
    }
    if(count==0)discard;

    bool workbench=pc.cameraPos.w>0.5;
    vec3 accum=vec3(0); vec3 trans=vec3(1);
    float firstContributionT=1e30;
    uint quality=pc.materialMeta.y&0xffu;
    // ★★★ THIS IS A COST CEILING, NOT THE STEP COUNT.
    //
    // MEASURED 2026-09-20: it used to be 48/96/160 and the line below re-clamped
    // `steps` to it AFTER honouring the authored step, so `dt` always came back
    // as length/cap. The authored step could only ever be raised, never lowered,
    // and refining a gas domain from 124 to 247 cells changed the image by
    // nothing at all — silhouette diff 20.5/255 between the two top presets
    // proves the march had not converged even at 160. The volume's own
    // max_steps is the real dial; this only stops one volume eating the frame.
    int cap=workbench?(quality<=1u?48:(quality==2u?96:160))
                     :(quality<=1u?96:(quality==2u?256:512));
    for(int interval=0;interval<16;++interval){
        if(interval>=count)break;
        uint vi=ids[interval];float length=ends[interval]-starts[interval];
        int budget=min(clamp(volInt(vi,156u),1,2048),cap);
        // Honour the authored step; stretch it only when covering the interval
        // would cost more than the budget. `steps` can then never truncate the
        // march, because skipped empty distance does not consume it.
        float dt=max(volFloat(vi,152u),length/float(budget));
        int steps=min(int(ceil(length/dt)),budget);
        float jitter=hash31(vec3(gl_FragCoord.xy,float(vi)));
        float cachedShadows[9];for(int k=0;k<9;++k)cachedShadows[k]=-1.0;
        float cachedSkyShadow = -1.0;
        vec3 cachedInternalLight = vec3(0.0);
        bool cachedInternalLightValid = false;
        int stride=clamp(volInt(vi,180u),1,16);
        // Live dense gas publishes a per-block density maximum. Walking the
        // empty part of the bounding box used to burn the step budget that the
        // cloud needed: the plume filled ~4% of the domain cells, so most
        // samples resolved nothing and still advanced the ray.
        float cutoff=max(volFloat(vi,248u),0.0);
        bool allowSkip=volInt(vi,168u)==4 && volInt(vi,428u)==5;
        float t=starts[interval]+jitter*dt;
        float tEnd=ends[interval];
        int shaded=0, iters=0, maxIters=steps*3+16;
        while(t<tEnd && shaded<steps && iters<maxIters){
            ++iters;
            if(max(max(trans.r,trans.g),trans.b)<0.01)break;
            vec3 p=ro+rd*t;
            if(allowSkip){
                float skip=denseEmptyBlockStep(vi,p,rd,dt,cutoff);
                if(skip>dt*1.01){t+=skip;continue;}
            }
            float emissionDensity;
            float density = sampleCameraField(vi, volAddress(vi,232u), p, emissionDensity);
            if(density<=0.0 && emissionDensity<=0.0){t+=dt;continue;}
            firstContributionT=min(firstContributionT,t);
            int s=shaded; ++shaded; t+=dt;
            if(workbench && !volumeEmissionIndependent(volFloat(vi,444u))){
                float extinction=max(volFloat(vi,100u)+volFloat(vi,132u),0.35);
                float sampleAlpha=1.0-exp(-density*extinction*dt);
                vec3 authoredColor=max(volVec3(vi,88u),vec3(0.12));
                vec3 simpleColor=authoredColor*(0.35+0.65*clamp(density,0.0,1.0));
                simpleColor+=emissionAt(vi,p,emissionDensity);
                accum+=trans*simpleColor*sampleAlpha;
                trans*=vec3(1.0-sampleAlpha);
                continue;
            }
            float opticalDensity = volumeEmissionOpticalDensity(density,
                volFloat(vi,72u), volFloat(vi,444u)) * sootScaleAt(vi,p,emissionDensity);
            float sigmaS = max(volFloat(vi,100u), 0.0) * opticalDensity;
            vec3 scatterColor = clamp(volVec3(vi,88u), vec3(0.0), vec3(1.0));
            // Match RT: legacy black absorption means neutral extinction,
            // while a tint selects the wavelengths removed by the medium.
            // Treating black as zero made scatter=0 discard even emissive gas.
            vec3 absorptionColor = max(volVec3(vi,120u), vec3(0.0));
            float absorptionPeak = max(absorptionColor.r,
                                       max(absorptionColor.g, absorptionColor.b));
            vec3 absorptionWeights = absorptionPeak > 1e-5
                ? absorptionColor / absorptionPeak : vec3(1.0);
            vec3 sigmaA = absorptionWeights * max(volFloat(vi,132u),0.0) * opticalDensity;
            vec3 sigmaT=max(vec3(sigmaS)+sigmaA,vec3(0.0));
            vec3 sampleT=exp(-sigmaT*dt), oneMinusT=vec3(1)-sampleT;
            vec3 albedo = vec3(sigmaS) / max(sigmaT,vec3(1e-6));
            vec3 scatterWeight=oneMinusT*albedo*scatterColor;
            vec3 skyDirection = normalize(vec3(-rd.x * 0.35, 1.0, -rd.z * 0.35));
            if (cachedSkyShadow < 0.0 || (s % max(stride, 8)) == 0) {
                cachedSkyShadow = selfShadow(vi, p, skyDirection, 1e30);
            }
            float skyVisibility = cachedSkyShadow + volumeHigherOrderSkyVisibility(
                cachedSkyShadow, volFloat(vi,116u), dot(albedo*scatterColor,
                    vec3(0.2126, 0.7152, 0.0722)));
            float environmentScale = pc.materialMeta.z == 3u ? 1.0 : 0.18;
            vec3 light = ambientLight(skyDirection) * environmentScale * skyVisibility;
            uint lights=min(sceneLightCount,quality<=1u?2u:(quality==2u?4u:8u));
            for(uint li=0u;li<8u;++li){
                if(li>=lights)break;vec3 l,rad;if(!evalLight(li,p,l,rad))continue;
                if((s%stride)==0 || cachedShadows[li]<0.0){
                    if (sceneLights[li].area_u.w > 0.5) {
                        cachedShadows[li] = 1.0;
                    } else {
                        bool deep=(sceneFlags&1u)!=0u && deepMeta.z!=0u && shadowRecords[li].meta.x!=0u;
                        float maxD=int(sceneLights[li].position.w+0.5)==1?1e30:distance(sceneLights[li].position.xyz,p);
                        cachedShadows[li]=rtPreviewShadow(li,p,vec3(0),l,sceneLights[li].position.xyz,quality);
                        if(!deep)cachedShadows[li]*=selfShadow(vi,p,l,maxD);
                    }
                }
                light+=rad*phaseDual(dot(rd,l),vi)*cachedShadows[li];
            }
            vec3 emis = emissionAt(vi,p,emissionDensity);
            if (volInt(vi, 280u) > 0 && volInt(vi, 256u) > 0) {
                int internalStride = clamp(volInt(vi, 284u), 1, 32);
                if (!cachedInternalLightValid || (s % internalStride) == 0) {
                    cachedInternalLight = volumeInternalLighting(vi, p, rd);
                    cachedInternalLightValid = true;
                }
                light += cachedInternalLight;
            }
            vec3 emissionSegment = volumeEmissionIntegrate(emis, emis, sigmaT, dt,
                volFloat(vi,444u));
            accum+=trans*(scatterWeight*light + emissionSegment);
            trans*=sampleT;
        }
    }
    float alpha=clamp(1.0-dot(trans,vec3(0.2126,0.7152,0.0722)),0.0,1.0);
    if(alpha<1e-5 && max(accum.r,max(accum.g,accum.b))<1e-5)discard;
    vec4 firstClip=pc.viewProj*vec4(ro+rd*firstContributionT,1.0);
    float firstDepth=firstClip.z/firstClip.w;
    if(firstClip.w<=1e-6 || firstDepth<0.0 || firstDepth>1.0)discard;
    gl_FragDepth=clamp(firstDepth,0.0,1.0);
    // *** GORUNTULEME DONUSUMU BURADAN SOKULDU (2026-09-06).
    //   Bu shader artik SCENE-LINEAR yaziyor; zincir (exposure -> operator ->
    //   grade -> vignette -> sRGB) tek yerde, `raster_post.comp` icinde kosuyor.
    //   Zorunluydu: alan derinligi bu shader'larin ciktisini BULANISTIRIR ve
    //   bokeh, parlak noktanin daire olarak acilmasidir. Tonemap'ten gecmis bir
    //   deger o noktayi zaten kirpmistir; onu bulanistirmak gri leke uretir.
    outColor=vec4(workbench?clamp(accum,vec3(0),vec3(1)):accum,alpha);
}
