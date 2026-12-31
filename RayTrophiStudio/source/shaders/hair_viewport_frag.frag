#version 450
#include "hair_viewport_push.glsl"
#include "post_chain.glsl"
// The geometry is rasterized once, with depth testing. No path tracing, shadow
// rays, additional scatter samples or per-pixel material texture fetch.
layout(early_fragment_tests) in;
layout(location=0) flat in vec3 fTransmission;
layout(location=1) in vec3 fPosition;
layout(location=2) flat in vec3 fTangent;
layout(location=3) in vec2 fFiber;
layout(location=4) flat in uint fMaterial;
layout(location=0) out vec4 outColor;
struct HairMaterial{vec4 surface,weights,tint,coatTint,tip,emission,root,direct,pigment;};
layout(std430,set=0,binding=0) readonly buffer HairMatBuf{HairMaterial mats[];};
struct LightData {vec4 position,color,params,direction,area_u,area_v;};
layout(std430,set=0,binding=1) readonly buffer HairLights {LightData lights[];};
float sq(float v){return v*v;}
float schlick(float f0,float cosTheta){float q=1.-clamp(cosTheta,0.,1.);return f0+(1.-f0)*q*q*q*q*q;}
// Bounded rational longitudinal lobe, no exp/log/inverse trig in light loop.
// Width is the authored longitudinal roughness, radial roughness softens
// front/back concentration. This is a preview, not a sampled Marschner BSDF.
float lobe(float x,float rough){
    float w=max(.08,rough),v=w*w;return min(v/sq(v+x*x),8.);
}
vec3 fiberLight(HairMaterial m,vec3 A,vec3 body,vec3 T,vec3 N,vec3 V,vec3 L){
    float si=dot(T,L),so=dot(T,V);
    float crossLight=sqrt(max(0.,1.-si*si));
    float ndl=dot(N,L);
    float front=max(ndl,0.),back=max(-ndl,0.);
    vec3 H=hairSafeNormalize(V+L,N);
    float eta=m.surface.z,baseF=sq((eta-1.)/(eta+1.));
    float F=schlick(baseF,abs(dot(N,V)));
    float radial=m.surface.y,rough=m.surface.x,tilt=m.surface.w;
    float spec=lobe(si+so-2.*tilt,rough*.90)*(.2+.8*front)*(1.-.35*radial);
    vec3 specColor=mix(vec3(1),sqrt(sqrt(max(A,vec3(0)))),m.weights.x);
    vec3 R=specColor*(F*spec*.12);
    // A is exp(-2*sigma); the TT and TRT energy shares inherit pigment.
    // A broad multiple-scatter surrogate makes dense coats readable.
    vec3 TT=A*((1.-F)*(1.-F)*back*(.14+.16*radial)*mix(1.,.25,m.weights.w));
    vec3 TRT=A*A*(F*(1.-F)*(1.-F)*lobe(si+so-4.*tilt,rough*1.4)*front*.125);
    vec3 MS=body*(.07+.27*m.weights.y)*(.24+.76*front);
    float coatF=schlick(.0200593,abs(dot(N,V)))*m.weights.z;
    vec3 coat=m.coatTint.rgb*(coatF*lobe(si+so,max(.08,rough*.3))*front*.25);
    return crossLight*((R+TT+TRT+MS)*(1.-coatF)+coat);
}
bool sceneLight(uint index,vec3 p,out vec3 L,out vec3 radiance){
    LightData l=lights[index];radiance=max(l.color.rgb*l.color.w,vec3(0));
    if(max(max(radiance.r,radiance.g),radiance.b)<=0.)return false;
    int type=int(l.position.w+.5);
    if(type==1){L=hairSafeNormalize(l.direction.xyz,vec3(0,1,0));return true;}
    vec3 delta=l.position.xyz-p;float d2=dot(delta,delta);if(d2<1e-6)return false;
    L=delta*inversesqrt(d2);
    float soft=l.area_v.w,atten=soft<=1e-4?1./d2:pow(d2,-.5*max(2.-soft,0.));
    if(type==2){
        vec3 normal=hairSafeNormalize(cross(l.area_u.xyz,l.area_v.xyz),vec3(0,1,0));
        atten*=max(dot(-L,normal),0.)*max(l.params.y*l.params.z,0.);
    }else if(type==3){
        float cosine=dot(-L,hairSafeNormalize(l.direction.xyz,vec3(0,1,0)));
        float cone=clamp((cosine-l.direction.w)/max(l.params.z-l.direction.w,1e-6),0.,1.);atten*=cone*cone;
    }
    radiance*=atten;return atten>0.;
}
vec3 hairRgbToHsv(vec3 c){
    vec4 K=vec4(0.,-1./3.,2./3.,-1.);vec4 p=mix(vec4(c.bg,K.wz),vec4(c.gb,K.xy),step(c.b,c.g));
    vec4 q=mix(vec4(p.xyw,c.r),vec4(c.r,p.yzx),step(p.x,c.r));float d=q.x-min(q.w,q.y),e=1e-10;
    return vec3(abs(q.z+(q.w-q.y)/(6.*d+e)),d/(q.x+e),q.x);
}
vec3 hairHsvToRgb(vec3 c){vec3 p=abs(fract(c.xxx+vec3(1.,2./3.,1./3.))*6.-3.);return c.z*mix(vec3(1.),clamp(p-1.,0.,1.),c.y);}
vec3 unitTransmission(HairMaterial m,bool coat){
    float r1=fTransmission.y-.5,r2=fTransmission.z-.5;
    bool varied=m.pigment.z!=0.||m.pigment.w!=0.;
    uint mode=uint(m.root.w+.5);
    if(!coat&&(!varied||mode==2u))return m.root.rgb;
    if(!coat&&mode==1u){
        float mel=clamp(m.pigment.x+r1*m.pigment.z,0.,1.),red=clamp(m.pigment.y+r2*m.pigment.w,0.,1.);
        return exp(-16.*(vec3(.419,.697,1.37)*mel*(1.-.5*red)+vec3(.187,.4,1.05)*mel*red));
    }
    uint rgb=uint(fTransmission.x);vec3 c=coat?vec3(rgb&255u,(rgb>>8u)&255u,(rgb>>16u)&255u)*(1./255.):m.direct.rgb;
    if(varied){vec3 hsv=hairRgbToHsv(max(c,vec3(.001)));hsv.x=fract(hsv.x+r1*m.pigment.w);hsv.z=clamp(hsv.z+r2*m.pigment.z,0.,2.);c=hairHsvToRgb(hsv);}
    c=clamp(c,vec3(.001),vec3(.99));return coat?sqrt(c):c;
}
void main(){
    HairMaterial m=mats[min(fMaterial&0x7fffffffu,max(pc.materialCount,1u)-1u)];
    vec3 A=clamp(unitTransmission(m,(fMaterial&0x80000000u)!=0u),vec3(1e-10),vec3(.9999));
    float along=clamp(fFiber.y,0.,1.),grad=along*m.tip.w;
    if(grad>0.)A=exp(mix(log(A),log(clamp(m.tip.rgb,vec3(.001),vec3(1))),grad));
    vec3 T=fTangent,V=hairView(fPosition);
    vec3 center=hairSafeNormalize(V-T*dot(T,V),vec3(0,0,1));
    vec3 right=hairSafeNormalize(cross(T,V),vec3(1,0,0));
    float h=clamp(fFiber.x,-1.,1.);
    vec3 N=center*sqrt(max(0.,1.-h*h))+right*h;
    vec3 body=A*A; // same two transmission factors as RT internal/coat body
    vec3 tint=mix(vec3(1),m.tint.rgb,m.tint.w);
    // Low-cost density proxy, not actual fiber-to-fiber occlusion.
    float rootShade=mix(1.,.50+.50*along,m.weights.w);
    vec3 c=body*pc.ambient.rgb*rootShade;
    if(pc.lightingMode==4u){
        for(uint i=0u;i<min(pc.lightCount,8u);i++){
            vec3 L,radiance;
            if(sceneLight(i,fPosition,L,radiance))c+=fiberLight(m,A,body,T,N,V,L)*radiance*rootShade;
        }
    }else{
        c+=fiberLight(m,A,body,T,N,V,normalize(vec3(.45,.8,.35)))*2.5;
        c+=fiberLight(m,A,body,T,N,V,normalize(vec3(-.6,.3,.4)))*.8;
    }
    c=c*tint+max(m.emission.rgb,vec3(0));
    if(pc.lightingMode==0u){outColor=vec4(rtLinearToSRGB(c),1.);return;}
    RtPostParams p;
    p.cameraExposure=1.;p.exposure=pc.postA.x;p.gamma=pc.postA.y;p.saturation=pc.postA.z;p.colorTemperature=pc.postA.w;
    p.vignetteStrength=pc.postB.x;p.vignetteEnabled=pc.postB.x>0.?1u:0u;p.toneMapping=uint(pc.postB.w+.5);
    outColor=vec4(rtApplyPost(c,p,gl_FragCoord.xy/max(pc.postB.yz,vec2(1))),1.);
}
