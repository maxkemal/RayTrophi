// K-1A: cinematic transport for the existing R, TT, TRT and MS fiber lobes.
// Densities are with respect to solid angle: dOmega = d(sin theta) d(phi).
// The old direct-only BSDF and shadow path remain separate.
#ifndef HAIR_TRANSPORT_GLSL
#define HAIR_TRANSPORT_GLSL

struct HairTransportLobe {
    float mass;             // achromatic Fresnel energy, before absorption
    vec3 color;             // channel-wise survival/tint, each in [0,1]
    float mean, variance;   // longitudinal Gaussian, truncated to [-1,1]
    float phi, scale;       // azimuth, truncated logistic on [-pi,pi]
};
struct HairTransport {
    vec3 tangent, x, y;     // x=projected outgoing, y=tangent cross x
    HairTransportLobe lobes[5]; // 4 existing fiber lobes + the existing optional coat
};

vec3 hairUnitColor(vec3 c) { return clamp(c, vec3(0), vec3(1)); }
float hairNormalCDF(float x) {
    // A&S 7.1.26; absolute CDF error <= 7.5e-8.
    float z = abs(x) * 0.7071067811865475;
    float t = 1.0 / (1.0 + 0.3275911 * z);
    float tail = 0.5 * (((((1.061405429*t-1.453152027)*t)+1.421413741)*t
                  -0.284496736)*t+0.254829592)*t*exp(-z*z);
    return x >= 0.0 ? 1.0-tail : tail;
}
vec2 hairNormalBounds(float mean, float variance) {
    float sd = sqrt(variance);
    return vec2(hairNormalCDF((-1.0-mean)/sd), hairNormalCDF((1.0-mean)/sd));
}
float hairLongitudinal(float x, HairTransportLobe l) {
    if (l.variance <= 0.0) return 0.5; // MS: uniform in sin(theta)
    vec2 bounds = hairNormalBounds(l.mean,l.variance);
    return gaussian(x-l.mean,l.variance) / (bounds.y-bounds.x);
}
float hairSampleLongitudinal(HairTransportLobe l, float u) {
    if (l.variance <= 0.0) return 2.0*u-1.0;
    vec2 bounds = hairNormalBounds(l.mean,l.variance);
    float target = mix(bounds.x,bounds.y,u);
    float a=-1.0,b=1.0, invSD=inversesqrt(l.variance);
    // Bounded inverse CDF: no unbounded rejection loop at grazing angles.
    for (int i=0;i<16;i++) {
        float m=0.5*(a+b);
        if (hairNormalCDF((m-l.mean)*invSD)<target) a=m; else b=m;
    }
    return 0.5*(a+b);
}
float hairSampleAzimuth(HairTransportLobe l, float u) {
    float lower=1.0/(1.0+exp(PI/l.scale));
    float p=clamp(mix(lower,1.0-lower,u),1e-7,1.0-1e-7);
    return l.phi + l.scale*log(p/(1.0-p));
}
float hairRand(inout uint seed) {
    seed=pcg_hash(seed+0x9e3779b9u);
    return clamp(float(seed>>8u)*(1.0/16777216.0),1e-7,1.0-1e-7);
}
HairTransportLobe hairLobe(float mass,vec3 col,float mean,float var,float phi,float scale) {
    return HairTransportLobe(max(0.0,mass),hairUnitColor(col),clamp(mean,-1.0,1.0),var,phi,scale);
}
vec3 hairWorldAxis(vec3 tangent) {
    vec3 a=abs(tangent.y)<0.9 ? vec3(0,1,0) : vec3(1,0,0);
    return normalize(cross(a,tangent));
}

// Reconstruct the *intersection* cone chord, not the smooth shading tangent.
void hairChord(HairSegmentGPU seg,out vec3 a,out vec3 b,out float r0,out float r1) {
    vec4 p0=(seg.cp0+4.0*seg.cp1+seg.cp2)/6.0;
    vec4 p1=(seg.cp1+4.0*seg.cp2+seg.cp3)/6.0;
    a=p0.xyz;b=p1.xyz;r0=p0.w;r1=p1.w;
}
vec3 hairHitNormal(vec3 point, HairSegmentGPU seg, vec3 fallback) {
    vec3 a,b;float r0,r1;hairChord(seg,a,b,r0,r1);
    vec3 axis=b-a;
    float u=clamp(dot(point-a,axis)/max(dot(axis,axis),1e-20),0.0,1.0);
    vec3 r=point-mix(a,b,u);
    return dot(r,r)>1e-20 ? normalize(r) : fallback;
}
HairTransport hairTransportSetup(vec3 wo,vec3 tangent,vec3 normal,
                                  HairGpuMaterial mat,vec3 sigma,float vStrand) {
    HairTransport t;
    t.tangent=tangent;
    float so=clamp(dot(wo,tangent),-1.0,1.0);
    vec3 x=wo-so*tangent;
    t.x=dot(x,x)>1e-10 ? normalize(x) : hairWorldAxis(tangent);
    t.y=normalize(cross(tangent,t.x));
    // Impact parameter on the fiber cross-section; the old view-derived
    // normal gave h=0 identically and cannot describe transmitted directions.
    vec3 radial=normal-dot(normal,tangent)*tangent;
    float h=dot(radial,radial)>1e-12 ? clamp(dot(normalize(radial),t.y),-1.0,1.0) : 0.0;
    float eta=clamp(mat.ior,1.0001,2.5);
    float cO=safe_sqrt(1.0-so*so), cT=safe_sqrt(1.0-sqr(so/eta));
    float gammaO=safe_asin(h),gammaT=safe_asin(h*cO/(eta*cT));
    float F=clamp(fresnel_dielectric(cO*cos(gammaO),eta),0.0,1.0);
    float oneF=1.0-F;
    // Absorption for one refracted chord at the outgoing inclination. Fixed
    // for all sampled incoming directions, so the lobe integrals are explicit.
    if ((mat.enableGradient & 1u)!=0u) {
        vec3 tipSigma=-0.5*log(clamp(mat.tipColor,vec3(0.001),vec3(1)));
        sigma=mix(sigma,tipSigma,clamp(vStrand*mat.rootTipBalance,0.0,1.0));
    }
    sigma=max(sigma,vec3(0));
    vec3 A=exp(-sigma*(2.0*cos(gammaT)/max(cT,0.01)));
    // Remaining internal orders p>=3, not a diffuseSoftness energy boost.
    vec3 residual=A*A*A*oneF/max(vec3(1e-7),vec3(1)-F*A);
    vec3 tint=mix(vec3(1),hairUnitColor(mat.tintColor),clamp(mat.tint,0.0,1.0));
    vec3 spec=mix(vec3(1),exp(-sigma*0.5),clamp(mat.specularTint,0.0,1.0));
    float br=clamp(mat.roughness,0.08,1.0), rr=clamp(mat.radialRoughness,0.08,1.0);
    float cuticle=clamp(mat.cuticleAngle,0.0,0.1745329252);
    float coatF=clamp(mat.coat,0.0,1.0)*fresnel_dielectric(cO*cos(gammaO),1.33);
    float body=1.0-coatF;
    t.lobes[0]=hairLobe(body*F,spec*tint,2.0*cuticle-so,sqr(br*1.2),-2.0*gammaO,rr*0.9);
    t.lobes[1]=hairLobe(body*oneF*oneF,A*tint,-cuticle-so,0.5*sqr(br),PI+2.0*gammaT-2.0*gammaO,rr*0.35);
    t.lobes[2]=hairLobe(body*oneF*oneF*F,A*A*tint,4.0*cuticle-so,2.0*sqr(br),4.0*gammaT-2.0*gammaO,rr*1.1);
    // Softness broadens the residual lobe only; total scattering cannot grow.
    float msScale=max(rr*3.5,0.1)*mix(0.5,1.5,clamp(mat.diffuseSoftness,0.0,1.0));
    t.lobes[3]=hairLobe(body*oneF*F*F,residual*tint,0.0,0.0,0.0,msScale);
    float cr=max(br*0.3,0.02);
    t.lobes[4]=hairLobe(coatF,mat.coatTint,-so,sqr(cr),-2.0*gammaO,max(cr*0.4,0.01));
    return t;
}
vec3 hairTransportEval(HairTransport t,vec3 wi,out float pdf) {
    float si=clamp(dot(wi,t.tangent),-1.0,1.0);
    vec2 az=vec2(dot(wi,t.x),dot(wi,t.y));
    float phi=dot(az,az)>1e-20 ? atan(az.y,az.x) : 0.0;
    vec3 f=vec3(0);pdf=0.0;
    for (int k=0;k<5;k++) {
        HairTransportLobe l=t.lobes[k];
        if (l.mass<=0.0) continue;
        float q=l.mass*hairLongitudinal(si,l)*eval_N(phi,l.scale,l.phi);
        f+=q*l.color;pdf+=q;
    }
    return f;
}
vec3 hairTransportSample(HairTransport t,inout uint seed,out vec3 wi) {
    float u=hairRand(seed),sum=0.0;
    int pick=0;
    for (int k=0;k<5;k++) {
        float m=t.lobes[k].mass;
        if (m<=0.0) continue;
        pick=k;sum+=m;
        if (u<sum) break;
    }
    HairTransportLobe l=t.lobes[pick];
    float si=hairSampleLongitudinal(l,hairRand(seed));
    float phi=hairSampleAzimuth(l,hairRand(seed));
    wi=normalize(si*t.tangent+safe_sqrt(1.0-si*si)*(cos(phi)*t.x+sin(phi)*t.y));
    float pdf;
    vec3 f=hairTransportEval(t,wi,pdf);
    // Achromatic mixture masses sum to one, and survival is <=1 for every
    // component. Consequently f/pdf <= 1 before path roulette, no clamp needed.
    return pdf>0.0 ? f/pdf : vec3(0);
}

// The ray is sampled across the whole fiber. A transmitted ray must start at
// the exit of this cone (not retrace the same fiber, which would count A twice).
// Match hair_intersection.rint's cone-body and exposed spherical caps.
float hairCapExit(vec3 p,vec3 d,vec3 center,float r,vec3 endpointA,vec3 axis,float limit,bool first) {
    vec3 m=p-center;
    float q=dot(m,d),disc=q*q-dot(m,m)+r*r;
    if (disc<0.0) return 0.0;
    float t=-q+sqrt(max(disc,0.0));
    float axial=dot(p+t*d-endpointA,axis);
    return t>0.0 && (first ? axial<=0.0 : axial>=limit) ? t : 0.0;
}
vec3 hairExitOrigin(vec3 p,vec3 d,HairSegmentGPU seg) {
    vec3 a,b;float r0,r1;hairChord(seg,a,b,r0,r1);
    vec3 delta=b-a;float len=length(delta),exitT=0.0;
    if (len<1e-6) {
        vec3 m=p-a;
        float q=dot(m,d),disc=q*q-dot(m,m)+r0*r0;
        if (disc>=0.0) exitT=max(0.0,-q+sqrt(disc));
    } else {
        vec3 axis=delta/len,oa=p-a;
        float po=dot(oa,axis),pd=dot(d,axis),slope=(r1-r0)/len;
        vec3 peo=oa-po*axis,ped=d-pd*axis;
        float m=r0+slope*po;
        float A=dot(ped,ped)-sqr(slope*pd);
        float B=2.0*(dot(peo,ped)-m*slope*pd),C=dot(peo,peo)-m*m;
        vec2 roots=vec2(-1.0);
        if (abs(A)<1e-8) {if(abs(B)>1e-12) roots.x=-C/B;}
        else {
            float disc=B*B-4.0*A*C;
            if (disc>=0.0) {
                float fac=sqrt(disc);
                roots=vec2((-B-fac)/(2.0*A),(-B+fac)/(2.0*A));
            }
        }
        for (int k=0;k<2;k++) {
            float t=roots[k],axial=po+t*pd;
            if(t>exitT && axial>=0.0 && axial<=len) exitT=t;
        }
        exitT=max(exitT,hairCapExit(p,d,a,r0,a,axis,len,true));
        exitT=max(exitT,hairCapExit(p,d,b,r1,a,axis,len,false));
    }
    // Millimetre scene epsilon would skip many 2-8 mm fur fibers. Move a few
    // float ULPs beyond this fiber, then use the dedicated micron tMin.
    float eps=max(1e-6,3e-7*max(abs(p.x),max(abs(p.y),abs(p.z))));
    return p+d*(exitT+eps);
}
#endif
